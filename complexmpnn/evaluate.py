#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Report sequence recovery and macro-F1 by molecule type and chain length."""
from __future__ import annotations

import argparse
import collections
import csv
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from complexmpnn.common import scoring_mask
from complexmpnn.design import load_model
from src.datasets.jsonl_dataset import ComplexDataset
from src.datasets.structure_input import TYPE_ID, collate_complex

# Bounds are [low, high) in designed positions. The last group includes 1,000.
TYPE_BUCKET_SPECS = {
    'protein': [(0, 100, 'len_0_100'), (100, 300, 'len_100_300'),
                (300, 1001, 'len_300_1000'), (-1, 10**9, 'len_all')],
    'rna': [(0, 50, 'len_0_50'), (50, 100, 'len_50_100'),
            (100, 1001, 'len_100_1000'), (-1, 10**9, 'len_all')],
    'dna': [(0, 50, 'len_0_50'), (50, 100, 'len_50_100'),
            (100, 1001, 'len_100_1000'), (-1, 10**9, 'len_all')],
}

TYPE_NAMES = [n for n, _ in sorted(TYPE_ID.items(), key=lambda kv: kv[1])]
TASKS = ('all', 'one_chain', 'nucleic_given_protein', 'protein_given_nucleic')


def move(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v)
            for k, v in batch.items()}


def restrict(batch, design_types):
    """Keep only the requested polymer types designable."""
    if not design_types:
        return batch
    keep = torch.zeros_like(batch['design_mask'], dtype=torch.bool)
    for name in design_types:
        keep |= batch['type_vec'] == TYPE_ID[name]
    out = dict(batch)
    out['design_mask'] = batch['design_mask'].bool() & keep
    return out


def per_type(tokens, native, mask, type_vec, chain_idx=None):
    """{type: (hits, positions, {chain: (hits, positions)})} for one sample."""
    out = {}
    right = tokens == native
    for name in TYPE_NAMES:
        here = mask & (type_vec == TYPE_ID[name])
        n = int(here.sum())
        if not n:
            continue
        chains = {}
        if chain_idx is not None:
            for c in chain_idx[here].unique().tolist():
                sel = here & (chain_idx == c)
                chains[int(c)] = (int((right & sel).sum()), int(sel.sum()))
        out[name] = (int((right & here).sum()), n, chains)
    return out


def buckets_for(kind):
    """Length groups and the overall group for one molecule type."""
    return TYPE_BUCKET_SPECS.get(kind, TYPE_BUCKET_SPECS['protein'])


def chain_macro_f1(pred, want):
    """Average F1 over classes present in either sequence of a single chain."""
    counts = collections.defaultdict(lambda: [0, 0, 0])  # TP, FP, FN
    for a, b in zip(pred, want):
        if a == b:
            counts[b][0] += 1
        else:
            counts[a][1] += 1
            counts[b][2] += 1
    scores = [2 * tp / (2 * tp + fp + fn)
              for _, (tp, fp, fn) in sorted(counts.items())]
    return sum(scores) / len(scores) if scores else float('nan')


def mean_over_samples(by_sample):
    """Give each chain equal weight within a sample, then average samples."""
    return sum(sum(v) / len(v) for v in by_sample.values()) / len(by_sample)


def print_recovery_details(entry_scores, chain_scores, counts):
    """Additional recovery statistics, with one count per input chain."""
    from statistics import mean, stdev

    print('type        entries  chains  positions  per_entry  per_chain  pooled  sample_sd')
    for kind in TYPE_NAMES:
        if kind not in entry_scores:
            continue
        entries = entry_scores[kind]
        chains = chain_scores[kind, 'len_all']
        hits, positions = counts[kind, 'len_all']
        means = [mean(v) for v in entries.values()]
        sd = f'{stdev(means):.4f}' if len(means) > 1 else '-'
        print(f'{kind:<10} {len(entries[0]):8d} {len(chains[0]):7d} '
              f'{positions // len(means):10d} {mean(means):10.4f} '
              f'{mean_over_samples(chains):10.4f} {hits / positions:7.4f} {sd:>10}')


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--jsonl', required=True)
    p.add_argument('--out', default='', help='entry TSV path (also writes '
                   '_by_length.tsv and _by_chain.tsv)')
    p.add_argument('--device',
                   default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--temperature', type=float, default=0.1)
    p.add_argument('--num-samples', type=int, default=1)
    p.add_argument('--flow-steps', type=int, default=50,
                   help='sampling steps (0 uses the checkpoint setting)')
    p.add_argument('--task', choices=TASKS, default='all')
    p.add_argument('--design-types', default='',
                   help='comma-separated polymer types to include')
    p.add_argument('--verbose', action='store_true',
                   help='show progress and additional recovery statistics')
    p.add_argument('--crop-budget', type=int, default=3000)
    p.add_argument('--contact-cutoff', type=float, default=12.0)
    p.add_argument('--limit', type=int, default=0, help='first N entries only')
    p.add_argument('--seed', type=int, default=111)
    p.add_argument('--nll', action='store_true',
                   help='report mean native negative log-likelihood per scored position')
    return p


def main() -> int:
    args = build_parser().parse_args()
    if args.num_samples < 1:
        raise SystemExit('--num-samples must be positive')
    types = [t.strip() for t in args.design_types.split(',') if t.strip()]
    for name in types:
        if name not in TYPE_ID:
            raise SystemExit('--design-types takes %s, got %r'
                             % (','.join(TYPE_NAMES), name))

    model, device, info = load_model(args.ckpt, args.device)
    saved = info.get('args', {})
    knn = int(saved.get('knn') or 32)
    weights = {args.task: 1.0}
    data = ComplexDataset(args.jsonl, args.crop_budget, args.contact_cutoff,
                            weights, args.seed, training=False,
                            mixed_task_weights=weights,
                            fixed_mixed_tasks=(args.task,),
                            fixed_atom_context=bool(saved.get('fixed_atom_context')),
                            log=lambda *a, **k: None)
    n = len(data) if not args.limit else min(args.limit, len(data))
    if args.verbose:
        print(f'Entries: {n}  Samples: {args.num_samples}  Task: {args.task}')

    torch.manual_seed(args.seed)
    extra = {'flow_steps': args.flow_steps or None}
    sample_entry = collections.defaultdict(lambda: collections.defaultdict(list))
    # (type, bucket) -> {sample: [one score per chain]}
    seg = collections.defaultdict(lambda: collections.defaultdict(list))
    seg_f1 = collections.defaultdict(lambda: collections.defaultdict(list))
    tok = collections.defaultdict(lambda: [0, 0])
    native_nll = collections.defaultdict(lambda: [0., 0.])
    chain_rows = []
    rows, skipped, failed = [], 0, []
    started = time.monotonic()
    for i in range(n):
        name = str(i)
        try:
            sample = data[i]
            name = str(sample.get('example_id') or i)
            batch = restrict(move(collate_complex([sample], knn_k=knn), device), types)
        except (ValueError, RuntimeError, KeyError) as exc:
            failed.append((name, str(exc)))
            continue
        name = batch['ids'][0] if batch.get('ids') else name
        scored = scoring_mask(batch)
        if not scored.any():
            skipped += 1
            continue
        try:
            with torch.no_grad():
                out = model.sample(batch, temperature=args.temperature,
                                   num_samples=args.num_samples, **extra)
        except (ValueError, RuntimeError) as exc:
            failed.append((name, str(exc)))
            continue
        if args.nll:
            with torch.no_grad():
                lp = model.marginal_log_probs(batch)
            for kind in TYPE_NAMES:
                here = scored & (batch['type_vec'] == TYPE_ID[kind])
                if not int(here.sum()):
                    continue
                sums = model.loss_sums(lp, dict(batch, loss_mask=here),
                                       label_smoothing=0.0)
                native_nll[kind][0] += float(sums['nll'])
                native_nll[kind][1] += float(sums['count'])
        tokens = out['S'].detach().view(args.num_samples, -1)
        native = batch['S']
        ci = batch['chain_idx']
        # Length groups use all selected positions, including unscored ones.
        lengths = torch.bincount(ci[batch['design_mask'].bool()]).tolist()
        for s in range(args.num_samples):
            got = per_type(tokens[s], native, scored, batch['type_vec'], ci)
            for kind, (hits, count, chains) in got.items():
                here = scored & (batch['type_vec'] == TYPE_ID[kind])
                specs = buckets_for(kind)
                if args.verbose:
                    sample_entry[kind][s].append(hits / count)
                for cid, (h, c) in chains.items():
                    sel = here & (ci == cid)
                    pred, want = tokens[s][sel].tolist(), native[sel].tolist()
                    f1c = chain_macro_f1(pred, want)
                    length = lengths[cid]
                    if args.out:
                        chain_rows.append(dict(entry=name, sample=s, type=kind,
                                               chain=cid, designed=length, hits=h, scored=c,
                                               recovery='%.6f' % (h / c),
                                               f1_chain='%.6f' % f1c))
                    for lo, hi, bname in specs:
                        if lo < 0 or lo <= length < hi:
                            seg[(kind, bname)][s].append(h / c)
                            seg_f1[(kind, bname)][s].append(f1c)
                            tok[(kind, bname)][0] += h
                            tok[(kind, bname)][1] += c
            if args.out:
                row = dict(entry=name, sample=s)
                for kind, (hits, count, _) in got.items():
                    row[f'{kind}_recovery'] = f'{hits / count:.6f}'
                    row[f'{kind}_positions'] = count
                rows.append(row)
        if args.verbose and ((i + 1) % 25 == 0 or i + 1 == n):
            print(f'{i + 1}/{n}  {time.monotonic() - started:.1f}s', flush=True)

    if skipped:
        print(f'Skipped (no scored positions): {skipped}', file=sys.stderr)
    if failed:
        print(f'Failed: {len(failed)}/{n}', file=sys.stderr)
        for name, error in (failed if args.verbose else failed[:3]):
            print(f'  {name}: {error}', file=sys.stderr)
    if not seg:
        raise SystemExit('No scored positions')
    for kind, (total, count) in sorted(native_nll.items()):
        print(f'{kind} NLL: {total / count:.4f}')
    if args.verbose:
        print_recovery_details(sample_entry, seg, tok)
    print('type     bucket          recovery  f1_chain  chains')
    strata = []
    for kind in TYPE_NAMES:
        for _, _, bname in buckets_for(kind):
            key = (kind, bname)
            if key not in seg:
                continue
            recovery = mean_over_samples(seg[key])
            f1_chain = mean_over_samples(seg_f1[key])
            hits, count = tok[key]
            n_chains = len(seg[key][0])
            print(f'{kind:<8} {bname:<15} {recovery:8.4f} {f1_chain:9.4f} {n_chains:7d}')
            strata.append(dict(type=kind, bucket=bname,
                               recovery='%.6f' % recovery,
                               pooled='%.6f' % (hits / count),
                               f1_chain='%.6f' % f1_chain,
                               chains=n_chains, positions=count // args.num_samples))

    if args.out:
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        keys = sorted({k for r in rows for k in r})
        with open(args.out, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=['entry', 'sample'] +
                               [k for k in keys if k not in ('entry', 'sample')],
                               delimiter='\t')
            w.writeheader()
            w.writerows(rows)
        strat_path = os.path.splitext(args.out)[0] + '_by_length.tsv'
        with open(strat_path, 'w', newline='') as fh:
            w = csv.DictWriter(fh, delimiter='\t', fieldnames=[
                'type', 'bucket', 'recovery', 'pooled', 'f1_chain', 'chains', 'positions'])
            w.writeheader()
            w.writerows(strata)
        chain_path = os.path.splitext(args.out)[0] + '_by_chain.tsv'
        with open(chain_path, 'w', newline='') as fh:
            w = csv.DictWriter(fh, delimiter='\t', fieldnames=[
                'entry', 'sample', 'type', 'chain', 'designed', 'hits',
                'recovery', 'f1_chain', 'scored'])
            w.writeheader()
            w.writerows(chain_rows)
        print(f'Output: {args.out}, {strat_path}, {chain_path}' if args.verbose
              else f'Output: {args.out} (+2 tables)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
