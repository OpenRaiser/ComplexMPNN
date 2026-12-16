"""Run the released checkpoint on the structures in the notebook gallery."""

import base64
import csv
import json
import subprocess
import sys
from contextlib import nullcontext
from html import escape
from importlib.resources import as_file, files
from pathlib import Path
from tempfile import TemporaryDirectory

from .results import read_run


def run_example(example_id, device, release, seed=111, *, task='single-chain'):
    """Run one of the notebook examples and return its scores and output folder."""
    structures = {
        '1JID': '1jid.pdb',
        '1UBQ': '1ubq.pdb.gz',
        '1ZIH': '1zih.pdb.gz',
        '1BNA': '1bna.cif.gz',
    }
    if example_id not in structures:
        raise ValueError('Choose one of ' + ', '.join(structures))
    release = Path(release).resolve()
    if task == 'single-chain':
        scope = ['--design_chains', 'A']
    elif example_id == '1JID' and task == 'rna-chain':
        scope = ['--design_chains', 'B']
    elif example_id == '1JID' and task in ('co-design', 'partial'):
        scope = ['--design_chains', 'A,B']
        if task == 'partial':
            mask = release / 'examples' / 'design_mask.tsv'
            scope.extend(['--design_mask', str(mask)])
    else:
        raise ValueError(f'Unsupported task {task!r} for {example_id}.')
    checkpoint = release / 'weights' / 'complexmpnn.pt'
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Released weights missing at {checkpoint}. Rerun Setup.')

    filename = structures[example_id]
    resource = (nullcontext(release / 'examples' / filename) if example_id == '1JID'
                else as_file(files(__package__) / 'data' / filename))
    output = Path('out') / 'explorer'
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp, resource as structure:
        # A stable basename keeps the PDB identifier in the released TSV writer.
        source = Path(temp).resolve() / filename
        source.symlink_to(structure.resolve())
        destination = source.parent / 'result'
        command = [
            sys.executable, str(release / 'complexmpnn' / 'design.py'),
            '--ckpt', str(checkpoint), '--input', str(source),
            *scope, '--num_samples', '1',
            '--seed', str(seed), '--device', device, '--out_dir', str(destination),
        ]
        result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Inference failed for {example_id}.\n{result.stdout.strip()}')
        scores = read_run(destination)
        if task in ('co-design', 'partial'):
            _check_example_scope(destination, mask if task == 'partial' else None)
        folder = output / f'{example_id}-{Path(temp).name}'
        destination.rename(folder)
    return scores, folder


def _check_example_scope(folder, mask):
    """Check the selected counts and fixed identities against the release example."""
    from complexmpnn.common import lookup_design_positions, parse_design_mask_file

    selected = None
    if mask is not None:
        selected = lookup_design_positions(parse_design_mask_file(str(mask)), '1jid')
        if not selected or set(selected) != {'A', 'B'}:
            raise ValueError('The 1JID example mask must specify chains A and B.')
    with (folder / 'summary.tsv').open(newline='') as stream:
        rows = list(csv.DictReader(stream, delimiter='\t'))
    if len(rows) != 2 or {r['chain'] for r in rows} != {'A', 'B'}:
        raise ValueError('Expected one joint sample with chains A and B.')
    selections = {}
    for row in rows:
        chain, native, sampled = row['chain'], row['native'], row['sequence']
        positions = set(range(len(native))) if selected is None else set(selected[chain])
        if (len(native) != len(sampled) or not positions <= set(range(len(native)))
                or len(positions) != int(row['n_designed'])):
            raise ValueError(f'Design positions disagree with the 1JID example for chain {chain}.')
        if any(a != b for i, (a, b) in enumerate(zip(native, sampled)) if i not in positions):
            raise ValueError(f'Chain {chain} has a change outside the design mask.')
        selections[chain] = dict(selected=len(positions), fixed=len(native) - len(positions))
    (folder / 'selection.json').write_text(json.dumps(selections))


def result_card(scores, folder):
    """Display per-chain recovery and the sampled FASTA."""
    from . import _preview

    meta = json.loads((folder / 'metrics.json').read_text())
    fasta = base64.b64encode((folder / 'designed_sequences.fasta').read_bytes()).decode('ascii')
    if len(scores.rows) > 1:
        selections = json.loads((folder / 'selection.json').read_text())
        rows = []
        for row in scores.rows:
            selection = selections[row.chain]
            recovery = f'{row.recovery:.2%}' if row.scored else '—'
            rows.append(f'<tr><th>{escape(row.chain)}</th><td>{selection["selected"]}</td>'
                        f'<td>{selection["fixed"]}</td><td>{row.scored}</td><td>{recovery}</td></tr>')
        label = 'Partial design' if meta['design_mask'] else 'Co-design'
        return _preview(
            f'<section class="cx cx-live cx-analysis"><h3>1JID · {label}</h3>'
            '<table><thead><tr><th>Chain</th><th>Designed</th><th>Fixed</th><th>Scored</th>'
            f'<th>Recovery</th></tr></thead><tbody>{"".join(rows)}</tbody></table>'
            f'<a download="1jid_{label.lower().replace(" ", "_")}.fasta" href="data:text/plain;base64,{fasta}">'
            'Download both chains (FASTA)</a></section>'
        )
    row, = scores.rows
    title = f'{row.name.upper()} · chain {row.chain}'
    matches = round(row.scored * row.recovery)
    return _preview(
        '<section class="cx cx-live">'
        f'<h3>{escape(title)}</h3><strong>{row.recovery:.2%} recovery</strong>'
        f'<p>{matches} of {row.scored} positions recovered · Seed {int(meta["seed"])}</p>'
        f'<a download="{escape(row.name)}_chain_{escape(row.chain)}.fasta" '
        f'href="data:text/plain;base64,{fasta}">Download sampled sequence (FASTA)</a>'
        '</section>'
    )
