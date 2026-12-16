"""Read the recovery columns from a saved run, without loading sequences."""

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class Row:
    name: str
    chain: str
    sample: str
    scored: int
    recovery: Optional[float]


@dataclass(frozen=True)
class Run:
    rows: list
    mean: Optional[float]
    weighted: Optional[float]
    demo: bool = False


def example(device='cpu'):
    """Two illustrative chains, independent of the 1JID structure."""
    rows = [Row('Example', 'A', '0', 10, 0.8), Row('Example', 'B', '0', 30, 0.3)]
    return _summarize(rows, device, demo=True)


def _summarize(rows, device, demo=False):
    import torch

    data = [(r.scored, r.recovery) for r in rows if r.scored]
    if not data:
        return Run(rows, None, None)
    counts, values = torch.tensor(data, dtype=torch.float64, device=device).unbind(1)
    return Run(rows, values.mean().item(), (values @ counts / counts.sum()).item(), demo=demo)


def read_run(folder, device='cpu'):
    """Validate the saved metrics using the same scored rows as write_outputs."""
    folder = Path(folder).expanduser()
    rows = []
    chains = set()
    with (folder / 'summary.tsv').open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f, delimiter='\t')
        columns = set(reader.fieldnames or [])
        # Older summaries used n_designed before n_scored was recorded.
        weight = 'n_scored' if 'n_scored' in columns else 'n_designed'
        if not {weight, 'recovery'} <= columns:
            raise ValueError('Expected counts and recovery in summary.tsv.')
        for line, row in enumerate(reader, 2):
            try:
                count = int(row[weight])
                value = float(row['recovery']) if count else None
                if count < 0 or (count and not 0 <= value <= 1):
                    raise ValueError
            except (ValueError, TypeError) as error:
                raise ValueError(f'Invalid {weight} or recovery on line {line}.') from error
            name = row.get('input_name') or ''
            chain = row.get('chain') or ''
            chains.add((row.get('input_path') or name, chain))
            rows.append(Row(name, chain, row.get('sample') or '', count, value))
    if not rows:
        raise ValueError('No records in summary.tsv.')

    run = _summarize(rows, device)
    metrics = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
    for key, value in [('mean_recovery', run.mean), ('weighted_recovery', run.weighted)]:
        if key not in metrics or (metrics[key] is None) != (value is None):
            raise ValueError(f'Missing or inconsistent {key} in metrics.json.')
        if value is not None and not math.isclose(value, float(metrics[key]),
                                                  rel_tol=1e-6, abs_tol=1e-7):
            raise ValueError(f'{key} differs between summary.tsv and metrics.json.')
    if ('chain' in columns and {'input_name', 'input_path'} & columns
            and 'n_designed_chains' in metrics and metrics['n_designed_chains'] != len(chains)):
        raise ValueError('The chain count differs between summary.tsv and metrics.json.')
    return run
