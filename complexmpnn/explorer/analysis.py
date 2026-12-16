"""Post-run sequence comparisons for the notebook's full-chain examples."""

import csv
from collections import Counter
from html import escape
from math import isclose
from pathlib import Path
from uuid import uuid4

from . import _panel, _preview
from .structures import reference_structure


def compare_run(folder, *, show_structure=False):
    """Compare a single fully scored sample with the native sequence in its TSV."""
    with (Path(folder) / 'summary.tsv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream, delimiter='\t'))
    if len(rows) != 1:
        raise ValueError('This comparison expects one sampled chain.')
    row = rows[0]
    native, sampled = row['native'], row['sequence']
    size = len(native)
    if not size or any(int(row[key]) != size for key in ('length', 'n_designed', 'n_scored')) or len(sampled) != size:
        raise ValueError('The sample must contain a native and sampled identity for every scored position.')
    matches = sum(a == b for a, b in zip(native, sampled))
    if not isclose(matches / size, float(row['recovery']), abs_tol=1e-6):
        raise ValueError('Sequence matches disagree with the recovery in summary.tsv.')
    viewer = ''
    if show_structure:
        entry = reference_structure(row['input_name'].upper(), include_sequence=True)
        layer = next((l for l in entry['layers'] if l.get('chain') == row['chain']
                      and l['kind'].lower() == row['type']), None)
        if layer is None or layer['native'] != native or len(layer['trace']) != size:
            raise ValueError('The reference chain and the native sequence in summary.tsv do not align.')
        layer['sampled'] = sampled
        viewer = ('<details class="cx-match-map"><summary>Matches on the reference structure</summary>'
                  '<p><b>Teal</b> marks native matches and <b>orange</b> marks differences on the sampled chain.</p>'
                  + _panel('structure', [entry], 'cx-' + uuid4().hex) + '</details>')
    blocks = []
    for start in range(0, size, 10):
        stop = min(start + 10, size)
        letters = []
        for i in range(start, stop):
            letter = escape(sampled[i])
            text = letter if native[i] == sampled[i] else f'<mark>{letter}</mark>'
            if show_structure:
                label = escape(f'Position {i + 1}, native {native[i]}, sampled {sampled[i]}')
                text = f'<button type="button" data-pos="{i}" aria-label="{label}">{text}</button>'
            letters.append(text)
        blocks.append(
            f'<div><small>{start + 1}–{stop}</small>'
            f'<code>{escape(native[start:stop])}</code><code>{"".join(letters)}</code></div>'
        )

    original, generated = Counter(native), Counter(sampled)
    peak = max(max(original.values()), max(generated.values()))

    def count_cell(count):
        width = 100 * count / peak
        return (f'<td><span class="cx-count" aria-hidden="true"><i style="width:{width:.2f}%">'
                f'</i></span>{count}</td>')

    counts = []
    for token in sorted(original.keys() | generated.keys()):
        a, b = original[token], generated[token]
        counts.append(f'<tr><th scope="row">{escape(token)}</th>{count_cell(a)}{count_cell(b)}'
                      f'<td>{b - a:+d}</td></tr>')
    unit = 'Amino acid' if row['type'] == 'protein' else 'Base'
    return _preview(
        '<section class="cx cx-analysis">'
        f'<h3>{escape(row["input_name"].upper())} · chain {escape(row["chain"])}</h3>'
        f'<p>{matches} of {size} positions matched. Each block shows the native sequence '
        'above the sample. Highlighting marks changed positions.'
        + (' Select a sampled letter to locate its PDB residue.' if show_structure else '') + '</p>'
        f'<div class="cx-alignment">{"".join(blocks)}</div>{viewer}'
        '<details><summary>Sequence composition</summary>'
        f'<table><caption>Counts across {size} scored positions</caption>'
        f'<thead><tr><th>{unit}</th><th>Native</th><th>Sample</th><th>Change</th></tr></thead>'
        f'<tbody>{"".join(counts)}</tbody></table></details></section>'
    )
