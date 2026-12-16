"""Notebook views for the bundled structure and saved ComplexMPNN results."""

import base64
import json
from html import escape
from importlib.resources import files
from uuid import uuid4

from .results import example, read_run
from .structures import gallery


def setup(*, quiet=False):
    """Check the notebook environment and return the available PyTorch device."""
    import importlib
    import subprocess
    import sys
    from importlib.util import find_spec

    packages = {'Bio': 'biopython', 'numpy': 'numpy', 'torch': 'torch'}
    missing = [pkg for name, pkg in packages.items() if find_spec(name) is None]
    if missing:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *missing], check=True)
        importlib.invalidate_caches()

    import torch

    device = 'cpu'
    if torch.cuda.is_available():
        try:
            torch.empty(1, device='cuda')
            device = 'cuda'
        except (RuntimeError, AssertionError):
            if not quiet:
                print('CUDA unavailable. Using CPU.')
    if not quiet:
        name = torch.cuda.get_device_name() if device == 'cuda' else 'CPU'
        print(f'PyTorch {torch.__version__} on {name}')
    return device


def _asset(name):
    return files(__package__).joinpath(*name.split('/')).read_text(encoding='utf-8')


def _panel(name, data, uid):
    payload = json.dumps(data, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    template = _asset(name + '.html')
    if name == 'structure':
        template = template.replace('__CARTOON__', _asset('cartoon.js'))
        template = template.replace('__RENDER__', _asset('render.js'))
    return template.replace('__UID__', uid).replace('__DATA__', payload)


def _preview(body):
    from IPython.display import HTML

    return HTML('<style>' + _asset('style.css') + '</style>' + body)


def header():
    """Show the same title and links as the offline report."""
    return _preview(_asset('header.html'))


def structure(path=None):
    """Explore four published structures or inspect a PDB or mmCIF file."""
    return _preview(_panel('structure', gallery(path), 'cx-' + uuid4().hex))


def _recording(uid):
    """Only counts from the three saved 1JID views in ComplexMPNN_Flagship.ipynb."""
    data = json.loads(_asset('data/1jid.json'))
    return _panel('replay', data, uid)


def replay():
    """Explore the saved 1JID trajectory, six samples and context comparison."""
    return _preview(_recording('cx-' + uuid4().hex))


def example_results(code):
    """Show the results of a previous run on a reference structure."""
    archive = json.loads(_asset('data/reference_runs.json'))
    if code not in archive:
        raise ValueError('Choose one of ' + ', '.join(archive))
    row = archive[code]
    body = (f'<div class="cx cx-live"><h3>{escape(code)} · chain {escape(row["chain"])}</h3>'
            f'<strong>{row["matched"] / row["scored"]:.2%} recovery</strong>'
            f'<p>{row["matched"]} of {row["scored"]} positions matched the native sequence. '
            f'One CPU run, seed {row["seed"]}, {row["steps"]} decoding steps.</p></div>')
    if code == '1JID':
        body += _recording('cx-' + uuid4().hex)
    return _preview(body)


recorded_results = example_results  # Older notebooks use this name.


def _table(run, limit):
    """Preview one row per chain and sample, excluding sequences and file paths."""
    headers = ['Chain', 'Scored', 'Recovery']
    if not run.demo:
        headers = ['Input', 'Sample'] + headers
    head = ''.join(f'<th>{name}</th>' for name in headers)
    rows = []
    for row in run.rows[:limit]:
        score = '—' if row.recovery is None else f'{row.recovery:.2%}'
        cells = [row.chain, f'{row.scored:,}', score]
        if not run.demo:
            cells = [row.name, row.sample] + cells
        rows.append('<tr>' + ''.join(f'<td>{escape(s)}</td>' for s in cells) + '</tr>')
    label = 'Example counts' if run.demo else 'Saved results checked against metrics.json'
    if len(run.rows) > limit:
        label += f' (first {limit} of {len(run.rows):,} rows)'
    return (f'<div class="cx cx-table"><table><caption>{label}</caption>'
            f'<thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def chains(run, limit=10):
    return _preview(_table(run, limit))


def _recovery(run, uid):
    if run.mean is None:
        return '<p class="cx">No scored positions. Recovery is unavailable.</p>'
    data = dict(demo=run.demo, mean=run.mean, weighted=run.weighted,
                rows=sum(r.scored > 0 for r in run.rows), total=sum(r.scored for r in run.rows))
    if run.demo:
        data['counts'] = [[r.chain, 1, round(r.recovery * r.scored), r.scored] for r in run.rows]
    return _panel('recovery', data, uid)


def recovery(run):
    """Compare the averages and show a preview of the underlying records."""
    display = _recovery(run, 'cx-' + uuid4().hex)
    if not run.demo:
        display = _table(run, 10) + display
    return _preview(display)


def report(run):
    """Build a standalone HTML download without embedding any uploaded files."""
    html = _asset('report.html').replace('__STYLE__', _asset('style.css'))
    html = html.replace('__HEADER__', _asset('header.html'))
    html = html.replace('__STRUCTURE__', _panel('structure', gallery(), 'cx-structure'))
    recording = '<h2>Sampling on 1JID</h2>' + _recording('cx-replay') if run.demo else ''
    html = html.replace('__REPLAY__', recording)
    return html.replace('__RECOVERY__', _recovery(run, 'cx-recovery'))


def download(run):
    """Offer a browser download without starting one during Run all."""
    name = 'ComplexMPNN_example.html' if run.demo else 'ComplexMPNN_summary.html'
    data = base64.b64encode(report(run).encode('utf-8')).decode('ascii')
    return _preview(
        '<div class="cx cx-download">'
        f'<a download="{name}" href="data:text/html;base64,{data}">'
        '<svg width="17" height="17" viewBox="0 0 20 20" fill="none" stroke="currentColor" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M10 2v10m-4-4 4 4 4-4M3 12v5h14v-5"/></svg>'
        f'Download HTML</a><span>{name}</span></div>'
    )
