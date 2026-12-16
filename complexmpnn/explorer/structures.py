"""Coordinates for the standalone viewer and the Colab file preview."""

import gzip
from importlib.resources import files
from io import StringIO
from pathlib import Path

# Keep the release example unchanged. Other entries are compressed PDB archive files.
EXAMPLES = [
    ('1jid.pdb', 'Protein–RNA', 'SRP19 bound to SRP RNA'),
    ('1ubq.pdb.gz', 'Protein', 'Ubiquitin'),
    ('1zih.pdb.gz', 'RNA', 'GCAA tetraloop'),
    ('1bna.cif.gz', 'DNA', 'B-DNA duplex'),
]


def _pdb_ranges(text):
    """Read author residue numbers, including insertion codes."""
    for line in text.splitlines():
        if line.startswith('HELIX ') and len(line) >= 38:
            yield 'H', line[19], line[21:26], line[33:38]
        elif line.startswith('SHEET ') and len(line) >= 38:
            yield 'E', line[21], line[22:27], line[33:38]


def _cif_ranges(fields):
    for key, kind in [('_struct_conf.', 'H'), ('_struct_sheet_range.', 'E')]:
        def col(name):
            return fields.get(key + name, [])
        for i, chain in enumerate(col('beg_auth_asym_id')):
            if min(len(col('beg_auth_seq_id')), len(col('end_auth_seq_id'))) <= i:
                continue
            if kind == 'H' and (i >= len(col('conf_type_id')) or not col('conf_type_id')[i].startswith('HELX')):
                continue
            numbers = []
            for end in ('beg', 'end'):
                ins = col('pdbx_' + end + '_PDB_ins_code')
                code = ins[i] if i < len(ins) and ins[i] not in ('.', '?') else ' '
                numbers.append(col(end + '_auth_seq_id')[i] + code)
            yield kind, chain, *numbers


def _annotations(ranges):
    out = {}
    for kind, chain, start, end in ranges:
        try:
            a = int(start[:-1]), start[-1].strip()
            b = int(end[:-1]), end[-1].strip()
        except (ValueError, IndexError):
            continue
        out.setdefault(chain, []).append((a, b, kind))
    return out


def _parse(path, code):
    from Bio.PDB import MMCIFParser, PDBParser

    name = path.name.lower()
    if name.endswith('.gz'):
        with path.open('rb') as raw, gzip.open(raw, 'rt', encoding='utf-8') as f:
            text = f.read()
        name = name[:-3]
    else:
        text = path.read_text(encoding='utf-8')
    if name.endswith(('.cif', '.mmcif')):
        parser, fmt = MMCIFParser, 'mmCIF'
    elif name.endswith(('.pdb', '.ent')):
        parser, fmt = PDBParser, 'PDB'
    else:
        raise ValueError('Choose a PDB or mmCIF file, optionally compressed with gzip.')
    try:
        reader = parser(QUIET=True)
        model = next(reader.get_structure('preview', StringIO(text)).get_models())
    except Exception as exc:
        raise ValueError(f'Could not read the first model of this {fmt} file.') from exc
    if code == '1JID':
        # The release example has only ATOM records. Its chain A matches PDB 1JID.
        text = (files(__package__) / 'data' / '1jid_ss.pdb').read_text()
    ranges = _pdb_ranges(text) if fmt == 'PDB' else _cif_ranges(reader._mmcif_dict)
    return model, fmt, _annotations(ranges)


def _coordinates(path, label, title, code='', include_sequence=False):
    import numpy as np
    from Bio.PDB import is_aa
    from Bio.Data.PDBData import protein_letters_3to1

    model, fmt, annotations = _parse(path, code)
    groups = {}
    sequences = {}
    for chain in model:
        for res in chain:
            name = res.resname.strip()
            if name in ('MG', 'ZN') and len(res) == 1:
                key = ('Magnesium' if name == 'MG' else 'Zinc', '')
                anchor = next(res.get_atoms())
            elif is_aa(res) and 'CA' in res:
                key, anchor = ('Protein', chain.id), res['CA']
            elif "C4'" in res or 'C4*' in res:
                key = ('DNA' if name in ('DA', 'DC', 'DG', 'DT', 'DI', 'DU') else 'RNA', chain.id)
                anchor = res["C4'"] if "C4'" in res else res['C4*']
            else:
                continue
            kind = key[0]
            if include_sequence and kind in ('Protein', 'RNA', 'DNA'):
                letter = protein_letters_3to1.get(name, 'X') if kind == 'Protein' else name.removeprefix('D')
                sequences.setdefault(key, []).append(letter)
            trace, atoms, details = groups.setdefault(key, ([], [], []))
            trace.append([*anchor.coord, res.id[1], res.id[2].strip()])
            atoms.extend((a.coord, len(trace) - 1) for a in res)
            if kind == 'Protein':
                pos = res.id[1], res.id[2].strip()
                ss = next((tag for lo, hi, tag in annotations.get(chain.id, []) if lo <= pos <= hi), 'C')
                axis = res['O'].coord - res['C'].coord if 'O' in res and 'C' in res else None
                details.append([ss, axis.astype(float).round(3).tolist() if axis is not None else None])
            elif kind in ('RNA', 'DNA'):
                # Actual ring coordinates. Do not fill missing bases or infer contacts.
                ring = ['N1', 'C2', 'N3', 'C4', 'C5', 'C6']
                if 'N9' in res:
                    ring += ['N7', 'C8', 'N9']
                sugar = ["O4'", "C1'", "C2'", "C3'", "C4'"]
                edge = [(1, 'O2'), (1, 'N2'), (3, 'N4'), (3, 'O4'), (5, 'O6'), (5, 'N6')]
                details.append({
                    'ring': [res[k].coord for k in ring] if all(k in res for k in ring) else [],
                    'sugar': [res[k].coord for k in sugar] if all(k in res for k in sugar) else [],
                    'edge': [[*res[k].coord, j] for j, k in edge if k in res],
                })

    layers, atoms = [], []
    for (kind, chain), (trace, points, details) in sorted(groups.items(), key=lambda pair: (
            not pair[0][1], pair[0][0] != 'Protein', pair[0][1])):
        index = len(layers)
        unit = {'Protein': 'amino acids', 'RNA': 'nucleotides', 'DNA': 'nucleotides'}.get(kind, 'ions')
        label_text = f'{kind} ({chain.strip()})' if chain.strip() else kind
        layers.append(dict(name=label_text, kind=kind, trace=trace, unit=unit, details=details))
        if (kind, chain) in sequences:
            layers[-1].update(chain=chain, native=''.join(sequences[kind, chain]))
        atoms.extend([*p, index, owner] for p, owner in points)
    if not any(chain for _, chain in groups):
        raise ValueError('No protein or nucleic acid backbone found in the first model.')

    # Fit the same camera to inputs in different coordinate frames.
    points = np.asarray(atoms, dtype=float)[:, :3]
    if not np.isfinite(points).all():
        raise ValueError('The file contains non-finite coordinates.')
    center = (points.min(0) + points.max(0)) / 2
    radius = max(4., float(np.linalg.norm(points - center, axis=1).max()))

    def centered(items):
        xyz = np.asarray([point[:3] for point in items], dtype=float) - center
        return [[*p, *item[3:]] for p, item in zip(xyz.round(3).tolist(), items)]

    for layer in layers:
        layer['trace'] = centered(layer['trace'])
        if layer['kind'] in ('RNA', 'DNA'):
            for base in layer['details']:
                for part, points in base.items():
                    if points:
                        base[part] = centered(points)
    return dict(label=label, title=title, code=code, format=fmt, layers=layers,
                atoms=centered(atoms), radius=round(radius, 3))


def reference_structure(code, include_sequence=False):
    for name, label, title in EXAMPLES:
        if name[:4].upper() == code:
            base = files('complexmpnn').parent / 'examples' if name == '1jid.pdb' else files(__package__) / 'data'
            return _coordinates(base / name, label, title, code, include_sequence)
    raise ValueError(f'Unknown reference structure: {code}')


def gallery(path=None):
    """A custom path is only read on request and never added to the public gallery."""
    if path:
        return [_coordinates(Path(path).expanduser(), 'Local file', 'Uploaded structure')]
    return [reference_structure(name[:4].upper()) for name, _, _ in EXAMPLES]
