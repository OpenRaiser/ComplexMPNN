"""Saved-file checks for the notebook, using small example counts."""

import base64
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from complexmpnn import explorer
from complexmpnn.explorer.analysis import compare_run


class ExplorerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    @unittest.skipUnless(find_spec('IPython'), 'Notebook display requires IPython')
    def test_full_chain_alignment_and_partial_scoring(self):
        path = self.root / 'summary.tsv'
        head = 'input_name\tchain\ttype\tnative\tsequence\tlength\tn_designed\tn_scored\trecovery\n'
        row = 'example\tA\trna\tACGU\tAUGU\t4\t4\t'
        path.write_text(head + row + '4\t0.75\n')
        html = compare_run(self.root).data
        self.assertIn('3 of 4 positions matched', html)
        self.assertEqual(html.count('<mark>U</mark>'), 1)
        path.write_text(head + row + '2\t1.0\n')
        with self.assertRaisesRegex(ValueError, 'scored position'):
            compare_run(self.root)

    def read(self, table, mean, weighted, **fields):
        (self.root / 'summary.tsv').write_text(table)
        (self.root / 'metrics.json').write_text(json.dumps({
            'mean_recovery': mean, 'weighted_recovery': weighted, **fields,
        }))
        return explorer.read_run(self.root)

    def test_repeated_samples_and_missing_scores(self):
        table = 'input_path\tinput_name\tchain\tsample\tn_designed\tn_scored\trecovery\n'
        for i in range(3):
            table += f'/private/input\tprivate_name\tA\t{i}\t3\t1\t1\n'
            table += f'/private/input\tprivate_name\tB\t{i}\t3\t3\t0\n'
            table += f'/private/input\tprivate_name\tC\t{i}\t3\t0\t\n'
        run = self.read(table, 0.5, 0.25, n_designed_chains=3)
        self.assertEqual(len(run.rows), 9)
        self.assertIsNone(run.rows[2].recovery)
        self.assertEqual((run.mean, run.weighted), (0.5, 0.25))
        html = explorer.report(run)
        self.assertNotIn('private_name', html)
        self.assertNotIn('/private/input', html)
        with self.assertRaisesRegex(ValueError, 'chain count'):
            self.read(table, 0.5, 0.25, n_designed_chains=9)

    def test_legacy_summary(self):
        table = 'n_designed\trecovery\n10\t0.8\n30\t0.3\n'
        run = self.read(table, 0.55, 0.425)
        self.assertAlmostEqual(run.weighted, 0.425)
        with self.assertRaisesRegex(ValueError, 'weighted_recovery'):
            self.read(table, 0.55, 0.55)

    def test_no_scores(self):
        run = self.read('n_scored\trecovery\n0\t\n', None, None)
        self.assertIsNone(run.mean)
        self.assertIsNone(run.weighted)
        self.assertIn('No scored positions', explorer.report(run))

    def test_invalid_rows(self):
        for row in ['1\tnan', '2\t1.1', '3\t', '-1\t0.5']:
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, 'line 2'):
                self.read('n_scored\trecovery\n' + row, None, None)


class StructureTests(unittest.TestCase):
    def test_example_layers(self):
        examples = explorer.gallery()
        self.assertEqual({s['code']: [len(l['trace']) for l in s['layers']] for s in examples},
                         {'1JID': [114, 26, 2], '1UBQ': [76],
                          '1ZIH': [12], '1BNA': [12, 12]})
        for s in examples:
            self.assertTrue(all(0 <= point[3] < len(s['layers']) for point in s['atoms']))

    def test_cartoon_geometry(self):
        samples = {entry['code']: entry for entry in explorer.gallery()}
        for entry in samples.values():
            layers = entry['layers']
            for x, y, z, layer, index in entry['atoms']:
                self.assertIn(index, range(len(layers[layer]['trace'])))
            for layer in layers:
                if layer['unit'] == 'ions':
                    continue
                self.assertEqual(len(layer['details']), len(layer['trace']))
                if layer['kind'] in ('RNA', 'DNA'):
                    for base in layer['details']:
                        self.assertIn(len(base['ring']), (6, 9))
                        self.assertEqual(len(base['sugar']), 5)
                else:
                    self.assertEqual({kind for kind, _ in layer['details']}, {'C', 'H', 'E'})
        for code, position, tag in [('1JID', 45, 'H'), ('1JID', 81, 'E'), ('1UBQ', 23, 'H')]:
            chain = samples[code]['layers'][0]
            by_id = {p[3]: ss for p, (ss, _) in zip(chain['trace'], chain['details'])}
            self.assertEqual(by_id[position], tag)

    def test_cif_author_numbering(self):
        from complexmpnn.explorer.structures import _annotations, _cif_ranges

        fields = {
            '_struct_conf.conf_type_id': ['HELX_P'],
            '_struct_conf.beg_auth_asym_id': ['A'],
            '_struct_conf.beg_auth_seq_id': ['10'],
            '_struct_conf.end_auth_seq_id': ['20'],
        }
        self.assertEqual(_annotations(_cif_ranges(fields)), {'A': [((10, ''), (20, ''), 'H')]})

    def test_cartoon_assets_and_plain_file(self):
        text = explorer.report(explorer.example())
        self.assertIn('function cartoon(', text)
        self.assertIn('function renderer(', text)
        self.assertNotIn('__CARTOON__', text)
        self.assertNotIn('__RENDER__', text)
        # A local file without annotations must not pick up those of the demo.
        path = Path(explorer.__file__).parents[2] / 'examples' / '1jid.pdb'
        chain = explorer.gallery(path)[0]['layers'][0]
        self.assertEqual({s for s, _ in chain['details']}, {'C'})

    def test_custom_cif_and_pdb(self):
        import gzip

        with tempfile.TemporaryDirectory() as root:
            for name, fmt in [('1ubq.pdb', 'PDB'), ('1bna.cif', 'mmCIF')]:
                src = Path(explorer.__file__).parent / 'data' / (name + '.gz')
                path = Path(root, name)
                path.write_bytes(gzip.decompress(src.read_bytes()))
                example, = explorer.gallery(path)
                self.assertEqual(example, explorer.gallery(src)[0])
                self.assertEqual(example['format'], fmt)
                self.assertEqual(example['code'], '')
                self.assertNotIn(str(path), json.dumps(example))
            with self.assertRaisesRegex(ValueError, 'PDB or mmCIF'):
                invalid = Path(root, 'other.txt')
                invalid.write_text('text')
                explorer.gallery(invalid)


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(explorer._asset('data/1jid.json'))

    def test_recorded_counts(self):
        size = self.data['positions']
        frames = self.data['trajectory']
        self.assertEqual((len(frames), size), (51, 114))
        visible = 0
        for f in frames:
            visible += f['revealed'] - f['remasked']
            self.assertEqual(visible, f['visible'])
            self.assertTrue(0 <= f['matches'] <= visible <= size)
            self.assertTrue(0 <= f['revised'] <= f['revealed'])
        self.assertEqual((visible, frames[-1]['matches']), (size, 70))
        self.assertEqual(sum(f['remasked'] for f in frames), 52)
        self.assertEqual(sum(f['revised'] for f in frames), 4)
        self.assertEqual(self.data['sampleMatches'], [72, 74, 66, 72, 73, 69])
        self.assertEqual(self.data['consensusMatches'], 73)

    def test_context_counts(self):
        overall, interface, other = self.data['groups']
        self.assertEqual(self.data['samplesPerCondition'], 4)
        self.assertEqual(interface['positions'] + other['positions'], overall['positions'])
        self.assertEqual(overall['matches'], [287, 284, 231])
        self.assertEqual([a + b for a, b in zip(interface['matches'], other['matches'])],
                         overall['matches'])

    @unittest.skipUnless(find_spec('IPython'), 'Notebook display requires IPython')
    def test_results_follow_selected_example(self):
        self.assertIs(explorer.recorded_results, explorer.example_results)
        for code, counts in [('1JID', '71 of 114'), ('1UBQ', '76 of 76'),
                             ('1ZIH', '8 of 12'), ('1BNA', '12 of 12')]:
            with self.subTest(code=code):
                html = explorer.example_results(code).data
                self.assertIn(f'{code} · chain A', html)
                self.assertIn(counts, html)
                self.assertEqual('data-tab="profile"' in html, code == '1JID')

    def test_profile_matches_scored_positions(self):
        profile = self.data['maskedProfile']
        self.assertEqual(profile['resseqs'], list(range(5, 119)))
        self.assertEqual({len(v) for v in profile.values()}, {self.data['positions']})
        for best, native in zip(profile['confidence'], profile['native_prob']):
            self.assertTrue(0 <= native <= best <= 1)

    @unittest.skipUnless(find_spec('IPython'), 'Notebook display requires IPython')
    def test_notebook_and_download_share_the_report_layout(self):
        run = explorer.example()
        report = explorer.report(run)
        banner = explorer.header().data.split('</style>', 1)[1]
        self.assertIn('class="cx cx-header"', banner)
        self.assertEqual(report.count(banner), 1)
        link = explorer.download(run).data
        self.assertIn('download="ComplexMPNN_example.html"', link)
        payload = link.split('data:text/html;base64,', 1)[1].split('"', 1)[0]
        self.assertEqual(base64.b64decode(payload).decode('utf-8'), report)

    def test_recording_only_in_example_report(self):
        example = explorer.example()
        self.assertIn('data-tab="flow"', explorer.report(example))
        saved = type(example)(example.rows, example.mean, example.weighted)
        self.assertNotIn('data-tab="flow"', explorer.report(saved))
