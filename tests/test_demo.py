"""Check the notebook presets and summaries without sampling a model."""

import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from importlib.util import find_spec

from complexmpnn.explorer import live


class DemoTests(unittest.TestCase):
    release = Path(__file__).resolve().parents[1]

    def test_example_arguments(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(work.name)
        for task, chains in [('single-chain', 'A'), ('rna-chain', 'B'),
                             ('co-design', 'A,B'), ('partial', 'A,B')]:
            with self.subTest(task=task):
                # Stop at the process boundary after capturing the real argument list.
                with patch('complexmpnn.explorer.live.subprocess.run') as invoke:
                    invoke.return_value = SimpleNamespace(returncode=1, stdout='test boundary')
                    with self.assertRaisesRegex(RuntimeError, 'test boundary'):
                        live.run_example('1JID', 'cpu', self.release, task=task)
                command = invoke.call_args.args[0]
                self.assertEqual(command[command.index('--design_chains') + 1], chains)
                self.assertEqual('--design_mask' in command, task == 'partial')
                if task == 'partial':
                    self.assertEqual(Path(command[command.index('--design_mask') + 1]),
                                     self.release / 'examples' / 'design_mask.tsv')

    def test_fixed_positions_and_chain_counts(self):
        mask = self.release / 'examples' / 'design_mask.tsv'
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            head = ['chain', 'native', 'sequence', 'n_designed']

            def write(changed=False, joint=False):
                with (folder / 'summary.tsv').open('w', newline='') as stream:
                    table = csv.writer(stream, delimiter='\t')
                    table.writerow(head)
                    for chain, length, selected in [('A', 114, 9), ('B', 26, 7)]:
                        original = 'A' * length
                        sequence = 'C' + original[1:] if changed else original
                        table.writerow([chain, original, sequence, length if joint else selected])

            write()
            live._check_example_scope(folder, mask)
            counts = json.loads((folder / 'selection.json').read_text())
            self.assertEqual(counts, {'A': {'selected': 9, 'fixed': 105},
                                      'B': {'selected': 7, 'fixed': 19}})
            write(changed=True)
            with self.assertRaisesRegex(ValueError, 'outside the design mask'):
                live._check_example_scope(folder, mask)
            write(changed=True, joint=True)
            live._check_example_scope(folder, None)
            joint = json.loads((folder / 'selection.json').read_text())
            self.assertEqual(joint, {'A': {'selected': 114, 'fixed': 0},
                                     'B': {'selected': 26, 'fixed': 0}})

    @unittest.skipUnless(find_spec('IPython'), 'Notebook display requires IPython')
    def test_joint_card_uses_each_chains_scored_denominator(self):
        scores = SimpleNamespace(rows=[
            SimpleNamespace(chain='A', scored=8, recovery=.5),
            SimpleNamespace(chain='B', scored=7, recovery=1.0),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'selection.json').write_text(json.dumps(
                {'A': {'selected': 9, 'fixed': 105}, 'B': {'selected': 7, 'fixed': 19}}))
            (folder / 'metrics.json').write_text(json.dumps({'design_mask': 'design_mask.tsv'}))
            (folder / 'designed_sequences.fasta').write_text('>example_A\nA\n>example_B\nC\n')
            html = live.result_card(scores, folder).data
            self.assertIn('<th>A</th><td>9</td><td>105</td><td>8</td><td>50.00%</td>', html)
            self.assertIn('<th>B</th><td>7</td><td>19</td><td>7</td><td>100.00%</td>', html)
