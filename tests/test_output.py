"""Recovery summaries for repeated samples and missing labels."""
import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from complexmpnn import common, design


class OutputTests(unittest.TestCase):
    def test_recovery_uses_scored_positions_only(self):
        chains = [dict(kind='protein', chain_id='a', seq='000'),
                  dict(kind='protein', chain_id='b', seq='00')]
        batch = dict(S=torch.zeros(5, dtype=torch.long),
                     design_mask=torch.ones(5, dtype=torch.bool),
                     loss_mask=torch.tensor([True, False, False, False, False]))
        args = design.build_parser().parse_args(
            ['--input', 'test', '--out_dir', 'unused', '--interface_cutoff', '1'])
        model = Mock(fixed_atom_context=False)
        model.sample.return_value = {'S': torch.tensor([0, 1, 1, 1, 1])}
        model.marginal_log_probs.return_value = torch.zeros(5, 2)
        tokenizer = Mock()
        tokenizer.decode.side_effect = lambda ids, kind: ''.join(map(str, ids))
        with patch.object(design, 'parse_structure', return_value=chains), \
                patch.object(design, 'build_sample', return_value=batch), \
                patch.object(design, 'collate_complex', return_value=batch), \
                patch.object(common, 'interface_nodes', return_value=batch['design_mask']), \
                redirect_stdout(io.StringIO()):
            first, second = design.design_one(model, 'cpu', 'test.pdb', args,
                                              tokenizer, None, 32)
        self.assertEqual(first['sequence'], '011')
        self.assertEqual((first['n_designed'], first['n_scored']), (3, 1))
        self.assertEqual((first['recovery'], first['recovery_interface']), (1, 1))
        self.assertEqual(first['n_interface'], 1)
        self.assertIsNone(second['recovery'])
        self.assertIsNone(second['recovery_interface'])
        self.assertEqual(second['n_scored'], 0)

    def test_repeated_samples_count_chains_once(self):
        records = [
            dict(input_path='test.pdb', input_name='test', chain=chain,
                 sample=sample, type='protein', n_designed=3, n_scored=count,
                 recovery=recovery, score=0., n_interface=0, sequence='000')
            for sample in range(3)
            for chain, count, recovery in [('a', 1, 1.), ('b', 3, 0.), ('c', 0, None)]
        ]
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()) as log:
            common.write_outputs(records, directory, {'num_samples': 3})
            meta = json.loads((Path(directory) / 'metrics.json').read_text())
            with (Path(directory) / 'summary.tsv').open() as f:
                rows = list(csv.DictReader(f, delimiter='\t'))
        self.assertIn('Chains: 3  Samples: 3  Recovery: 50.00%', log.getvalue())
        self.assertEqual(len(rows), 9)
        self.assertEqual(rows[2]['recovery'], '')
        self.assertEqual(rows[2]['n_scored'], '0')
        self.assertEqual(meta['n_designed_chains'], 3)
        self.assertEqual(meta['mean_recovery'], 0.5)
        self.assertEqual(meta['weighted_recovery'], 0.25)
