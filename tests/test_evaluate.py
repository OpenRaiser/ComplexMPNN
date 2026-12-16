"""Check the evaluation summaries with fixed integer labels."""

import csv
import io
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from complexmpnn import evaluate


class MacroF1Tests(unittest.TestCase):
    def test_predicted_only_class_contributes_zero(self):
        # Class scores are 1, 0.8 and 0. The last label is absent from the target.
        score = evaluate.chain_macro_f1([0, 0, 0, 1, 1, 2], [0, 0, 0, 1, 1, 1])
        self.assertAlmostEqual(score, 0.6)

    def test_perfect_disjoint_and_empty_labels(self):
        self.assertEqual(evaluate.chain_macro_f1([7, 7], [7, 7]), 1)
        self.assertEqual(evaluate.chain_macro_f1([7], [8]), 0)
        self.assertTrue(math.isnan(evaluate.chain_macro_f1([], [])))

    def test_long_group_includes_1000(self):
        for kind in ('protein', 'rna', 'dna'):
            with self.subTest(kind=kind):
                specs = evaluate.buckets_for(kind)
                self.assertEqual([b for lo, hi, b in specs if lo <= 1000 < hi],
                                 [specs[2][2], 'len_all'])
                self.assertEqual([b for lo, hi, b in specs if lo <= 1001 < hi],
                                 ['len_all'])

    def run_evaluation(self, batch, predictions, *options):
        model = Mock()
        model.sample.return_value = {'S': torch.tensor(predictions)}
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'scores.tsv'
            argv = ['evaluate.py', '--ckpt', 'unused', '--jsonl', 'unused',
                    '--device', 'cpu', '--num-samples', str(len(predictions)),
                    '--out', str(path), *options]
            with patch.object(sys, 'argv', argv), \
                    patch.object(evaluate, 'load_model', return_value=(model, 'cpu', {})), \
                    patch.object(evaluate, 'ComplexDataset', return_value=[batch]), \
                    patch.object(evaluate, 'collate_complex', return_value=batch), \
                    redirect_stdout(output):
                self.assertEqual(evaluate.main(), 0)
            with path.open() as f:
                entries = list(csv.DictReader(f, delimiter='\t'))
            with path.with_name('scores_by_chain.tsv').open() as f:
                chains = list(csv.DictReader(f, delimiter='\t'))
            with path.with_name('scores_by_length.tsv').open() as f:
                groups = {r['bucket']: r for r in csv.DictReader(f, delimiter='\t')}
        return entries, chains, groups, output.getvalue()

    def test_chain_and_length_tables(self):
        # Two scored chains of different lengths and a masked third chain.
        batch = {
            'example_id': 'example',
            'S': torch.tensor([0, 0] + [1] * 50 + [2]),
            'type_vec': torch.full((53,), evaluate.TYPE_ID['rna']),
            'chain_idx': torch.tensor([0, 0] + [1] * 50 + [2]),
            'design_mask': torch.tensor([True] * 52 + [False]),
        }
        batch['loss_mask'] = batch['design_mask'].clone()
        entries, chains, groups, output = self.run_evaluation(batch, [
            [0, 2] + [1] * 50 + [1],
            [0, 0] + [0] * 50 + [1],
        ])
        columns = ['type', 'bucket', 'recovery', 'pooled', 'f1_chain', 'chains', 'positions']
        self.assertEqual(output.splitlines()[0].split(),
                         ['type', 'bucket', 'recovery', 'f1_chain', 'chains'])
        self.assertNotIn('sample_sd', output)
        self.assertEqual(list(groups['len_all']), columns)
        self.assertEqual([r['rna_positions'] for r in entries], ['52', '52'])
        self.assertEqual([(r['sample'], r['chain']) for r in chains],
                         [('0', '0'), ('0', '1'), ('1', '0'), ('1', '1')])
        self.assertEqual([r['f1_chain'] for r in chains],
                         ['0.333333', '1.000000', '1.000000', '0.000000'])
        self.assertEqual(groups['len_0_50']['f1_chain'], '0.666667')
        self.assertEqual(groups['len_50_100']['f1_chain'], '0.500000')
        overall = groups['len_all']
        self.assertEqual(overall['chains'], '2')
        self.assertEqual(overall['recovery'], '0.625000')
        self.assertAlmostEqual(float(overall['pooled']), 53 / 104, places=6)
        self.assertAlmostEqual(float(overall['f1_chain']), 7 / 12, places=6)

    def test_counts_and_mask_with_three_samples(self):
        # The first chain has 50 selected positions but only 49 valid labels.
        # The third has no usable positions, and the fourth is held fixed.
        batch = {
            'S': torch.zeros(54, dtype=torch.long),
            'type_vec': torch.full((54,), evaluate.TYPE_ID['rna']),
            'chain_idx': torch.tensor([0] * 50 + [1, 1, 2, 3]),
            'design_mask': torch.tensor([True] * 53 + [False]),
            'loss_mask': torch.tensor([True] * 49 + [False, True, True, False, True]),
        }
        predictions = [[0] * 49 + [1, 1, 1, 1, 1]] * 3
        entries, chains, groups, output = self.run_evaluation(batch, predictions, '--verbose')
        self.assertEqual([r['rna_positions'] for r in entries], ['51'] * 3)
        self.assertEqual(len(chains), 6)
        self.assertEqual((chains[0]['designed'], chains[0]['scored']), ('50', '49'))
        self.assertEqual(set(groups), {'len_0_50', 'len_50_100', 'len_all'})
        self.assertEqual(groups['len_50_100']['f1_chain'], '1.000000')
        overall = groups['len_all']
        self.assertEqual((overall['chains'], overall['positions']), ('2', '51'))
        self.assertEqual(overall['recovery'], '0.500000')
        self.assertEqual(overall['f1_chain'], '0.500000')
        self.assertAlmostEqual(float(overall['pooled']), 49 / 51, places=6)
        summary = next(s.split() for s in output.splitlines() if s.startswith('rna'))
        self.assertEqual(summary[:4], ['rna', '1', '2', '51'])
        self.assertEqual(summary[5], '0.5000')
        self.assertTrue(batch['design_mask'][49])

    def test_unscored_entry(self):
        batch = {
            'design_mask': torch.tensor([True]),
            'loss_mask': torch.tensor([False]),
        }
        with redirect_stderr(io.StringIO()) as errors, \
                self.assertRaisesRegex(SystemExit, 'No scored positions'):
            self.run_evaluation(batch, [[1]])
        self.assertIn('Skipped (no scored positions): 1', errors.getvalue())
