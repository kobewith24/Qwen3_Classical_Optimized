"""Regression checks for the five paired results and original PUA code points."""
import hashlib
import json
import statistics
import unittest
from collections import Counter

from classical.core import read_jsonl
from scripts.ablation180 import FOLDER, GROUPS, metrics, validate


class OriginalPunctuationStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = json.loads((FOLDER / 'protocol.json').read_text(encoding='utf8'))
        cls.rows = list(read_jsonl(FOLDER / 'samples.jsonl'))

    def test_original_inputs_only(self):
        validate(self.rows, self.protocol)
        data = (FOLDER / 'samples.jsonl').read_bytes().replace(b'\r\n', b'\n')
        self.assertEqual(hashlib.sha256(data).hexdigest(), self.protocol['sample_sha256'])
        self.assertEqual(Counter(r['suite'] for r in self.rows), {'bench': 90, 'ood': 90})
        self.assertEqual(len({r['input_sha256'] for r in self.rows}), 180)
        self.assertEqual({r['id'] for r in self.rows if r['private']}, set(self.protocol['refreshed_ids']))
        self.assertEqual(len(self.protocol['refreshed_ids']), 5)
        self.assertEqual(sum(len(r['results']) for r in self.rows), 900)
        self.assertEqual(len({self.protocol['prompt_sha256'][g] for g in 'ABCD'}), 1)
        self.assertNotEqual(self.protocol['prompt_sha256']['B'], self.protocol['prompt_sha256']['E'])

    def test_no_private_letter_loss_or_substitution(self):
        private = [r for r in self.rows if r['private']]
        self.assertEqual(sorted(c for r in private for c in r['private']),
                         ['U+E5AB', 'U+E8D0', 'U+EA1F', 'U+EB3C', 'U+EEE5'])
        for row in private:
            for group in GROUPS:
                self.assertEqual(row['private'], row['results'][group]['private'])
        row = private[0]
        bad = dict(row, results={**row['results'], 'D': dict(row['results']['D'], private=[])})
        with self.assertRaisesRegex(ValueError, 'Original text changed'):
            metrics(bad, 'D')

    def test_recompute_aggregate_from_counts(self):
        for g, expected, kept in zip(GROUPS, (.3012, .3852, .7473, .8543, .8302),
                                     (148, 180, 156, 180, 180)):
            per_item = [metrics(r, g) for r in self.rows]
            self.assertEqual(sum(r['preserved'] for r in per_item), kept)
            self.assertEqual(round(statistics.fmean(r['score'] for r in per_item), 4), expected)
