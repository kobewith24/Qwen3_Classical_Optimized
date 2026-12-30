"""Public punctuation evidence remains reproducible without local model assets."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from scripts.ablation500 import FOLDER, load, paired, summarize, validate
from scripts.ablation180 import metrics
from classical.core import read_jsonl


class BalancedPunctuationStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.protocol = load()

    def test_selection_and_comparability(self):
        prior = FOLDER.parent / 'ablation180'
        history = json.loads((prior / 'protocol.json').read_text(encoding='utf8'))
        for key in ('groups', 'model_files', 'engine', 'example_ids', 'fingerprints', 'prompt_sha256'):
            self.assertEqual(self.protocol[key], history[key])
        previous = {r['input_sha256'] for r in read_jsonl(prior / 'samples.jsonl')}
        self.assertTrue(previous.isdisjoint(r['input_sha256'] for r in self.rows))
        self.assertEqual(len({r['source']['pageid'] for r in self.rows}), 342)
        self.assertEqual(sum(r['length'] for r in self.rows), 63230)
        self.assertEqual(sum(not r['reference_in_grammar'] for r in self.rows), 34)
        self.assertEqual(sum(len(r['results']) for r in self.rows), 2500)

    def test_aggregate_scores_and_recovered_bodies(self):
        results = summarize(self.rows)
        expected = {
            'A': (.2725, 384, 223), 'B': (.3759, 500, 278), 'C': (.7094, 425, 2),
            'D': (.8350, 500, 2), 'E': (.8567, 500, 0),
        }
        for g, (score, kept, copied) in expected.items():
            with self.subTest(group=g):
                self.assertAlmostEqual(results[g]['score'], score, places=4)
                self.assertEqual((results[g]['kept'], results[g]['copied']), (kept, copied))
        regained = [r for r in self.rows if not metrics(r, 'C')['preserved'] and metrics(r, 'D')['preserved']]
        self.assertEqual(len(regained), 75)

    def test_book_comparisons(self):
        change = paired(self.rows, self.protocol)
        self.assertEqual((change['D-E']['wins'], change['D-E']['losses']), (6, 44))
        self.assertLess(change['D-E']['leave_one_out'][1], 0)
        self.assertGreater(change['D-C']['leave_one_out'][0], 0)
        self.assertAlmostEqual(change['D-C']['delta'], .12562335671945116)
        self.assertAlmostEqual(change['D-E']['delta'], -.021644557850697462)

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'Intervals require NumPy')
    def test_stratified_intervals(self):
        change = paired(self.rows, self.protocol, intervals=True)
        for name, expected in {'D-C': (.0909, .1653), 'D-E': (-.0280, -.0154),
                               'D-B': (.4180, .4998)}.items():
            self.assertEqual(tuple(round(x, 4) for x in change[name]['ci95']), expected)

    def test_reject_bad_evidence(self):
        first, *rest = self.rows
        with self.assertRaisesRegex(ValueError, 'Missing'):
            validate(rest, self.protocol)
        with self.assertRaisesRegex(ValueError, 'group'):
            validate([dict(first, results={}), *rest], self.protocol)
        bad = dict(first['results'], D=dict(first['results']['D'], edits=1))
        with self.assertRaisesRegex(ValueError, 'Original text'):
            validate([dict(first, results=bad), *rest], self.protocol)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / 'protocol.json').write_bytes((FOLDER / 'protocol.json').read_bytes())
            (folder / 'samples.jsonl').write_bytes(b'{}\n')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                load(folder)
