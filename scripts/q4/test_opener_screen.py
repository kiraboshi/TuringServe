import json
import unittest
from pathlib import Path

from score_openers import score


class OpenerTest(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[2]/"docs/evaluation/q4-hybrid/opener1.jsonl"
        self.rows = [json.loads(line) for line in path.read_text().splitlines()]

    def test_complete(self):
        self.assertEqual(len(score(self.rows)), 6)

    def test_reverse(self):
        path = Path(__file__).resolve().parents[2]/"docs/evaluation/q4-hybrid/opener2.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(len(score(rows, reverse=True)), 6)
        with self.assertRaises(ValueError):
            score(rows)
        with self.assertRaises(ValueError):
            score(self.rows, reverse=True)

    def test_mutations(self):
        for i, name, value in [(0, "reuse", True), (1, "opener", True),
                               (2, "restored", []), (3, "answer", "9999"),
                               (4, "prompt_sha256", "invalid")]:
            with self.subTest(field=name), self.assertRaises(ValueError):
                rows = self.rows.copy()
                rows[i] = dict(rows[i], **{name: value})
                score(rows)
