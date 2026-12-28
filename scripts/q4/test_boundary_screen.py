import json
import unittest
from pathlib import Path

from score_boundary import score


class BoundaryTest(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[2]/"docs/evaluation/q4-hybrid/boundary1.jsonl"
        self.rows = [json.loads(line) for line in path.read_text().splitlines()]

    def test_positions(self):
        self.assertEqual([r["relative"] for r in score(self.rows)], [-1, 0, 1])

    def test_stale(self):
        self.rows[2]["answer"] = self.rows[1]["answer"]
        with self.assertRaises(ValueError):
            score(self.rows)

    def test_raw_mismatch(self):
        self.rows[2]["ids"][0] += 1
        with self.assertRaises(ValueError):
            score(self.rows)

    def test_invalid_restore(self):
        row = self.rows[2]
        row["restored"] = [444]
        row["full_replay"] = False
        row["timings"].update(cache_n=444, prompt_n=128)
        with self.assertRaises(ValueError):
            score(self.rows)
