import json
import unittest
from pathlib import Path

from score_lengths import score


class LengthTest(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[2]/"docs/evaluation/q4-hybrid/lengths1.jsonl"
        self.rows = [json.loads(line) for line in path.read_text().splitlines()]

    def test_control(self):
        result = score(self.rows)
        self.assertEqual(len(result), 6)
        self.assertTrue(all(r["unrelated"] == 13 and not r["above_control"] for r in result))

    def test_missing(self):
        with self.assertRaises(ValueError):
            score(self.rows[:-1])

    def test_wrong_opener(self):
        self.rows[4]["reuse"] = False
        with self.assertRaises(ValueError):
            score(self.rows)

    def test_unrelated_mismatch(self):
        self.rows[7]["restored"] = [442]
        with self.assertRaises(ValueError):
            score(self.rows)

    def test_above_control(self):
        self.rows[5]["timings"].update(cache_n=90, prompt_n=128)
        self.rows[5]["restored"] = [90]
        self.assertTrue(score(self.rows)[0]["above_control"])
