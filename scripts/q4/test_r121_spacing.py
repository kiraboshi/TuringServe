"""R121 offline negative control. Run alongside test_opener_policy.py."""
import json
import unittest
from pathlib import Path

from r114_opener import SIZES, digest, fixture


class ShortOpener(unittest.TestCase):
    def test_hint_only_on_opener(self):
        self.assertEqual(SIZES[16], 218)
        for pos in range(6):
            off, answer = fixture(16, False, pos)
            on, other = fixture(16, True, pos)
            self.assertNotIn("shared_prefix_opener", off)
            if pos == 1:
                self.assertIs(on.pop("shared_prefix_opener"), True)
                self.assertIs(off["cache_prompt"], True)
            self.assertEqual((off, answer), (on, other))

    def test_historical_fixture(self):
        # Cached vs uncached history predates the hint and omits the append.
        path = Path(__file__).resolve().parents[2] / "docs/evaluation/q4-hybrid/lengths1.jsonl"
        rows = [r for r in map(json.loads, path.read_text().splitlines()) if r["size"] == 16]
        self.assertEqual(len(rows), 8)
        saves = ([90], [90], [90], [29], [13, 218], [218], [218], [33])
        for i, row in enumerate(rows):
            j = i % 4
            body, answer = fixture(16, False, (1, 2, 3, 5)[j])
            self.assertEqual(row["index"], j)
            self.assertIs(row["reuse"], i >= 4)
            self.assertEqual(row["prompt_sha256"], digest(body["messages"][0]["content"]))
            self.assertEqual(row["answer"], answer)
            self.assertEqual(row["text_sha256"], digest(answer))
            self.assertTrue(row["match"] and row["done"] and row["finish"] == "stop")
            t = row["timings"]
            self.assertEqual(t["prompt_n"] + t["cache_n"], 33 if j == 3 else 218)
            self.assertEqual(t["cache_n"], 13 if i >= 5 else 0)
            self.assertEqual(row["restored"], [13] if i >= 5 else [])
            self.assertEqual(row["created"], saves[i])


if __name__ == "__main__":
    unittest.main()
