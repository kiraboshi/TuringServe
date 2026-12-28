import unittest
from pathlib import Path

from opener_replay import analyze, load_jsonl


class Replay(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[2] / "docs/evaluation/q4-hybrid"
        self.inputs = [load_jsonl(root / (name + ".jsonl"))
                       for name in ("lengths1", "opener1", "opener2")]

    def test_archive(self):
        results = analyze(*self.inputs)
        self.assertEqual(len(results), 6)
        for result in results:
            size = result["size"]
            groups = result["matched"]
            lookup = groups["lookups"]
            self.assertEqual(lookup["off"]["evaluated"], 256)
            self.assertEqual(lookup["on_minus_off"]["evaluated"], {16:154, 48:858, 80:1562}[size])
            self.assertEqual(groups["opener"]["on_minus_off"]["evaluated"], 0)
            self.assertLess(groups["unrelated"]["on_minus_off"]["wall_ms"], 0)
            self.assertEqual(groups["sequence"]["pair_within_bands"], size != 16)
            self.assertEqual(lookup["pair_within_bands"], size != 16 or result["order"] == 2)
        x = results[2]["matched"]["lookups"]["on_minus_off"]
        self.assertEqual(round(x["prefill_ms"]), 5435)
        self.assertEqual(round(x["wall_ms"]), 5459)

    def test_bad_evidence(self):
        row = self.inputs[1][2]
        for change in (dict(timings=dict(row["timings"], prompt_ms=float("nan"))),
                       dict(restored=[]), dict(memory_some_us=-1), dict(answer="wrong")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.inputs[1][2] = dict(row, **change)
                analyze(*self.inputs)

    def test_cross_run_parity(self):
        for row in self.inputs[2]:
            row["timings"]["predicted_n"] += 1
        with self.assertRaisesRegex(ValueError, "cross-run mismatch"):
            analyze(*self.inputs)
