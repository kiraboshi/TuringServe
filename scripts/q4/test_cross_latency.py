import json
from pathlib import Path
import tempfile
import unittest

from cross_latency import ARMS, summarize


class Latency(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        stock = Path(__file__).resolve().parents[2]/"docs/evaluation/q4-hybrid/stock3.json"
        for j, arm in enumerate(ARMS):
            path = self.root/("cross"+arm)
            path.mkdir()
            mode = 2 if arm.startswith("B") else 0
            (path/"env").write_text(f"TURINGSERVE_Q4_PROJECT={mode}\n")
            (path/"preflight.jsonl").write_text(json.dumps(dict(memory_pct=0, io_pct=0)))
            records = json.loads(stock.read_text())["stream"][:4]
            for i, row in enumerate(records):
                row.update(position=i, start_s=i*20, end_s=i*20+10-mode/2, wall=100+j*100+i*20,
                           ttft_ms=500+mode, memory_some_us=0, io_some_us=0,
                           memory_full_us=0, io_full_us=0)
                row["timings"]["prompt_ms"] = {"A1": 470, "B1": 467, "B2": 481, "A2": 474}[arm]
                row["timings"]["predicted_ms"] = 8000 if i else 500
            (path/"results").write_text("\n".join(map(json.dumps, records)))

    def test_opposite_signs(self):
        contrasts = summarize(self.root)
        self.assertEqual(len(contrasts), 6)
        for r in contrasts:
            self.assertTrue(r["strict_pair_pass"])
            self.assertEqual(r["saved_ms"]["ttft_ms"], -2)
            self.assertEqual(r["saved_ms"]["wall_ms"], 1000)

    def test_preflight_retry(self):
        p = self.root/"crossB2/preflight.jsonl"
        p.write_text(json.dumps(dict(memory_pct=1, io_pct=0))+"\n"+p.read_text())
        for r in summarize(self.root):
            self.assertEqual(r["strict_pair_pass"], r["order"] == "AB")
            self.assertTrue(r["measured_pass"])

    def test_tracing(self):
        with (self.root/"crossA1/env").open("a") as f:
            f.write("TURINGSERVE_Q4_IO=1\n")
        with self.assertRaises(ValueError):
            summarize(self.root)

    def test_stock_minus_mode2_in_both_orders(self):
        report = summarize(self.root)
        self.assertEqual([r["order"] for r in report], ["AB"]*3 + ["BA"]*3)
        for r in report:
            saved = r["saved_ms"]
            # A1-B1 and A2-B2 have opposite prompt signs despite equal TTFT deltas.
            prompt, residual = (3, -5) if r["order"] == "AB" else (-7, 5)
            self.assertEqual(saved["prompt_ms"], prompt)
            self.assertEqual(saved["residual_ms"], residual)
            self.assertEqual(saved["ttft_ms"], prompt + residual)

    def test_invalid_prompt(self):
        path = self.root/"crossB2/results"
        rows = list(map(json.loads, path.read_text().splitlines()))
        for bad in (None, True, 0, -1, float("nan"), 9001):
            rows[1]["timings"]["prompt_ms"] = bad
            path.write_text("\n".join(map(json.dumps, rows)))
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "invalid prompt timing"):
                summarize(self.root)
