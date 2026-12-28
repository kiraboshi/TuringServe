import json
import tempfile
import unittest
from pathlib import Path

from cross_project import ARMS, collect, review

ARCHIVE = Path(__file__).resolve().parents[2]/"docs/evaluation/q4-hybrid"


class CrossTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = []
        for i, name in enumerate(ARMS):
            p = Path(tmp.name)/name
            p.mkdir()
            self.paths.append(p)
            rows = json.loads((ARCHIVE/"stock3.json").read_text())["stream"][:4]
            for j, r in enumerate(rows):
                r.update(position=j, start_s=20*j, end_s=20*j+10, wall=100+20*j,
                         memory_some_us=100000, io_some_us=200000, memory_full_us=0, io_full_us=0)
                r["timings"]["predicted_ms"] = [9000, 8500, 8600, 9100][i] if j else 500
            self.write(p, rows)
            (p/"samples").write_text("".join(json.dumps(dict(wall=101+j*20, clocks="1600 MHz"))+"\n"
                                           for j in range(4)))
        self.rows = rows

    def write(self, path, rows):
        (path/"results").write_text("".join(json.dumps(r)+"\n" for r in rows))

    def test_signed_deltas(self):
        d = collect(self.paths)
        self.assertEqual(d["common_positions"], [1, 2, 3])
        for row in d["b_minus_a_ms_per_token"]:
            for order in ("AB", "BA"):
                self.assertAlmostEqual(row[order], -500/384)

    def test_one_exclusion(self):
        self.rows[2]["memory_some_us"] += 1
        self.write(self.paths[-1], self.rows)
        self.assertEqual(collect(self.paths)["direction"], "inconclusive")

    def test_conflict(self):
        self.rows[3]["timings"]["predicted_ms"] = 8100
        self.write(self.paths[-1], self.rows)
        self.assertEqual(collect(self.paths)["direction"], "inconclusive")

    def test_reject_invalid(self):
        p = self.paths[-1]
        for pos, change in [(0, dict(text_sha256="bad")), (1, dict(done=False)),
                            (2, dict(text_sha256=self.rows[1]["text_sha256"])),
                            (3, dict(prompt_sha256="wrong")), (3, dict(io_some_us=-1)),
                            (1, dict(timings=dict(self.rows[1]["timings"], cache_n=1))),
                            (2, dict(timings=dict(self.rows[2]["timings"], prompt_n=56)))]:
            rows = self.rows.copy()
            rows[pos] = dict(rows[pos], **change)
            self.write(p, rows)
            with self.assertRaises(ValueError):
                review(p)
        self.write(p, self.rows[:-1])
        with self.assertRaises(ValueError):
            review(p)
