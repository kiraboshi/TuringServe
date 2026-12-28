import json
import tempfile
import unittest
from pathlib import Path

from rotated_project import load_jsonl, score


class Rotation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        source = Path(__file__).resolve().parents[2]/"docs/evaluation/q4-hybrid/stock3.json"
        data = json.loads(source.read_text())["stream"][:4]
        for block, order in enumerate(((0, 2, 3, 1), (0, 3, 1, 2)), 1):
            for launch, mode in enumerate((2, 0, 0, 2), 1):
                p = self.root / f"r{block}_{launch}"
                p.mkdir()
                (p/"env").write_text(f"TURINGSERVE_Q4_PROJECT={mode}\nTURINGSERVE_Q4_POOLS=1\n"
                                     "TURINGSERVE_EXPERT_CACHE_MB=4500\n")
                self.write(p/"preflight.jsonl", [dict(seconds=5, memory_some_us=49999, io_some_us=99999)])
                rows = []
                for pos, index in enumerate(order):
                    r = dict(data[index], position=pos, start_s=pos*11, end_s=pos*11+10,
                             wall=block*1000+launch*100+pos*11, memory_some_us=99999, io_some_us=199999)
                    r["timings"] = dict(r["timings"], predicted_ms=(8000 if mode else 9000)+100*launch)
                    rows.append(r)
                self.write(p/"results", rows)
        self.last = self.root/"r2_4"/"results"
        self.rows = load_jsonl(self.last)

    @staticmethod
    def write(path, rows):
        path.write_text("".join(json.dumps(r)+"\n" for r in rows))

    def test_orders(self):
        out = score(self.root)
        self.assertEqual(out["direction"], "all favor mode 2")
        contrasts = out["mode2_minus_mode0"]
        self.assertEqual(len(contrasts), 12)
        for i, row in enumerate(contrasts):
            self.assertEqual(row["fixture"], ("cloud", "library", "lighthouse", "library", "lighthouse", "cloud")
                             [(i//6)*3+i%3])
            self.assertAlmostEqual(row["delta_ms_per_token"], (-1100 if i%6 < 3 else -900)/384)

    def test_swap_with_relabelled_positions(self):
        rows = self.rows
        rows[1], rows[2] = rows[2], rows[1]
        for i in (1, 2):
            rows[i].update(position=i, start_s=11*i, end_s=11*i+10, wall=2400+i*11)
        self.write(self.last, rows)
        with self.assertRaisesRegex(ValueError, "fixture"):
            score(self.root)

    def test_failed_warmup_and_boundaries(self):
        for i, change in ((0, dict(text_sha256="bad")), (0, dict(memory_some_us=100000)),
                          (2, dict(io_some_us=200000)), (3, dict(done=False))):
            rows = self.rows.copy()
            rows[i] = dict(rows[i], **change)
            self.write(self.last, rows)
            with self.assertRaises(ValueError):
                score(self.root)

    def test_preflight(self):
        p = self.last.parent/"preflight.jsonl"
        window = load_jsonl(p)[0]
        for windows in ([dict(window, seconds=4.99)], [dict(window, io_some_us=100000)], [window, window]):
            self.write(p, windows)
            with self.assertRaises(ValueError):
                score(self.root)

    def test_tie_and_reversal(self):
        for ms in (9300, 9301):
            self.rows[2]["timings"]["predicted_ms"] = ms
            self.write(self.last, self.rows)
            self.assertEqual(score(self.root)["direction"], "inconclusive")

    def test_missing_pair(self):
        self.write(self.last, self.rows[:-1])
        with self.assertRaises(ValueError):
            score(self.root)
        self.last.unlink()
        with self.assertRaises(FileNotFoundError):
            score(self.root)

    def test_duplicate(self):
        first = self.root/"r2_1"/"results"
        self.last.write_bytes(first.read_bytes())
        with self.assertRaisesRegex(ValueError, "overlap"):
            score(self.root)
        self.last.unlink()
        self.last.hardlink_to(first)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            score(self.root)

    def test_wrong_mode(self):
        p = self.last.parent/"env"
        p.write_text(p.read_text().replace("PROJECT=2", "PROJECT=0"))
        with self.assertRaises(ValueError):
            score(self.root)

    def test_impossible_baseline(self):
        path = self.root/"r1_2"/"results"
        rows = load_jsonl(path)
        for ms in (100000, 10000.002):
            rows[1]["timings"]["predicted_ms"] = ms
            self.write(path, rows)
            with self.assertRaisesRegex(ValueError, "invalid timing"):
                score(self.root)
        rows[1]["timings"]["predicted_ms"] = 10000.001
        self.write(path, rows)
        self.assertEqual(score(self.root)["direction"], "all favor mode 2")
