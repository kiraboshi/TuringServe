import copy
import json
import tempfile
import unittest
from pathlib import Path

from nap_screen import FIXED, score, summarize_prefix


class NapScreen(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"screen.jsonl"
        stock = Path(__file__).resolve().parents[2]/"docs/evaluation/q4-hybrid/stock3.json"
        data = json.loads(stock.read_text())["stream"][:4]
        self.arms = []
        for i, nap in enumerate((150, 100, 100, 150)):
            rows = copy.deepcopy(data)
            for pos, row in enumerate(rows):
                row.update(position=pos, start_s=pos*11, send_s=pos*11+0.01, end_s=pos*11+10,
                           wall=1000+i*200+pos*11, memory_some_us=0, io_some_us=0)
                row["timings"]["predicted_ms"] = 8000 + nap + 10*i
            env = {"TURINGSERVE_Q4_"+k: str(v) for k,v in dict(FIXED, NAP_US=nap).items()}
            env["TURINGSERVE_EXPERT_CACHE_MB"] = "4500"
            before = dict(pid=555, start_ticks=100+i*20000, utime=200, stime=100,
                          begin_s=10.95, end_s=10.96)
            after = dict(before, utime=1200+i, stime=200, begin_s=43.01, end_s=43.02)
            self.arms.append(dict(env=env, slots=10920, pinned_mib=12656, guards_ok=True,
                                  launch_s=80+i*200, cleanup_s=150+i*200, origin_wall=1000+i*200,
                                  clk_tck=100, origin_s=100+i*200, before=before, after=after,
                                  preflight=dict(seconds=5, memory_some_us=0, io_some_us=0), rows=rows))

    def evaluate(self, arms):
        self.path.write_text("".join(json.dumps(a)+"\n" for a in arms))
        return score(self.path)

    def test_units_order_and_pid_reuse_between_launches(self):
        result = self.evaluate(self.arms)
        left, right = result["delta_100_minus_150"]
        self.assertAlmostEqual(left["decode_ms"], -40/384)
        self.assertAlmostEqual(right["decode_ms"], -60/384)
        self.assertAlmostEqual(left["cpu_ms"], 10/1152)
        self.assertAlmostEqual(right["cpu_ms"], -10/1152)
        self.assertAlmostEqual(result["per_generated_token"][0]["cpu_ms"], 11000/1152)

    def test_replay_and_deadlines(self):
        for change in ("copy", "shift", "late", "equal", "wall"):
            arms = copy.deepcopy(self.arms)
            if change == "copy":
                arms[2]["rows"] = arms[1]["rows"]
            elif change == "shift":
                for key in ("launch_s", "origin_s", "origin_wall", "cleanup_s"):
                    arms[3][key] += 1000
                for row in arms[3]["rows"]:
                    row["wall"] += 1000
            elif change == "late":
                arms[0]["cleanup_s"] = 261
            elif change == "equal":
                arms[0]["before"]["end_s"] = 11
            else:
                arms[1]["rows"][2]["wall"] += 0.1
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.evaluate(arms)

    def test_verdict_and_cpu_threshold(self):
        self.assertEqual(self.evaluate(self.arms)["verdict"], "all favor 100")
        for extra in (0, 1):
            self.arms[1]["rows"][1]["timings"]["predicted_ms"] = 8150 + extra
            result = self.evaluate(self.arms)
            self.assertLess(result["delta_100_minus_150"][0]["decode_ms"], 0)
            self.assertEqual(result["verdict"], "inconclusive")
        for ticks in (3, 4):
            self.arms[1]["after"]["utime"] = 1200 + ticks
            self.assertEqual(self.evaluate(self.arms)["delta_100_minus_150"][0]["cpu_increase"],
                             ticks == 4)

    def test_prefix_validation(self):
        for n in range(1, 5):
            self.assertEqual(len(summarize_prefix(self.arms[:n])), n)
        pending = [dict(a, guards_ok=False) for a in self.arms]
        self.assertEqual(len(summarize_prefix(pending, pending=True)), 4)
        with self.assertRaises(ValueError):
            self.evaluate(pending)
        for bad in ([], self.arms*2, self.arms[:1]*2, self.arms[1:2]):
            with self.assertRaises(ValueError):
                summarize_prefix(bad)
        with self.assertRaises(ValueError):
            self.evaluate(self.arms[:2])

    def test_rejections(self):
        for path, value in [
                (("env", "TURINGSERVE_Q4_NAP_US"), "100"), (("clk_tck",), 1000),
                (("guards_ok",), False), (("origin_s",), 10), (("slots",), 8730),
                (("before", "end_s"), 11.1), (("after", "start_ticks"), 12),
                (("after", "pid"), 444), (("after", "stime"), 90),
                (("after", "utime"), True), (("after", "begin_s"), 42.9),
                (("preflight", "memory_some_us"), 50000), (("rows", 0, "io_some_us"), 200000),
                (("rows", 1, "send_s"), 11.08), (("rows", 3, "text_sha256"), "wrong"), (("rows", 2, "done"), False)]:
            arms = copy.deepcopy(self.arms)
            obj = arms[3]
            for key in path[:-1]:
                obj = obj[key]
            obj[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.evaluate(arms)
        with self.assertRaises(ValueError):
            self.evaluate(self.arms[:3])
