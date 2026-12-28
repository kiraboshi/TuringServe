import json
import unittest

from compare_stage import COMMON, compare
from test_validate_capture import client_rows, PRE, request, START
from validate_stage import FIELDS


def miss(lines, step):
    # A feasible single small-matrix cache miss, including its direct bytes.
    pos = [i for i, line in enumerate(lines) if line.startswith("q4-io ")][step]
    lines[pos] = (lines[pos].replace("misses=0", "misses=1").replace("bytes=0", "bytes=401408")
                  .replace("direct=0", "direct=401408"))


class CompareStage(unittest.TestCase):
    def setUp(self):
        log = START + request(True, 16) + request(False, 384)
        self.on = (log, client_rows(), PRE.copy())
        self.off = ([s for s in log if not s.startswith("q4-stage")], client_rows(), PRE.copy())

    def test_equal_with_different_clocks(self):
        self.on[1][1]["timings"]["predicted_ms"] = 800
        self.on[1][0]["ttft_ms"] = 300
        self.on[0][:] = [s.replace("wait_us=0", "wait_us=22") for s in self.on[0]]
        report = compare(self.off, self.on)
        self.assertTrue(report["common_counters_match"] and report["pressure_eligible"])
        self.assertIsNone(report["first_divergence"])
        self.assertEqual(set(FIELDS)-set(COMMON), {"wait_us", "stage_us"})
        for key in ("ttft", "predicted_ms", "wait_us", "stage_us", "speed"):
            self.assertNotIn(key, json.dumps(report))

    def test_first_divergence(self):
        miss(self.on[0], 15)
        miss(self.off[0], 17)
        report = compare(self.off, self.on)
        first = report["first_divergence"]
        self.assertEqual((first["request"], first["step"], first["phase"]), ("warmup", 15, "decode"))
        self.assertEqual(first["differences"]["misses"], {"OFF": 0, "ON": 1})
        self.assertEqual(set(first["differences"]), {"misses", "bytes", "direct"})
        self.assertEqual(report["requests"]["measured"]["differing_steps"], 1)
        self.assertTrue(report["pressure_eligible"])
        self.assertFalse(report["common_counters_match"])

    def test_same_totals_shifted_steps(self):
        miss(self.off[0], 398)
        miss(self.on[0], 399)
        report = compare(self.off, self.on)
        self.assertEqual(report["first_divergence"]["step"], 382)
        self.assertEqual(report["requests"]["measured"], dict(steps=384, differing_steps=2))

    def test_pressure_independent(self):
        self.off[2].clear()
        self.on[1][0]["memory_some_us"] = 20000
        report = compare(self.off, self.on)
        self.assertTrue(report["common_counters_match"])
        self.assertFalse(report["pressure_eligible"])
        self.assertFalse(report["pressure"]["OFF"]["preflight"]["ok"])
        self.assertFalse(report["pressure"]["ON"]["warmup"]["ok"])

    def test_wrong_fixture_or_arm(self):
        for left, right in ((self.on, self.off), (self.off, self.off), (self.on, self.on)):
            with self.assertRaises(ValueError):
                compare(left, right)
        for capture, key in ((self.on, "text_sha256"), (self.off, "prompt_sha256")):
            original = capture[1][0][key]
            capture[1][0][key] = "wrong"
            with self.assertRaisesRegex(ValueError, "fixture"):
                compare(self.off, self.on)
            capture[1][0][key] = original
