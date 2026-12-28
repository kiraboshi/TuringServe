import hashlib
import json
from pathlib import Path
import unittest

from opener_example import payloads


class OpenerExample(unittest.TestCase):
    def test_lookup_bodies(self):
        bodies = list(payloads("lookups"))
        self.assertEqual(len(bodies), 3)
        for body, key, reuse in zip(bodies, (17, 34, 34), (False, True, True)):
            message, = body["messages"]
            self.assertEqual(message["role"], "user")
            self.assertTrue(message["content"].endswith(f"Item {key} ="))
            self.assertEqual(body, dict(model="Qwen4-35B-A3B", messages=[message],
                                        temperature=0, seed=42, max_tokens=16,
                                        stream=True, cache_prompt=reuse))
        self.assertEqual(bodies[1], bodies[2])

    def test_separate_controls(self):
        reset, = payloads("reset")
        control, = payloads("control")
        self.assertIs(reset["cache_prompt"], False)
        self.assertEqual(control, dict(reset, cache_prompt=True))
        self.assertNotIn(control["messages"], [b["messages"] for b in payloads("lookups")])

    def test_both_archived_orders(self):
        root = Path(__file__).resolve().parents[2] / "docs/evaluation/q4-hybrid"
        bodies = [*payloads("reset"), *payloads("lookups"), *payloads("control")]
        counts = [(33, 0, 4), (570, 0, 5), (128, 442, 5), (128, 442, 5), (33, 0, 4)]
        for name in ("opener1.jsonl", "opener2.jsonl"):
            with self.subTest(archive=name):
                rows = [r for r in map(json.loads, (root/name).read_text().splitlines())
                        if r["size"] == 48 and r["opener"] is False]
                self.assertEqual([r["index"] for r in rows], [-1, 0, 1, 2, 3])
                self.assertEqual([r["answer"].strip() for r in rows], ["120", "1629", "2258", "2258", "120"])
                for body, row, expected in zip(bodies, rows, counts):
                    content = body["messages"][0]["content"]
                    self.assertEqual(hashlib.sha256(content.encode()).hexdigest(), row["prompt_sha256"])
                    self.assertIs(body["cache_prompt"], row["reuse"])
                    t = row["timings"]
                    self.assertEqual((t["prompt_n"], t["cache_n"], t["predicted_n"]), expected)
                    self.assertEqual(row["restored"], [expected[1]] if expected[1] else [])
