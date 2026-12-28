import unittest

from prefill_bounds import bounds
from prefill_runs import estimate


class PrefillBounds(unittest.TestCase):
    def test_synthetic_witnesses(self):
        # Both cases reproduce the archived aggregates, with different policies.
        for small, large, full in [
            ([96]*3 + [95]*21, [92]*12 + [91]*3, 0),
            ([248]*13 + [26]*8 + [25]*3, [11]*3 + [10]*12, 13),
        ]:
            payload = packed = calls = 0
            for counts, down in ((small, "IQ3_S"), (large, "IQ4_XS")):
                for n in counts:
                    ids = [i % n for i in range(56*8)]
                    self.assertTrue(all(len(set(ids[i:i+8])) == 8 for i in range(0, len(ids), 8)))
                    for fmt in ("IQ3_XXS", "IQ3_XXS", down):
                        row = estimate(fmt, ids)
                        calls += row["policy"] == "full"
                        payload += row[row["policy"] + "_bytes"]
                        packed += row["packed_bytes"]
            self.assertEqual(sum(small)+sum(large)+8, 3668)
            self.assertEqual(payload, 4734001152)
            self.assertEqual(calls, 3*full)
            result = bounds(3660, payload)
            self.assertEqual(result["full_layers"], list(range(14)))
            self.assertEqual(result["overcopy_layers"], list(range(14)))
            self.assertEqual(result["excess_bytes"][int(full > 0)], payload-packed)

    def test_one_layer_boundaries(self):
        for n in (8, 191, 192, 193, 255, 256):
            copied = n if n < 192 else 256
            result = bounds(n, copied*306*4096, 1, 0)
            self.assertEqual(result["full_layers"], [int(n >= 192)])
            self.assertEqual(result["overcopy_layers"], [int(copied > n)])

    def test_impossible(self):
        for n, copied in [(7, 8), (191, 256), (192, 192), (257, 256)]:
            with self.assertRaises(ValueError):
                bounds(n, copied*332*4096, 0, 1)
        with self.assertRaises(ValueError):
            bounds(3660, 4734001153)
