import unittest
from itertools import permutations

from bench_eviction import SCANS, summarize


class OrderTests(unittest.TestCase):
    def setUp(self):
        orders = [order for order in permutations(SCANS) if order[0] > order[2]]
        cycle = [p for order in orders for p in (order, order[::-1])]
        self.samples = [(r, scan, 100+scan, 200+scan)
                        for r, order in enumerate(cycle*4) for scan in order]

    def test_paired_differences(self):
        result = summarize(self.samples)
        self.assertEqual(result[4]["paired_median_delta_ns"], -12)
        self.assertEqual(result[0]["lower_cpu_rounds"], 24)

    def test_reject_incomplete_or_unbalanced(self):
        for invalid in (self.samples[:-1], self.samples[::-1],
                        self.samples[:3] + self.samples[3:6][::-1] + self.samples[6:],
                        [(i//3, self.samples[i%6][1], 1, 1) for i in range(72)]):
            with self.assertRaises(ValueError):
                summarize(invalid)
