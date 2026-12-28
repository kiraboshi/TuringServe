import unittest

from pool_sensitivity import STOCK, SIZES, candidates
from review_io import class_bounds, size_counts


class SensitivityTests(unittest.TestCase):
    def test_equal_payload_capacity(self):
        options = list(candidates())
        self.assertEqual(len(set(options)), 13)
        self.assertIn(STOCK, options)
        for slots in options:
            self.assertEqual(sum(n*s for n,s in zip(slots, SIZES)), 4717346816)

    def test_ambiguous_bounds(self):
        # 19 medium copies weigh the same as 13 small and 6 large.
        self.assertEqual(list(size_counts(19, 19*SIZES[1])), [(0, 19, 0), (13, 0, 6)])
        rows = [dict(misses=19, bytes=19*SIZES[1]), dict(misses=1, bytes=SIZES[0])]
        self.assertEqual(class_bounds(rows), dict(unique_steps=1, minimum=[1,0,0],
                                                  maximum=[14,19,6]))
