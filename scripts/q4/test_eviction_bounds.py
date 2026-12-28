"""Check future-aware cache against all legal victim choices on tiny traces."""
import unittest
from collections import OrderedDict
from itertools import combinations, product

from eviction_bounds import oracle
from replay_routes import access


def exhaustive(groups, cap):
    states = {frozenset(): 0}
    for keys in groups:
        required = frozenset(keys)
        following = {}
        for old, cost in states.items():
            new_cost = cost + len(required-old)
            spare = old-required
            for keep in combinations(spare, min(len(spare), cap-len(required))):
                state = required.union(keep)
                following[state] = min(new_cost, following.get(state, new_cost))
        states = following
    return min(states.values())


class EvictionTests(unittest.TestCase):
    def test_all_short_pair_sequences(self):
        for groups in product(combinations(range(4), 2), repeat=4):
            self.assertEqual(oracle(groups, 3), exhaustive(groups, 3))

    def test_eight_protected(self):
        groups = [tuple(range(i, i+8)) for i in (0, 2, 4, 1, 0, 3, 5, 0)]*2
        self.assertEqual(oracle(groups, 10), exhaustive(groups, 10))
        with self.assertRaises(ValueError):
            oracle(groups, 7)

    def test_scan_visits(self):
        for scan in (0, 4, 16):
            pool = OrderedDict.fromkeys(range(32), 3)
            pool[5] = 0
            stats = dict(visits=0, evictions=0)
            access(pool, 32, [0, 32], scan=scan, stats=stats)
            self.assertEqual(stats, dict(visits=min(scan, 5), evictions=1))
            self.assertIn(0, pool)
            self.assertNotIn(5 if scan == 16 else 1, pool)

    def test_no_visits_for_empty_slots(self):
        stats = dict(visits=0, evictions=0)
        access(OrderedDict(), 32, range(8), stats=stats)
        self.assertEqual(stats, dict(visits=0, evictions=0))
