"""Cross-check SLRU with explicit group pinning and a single recency list."""
import json
import random
import unittest
from collections import OrderedDict

from segmented_lru import BASELINE, Pool, STOCK, group, load, SIZES


class Pinned:
    def __init__(self, cap):
        self.cap = cap
        self.recency = OrderedDict()
        self.hot = set()

    def visit(self, keys):
        pinned = set(keys)
        missing = {k for k in keys if k not in self.recency}
        for k in keys:
            if k in missing:
                continue
            self.recency.move_to_end(k)
            self.hot.add(k)
            if len(self.hot) > self.cap*3//4:
                old = next(i for i in self.recency if i in self.hot)
                self.hot.remove(old)
                self.recency.move_to_end(old)
        for k in keys:
            if k in missing:
                if len(self.recency) == self.cap:
                    victim = next(i for i in self.recency if i not in self.hot and i not in pinned)
                    del self.recency[victim]
                self.recency[k] = None
        return len(missing)


class Tests(unittest.TestCase):
    def test_promote_demote(self):
        p = Pool(8)
        for i in range(0,8,2):
            self.assertEqual(p.visit([i,i+1]),2)
        for i in range(0,8,2):
            self.assertEqual(p.visit([i,i+1]),0)
        self.assertEqual(list(p.probation),[0,1])
        self.assertEqual(p.visit([9,0]),1)
        self.assertEqual(list(p.probation),[2,9])
        self.assertEqual(list(p.protected),[3,4,5,6,7,0])

    def test_explicit_pinning(self):
        rng = random.Random(97)
        a, b = Pool(32), Pinned(32)
        for _ in range(1000):
            keys = rng.sample(range(53),8)
            self.assertEqual(a.visit(keys),b.visit(keys))
            self.assertEqual(list(a.protected),[k for k in b.recency if k in b.hot])
            self.assertEqual(list(a.probation),[k for k in b.recency if k not in b.hot])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            Pool(31)
        for bad in ([1,1],range(9)):
            with self.assertRaises(ValueError):
                Pool(32).visit(bad)

    def test_totals(self):
        result = json.loads(BASELINE.with_name("segmented-lru.json").read_text())
        for metric in ("scan16_bytes","slru_bytes","delta_bytes"):
            for phase in ("prefill","decode","total"):
                self.assertEqual(result["totals"][phase][metric],
                                 sum(t[phase][metric] for t in result["tasks"].values()))
            for t in result["tasks"].values():
                self.assertEqual(t["total"][metric],t["prefill"][metric]+t["decode"][metric])


def verify_archive(path):
    caches = [Pinned(n) for n in STOCK]
    pools = [Pool(n) for n in STOCK]
    total = 0
    for row in load(path):
        b, keys = row[2], group(row)
        misses = caches[b].visit(keys)
        if misses != pools[b].visit(keys):
            raise ValueError("reference mismatch")
        total += misses*SIZES[b]
    print(total)
