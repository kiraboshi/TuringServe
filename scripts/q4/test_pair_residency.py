"""Offline model of two project_locked calls. No CUDA or timing simulation."""
import unittest


class Pool:
    def __init__(self, size, initial=(), full=True):
        # Physical indices never move. The list runs from MRU to LRU.
        self.order = list(range(size))
        self.keys = list(initial)
        self.keys.extend(("old", i) if full else None for i in range(len(initial), size))
        self.heat = [0 if not full or i < len(initial) else 7 for i in self.order]
        self.loads = []

    def promote(self, slot):
        self.order.remove(slot)
        self.order.insert(0, slot)

    def insert(self, key):
        # A duplicate initially missing key can now hit on the second pass.
        if key in self.keys:
            slot = self.keys.index(key)
        else:
            slot = self.order[-1]
            if self.keys[slot] is not None:
                for candidate in reversed(self.order[-16:]):
                    if self.heat[candidate] == 0:
                        slot = candidate
                        break
                    self.heat[candidate] -= 1
                    if self.heat[candidate] < self.heat[slot]:
                        slot = candidate
            self.keys[slot] = key
            self.heat[slot] = 0
            self.loads.append(key)
        self.promote(slot)
        return slot

    def project(self, base, ids):
        keys = [(base, expert) for expert in ids]
        slots = []
        for key in keys:
            if key in self.keys:
                slot = self.keys.index(key)
                self.heat[slot] = min(7, self.heat[slot] + 1)
                self.promote(slot)
                slots.append(slot)
            else:
                slots.append(None)
        return [self.insert(key) if slot is None else slot
                for key, slot in zip(keys, slots)]


class PairResidency(unittest.TestCase):
    def test_resident_through_launch(self):
        unique = tuple(range(8))
        repeated = (1, 2, 1, 3, 2, 4, 4, 1)
        for size in (32, 320):
            for ids in (unique, repeated):
                for warm in (None, 0, 3, 8):
                    with self.subTest(size=size, ids=ids, warm=warm):
                        bases = ("gate", "up")
                        initial = [(b, i) for b in bases for i in range(warm or 0)]
                        pool = Pool(size, initial, full=warm is not None)
                        gate = pool.project("gate", ids)
                        up = pool.project("up", ids)
                        expected = [(b, i) for b in bases for i in ids]
                        self.assertEqual([pool.keys[s] for s in gate + up], expected)
                        self.assertEqual(sorted(pool.loads), sorted(set(expected) - set(initial)))

    def test_undersized_pool_can_evict_gate(self):
        # Fifteen hits put the oldest gate inside a sixteen-slot victim scan.
        initial = [("gate", i) for i in range(8)] + [("up", i) for i in range(7)]
        pool = Pool(30, initial)
        gate = pool.project("gate", range(8))
        pool.project("up", range(8))
        self.assertEqual(pool.keys[gate[0]], ("up", 7))


if __name__ == "__main__":
    unittest.main()
