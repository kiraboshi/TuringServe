import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path

from replay_routes import access, load, replay


class ReplayTests(unittest.TestCase):
    def test_touch_before_insert(self):
        pool = OrderedDict.fromkeys(range(20), 0)
        self.assertEqual(access(pool, 20, [20, 0]), 1)
        self.assertEqual(pool[0], 1)
        self.assertNotIn(1, pool)
        self.assertEqual(list(pool)[-2:], [0, 20])

    def test_aging_and_saturation(self):
        pool = OrderedDict.fromkeys(range(20), 7)
        pool[3] = 1
        access(pool, 20, [19, 20])
        self.assertNotIn(3, pool)
        self.assertEqual((pool[0], pool[15], pool[16], pool[19]), (6, 6, 7, 7))

    def test_pool_key_is_matrix_specific(self):
        pool = OrderedDict()
        keys = [(0, op, 10) for op in ("gate", "up", "down")]
        self.assertEqual(access(pool, 20, keys), 3)
        self.assertEqual(access(pool, 20, keys), 0)

    def test_reject_short_or_incompatible(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"partial.log"
            for text in ("", "q4-route-log blk.0.ffn_gate_exps.weight 0 6 1 2 3 4 5 6\n"):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    load(path)

    def test_reject_wrong_reference(self):
        with self.assertRaisesRegex(ValueError, "simulation mismatch"):
            replay([(39, "gate", 0, 7, bytes(range(8)))], (8417,), verify=True)
