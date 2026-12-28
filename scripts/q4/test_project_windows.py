import unittest

from project_windows import compare


class TestWindows(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(reads=40, pairs=40, inline_ids=120, bypass=0, misses=i,
                          direct=i*2**20, bytes=i*2**20, wait_us=i*1000, stage_us=i*7)
                     for i in (1, 3, 100, 4, 6)]

    def test_edges_units_and_interpolation(self):
        result = compare(self.rows, 2)
        self.assertEqual(result["early"]["MiB"], dict(mean=2, q1=1.5, median=2, q3=2.5))
        self.assertEqual(result["late"]["wait_ms"]["median"], 5)
        self.assertEqual(result["late"]["stage_us"]["mean"], 35)

    def test_overlap(self):
        with self.assertRaises(ValueError):
            compare(self.rows, 3)

    def test_validate_middle(self):
        for key in ("pairs", "direct", "stage_us"):
            rows = [r.copy() for r in self.rows]
            del rows[2][key]
            with self.assertRaises(ValueError):
                compare(rows, 2)
