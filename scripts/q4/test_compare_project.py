import unittest

from compare_project import ARMS, compare


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.arms = {name: [dict(position=i, ms_per_token=ms, psi_memory_pct=1,
                                 psi_io_pct=2, pressure_excluded=False) for i in range(1, 5)]
                     for name, ms in zip(ARMS, [25, 23, 22, 26])}

    def test_sign_and_threshold(self):
        report = compare(self.arms)
        self.assertEqual(report["common_positions"], [1, 2, 3, 4])
        self.assertEqual(report["b_minus_a_ms_per_token"][0], dict(position=1, AB=-2, BA=-4))
        self.assertTrue(report["direction"].startswith("lower B"))

    def test_unrounded_pressure(self):
        self.arms["B2"][0].update(psi_io_pct=2.000001, pressure_excluded=True)
        result = compare(self.arms)
        self.assertEqual(result["common_positions"], [2, 3, 4])
        self.assertEqual(result["b_minus_a_ms_per_token"][0], dict(position=1, AB=-2, BA=None))

    def test_no_common_positions(self):
        for i in range(4):
            self.arms["A1" if i % 2 else "B2"][i].update(psi_memory_pct=1.01, pressure_excluded=True)
        self.assertEqual(compare(self.arms)["direction"], "inconclusive")

    def test_conflict_or_tie(self):
        for ms in (26, 27):
            self.arms["B2"][0]["ms_per_token"] = ms
            self.assertEqual(compare(self.arms)["direction"], "inconclusive")

    def test_inconsistent_gate(self):
        self.arms["A1"][2]["psi_memory_pct"] = 1.00001
        with self.assertRaises(ValueError):
            compare(self.arms)

    def test_missing_position(self):
        self.arms["A2"].pop()
        with self.assertRaises(ValueError):
            compare(self.arms)
