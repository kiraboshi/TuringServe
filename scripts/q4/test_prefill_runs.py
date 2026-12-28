import unittest

from prefill_runs import controls, estimate, report


class PrefillRuns(unittest.TestCase):
    def test_cutoff_and_fragmentation(self):
        rows = list(report(controls()))
        self.assertEqual([r["unique"] for r in rows], [191, 191, 192, 192, 193, 193])
        self.assertEqual([r["policy"] for r in rows], ["packed"]*2 + ["full"]*4)
        self.assertEqual([r["packed_runs"] for r in rows], [1, 66, 1, 65, 1, 64])
        for r in rows:
            self.assertEqual(r["source"], "synthetic")
            self.assertEqual(r["packed_remap_bytes"], 800)
            self.assertEqual(r["packed_bytes"], r["unique"]*401408)
            self.assertEqual(r["full_bytes"], 102760448)

    def test_sorted_union_and_no_wrap(self):
        ids = [255, 0, 3, 2, 1, 4, 6, 5]
        for fmt, unit in (("IQ3_S", 450560), ("IQ4_XS", 557056)):
            row = estimate(fmt, ids + ids[::-1])
            self.assertEqual(row["packed_runs"], 2)
            self.assertEqual(row["packed_bytes"], 8*unit)
            self.assertEqual(row["packed_remap_bytes"], 64)

    def test_full_coverage(self):
        row = estimate("IQ3_XXS", list(range(256)))
        self.assertEqual(row["packed_bytes"], row["full_bytes"])
        self.assertEqual(row["packed_runs"], 1)

    def test_bad_inputs(self):
        for ids in ([], [1], [-1]*8, [256]*8, [False]*8, [0.0]*8):
            with self.assertRaises(ValueError):
                estimate("IQ3_S", ids)
        with self.assertRaises(ValueError):
            estimate("unknown", list(range(8)))
