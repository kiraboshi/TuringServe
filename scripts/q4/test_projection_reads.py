import unittest
from projection_reads import eligible, envelopes


class Reads(unittest.TestCase):
    rows = [dict(wall=5, start_s=0, end_s=1), dict(wall=6.01)]

    @staticmethod
    def samples(times):
        return [dict(wall=t, proc={"42/io": f"rchar: 5\nread_bytes: {int(t*100)}\n"})
                for t in times]

    def test_single_sample_is_unknown(self):
        row = envelopes(self.samples([1, 4, 5.5, 7]), self.rows)
        self.assertIsNone(row["interior_bytes"])
        self.assertTrue(row["overlaps_next"])
        self.assertEqual(row["startup_bytes"], 300)
        self.assertEqual(row["bracket_bytes"], 300)

    def test_two_samples(self):
        row = envelopes(self.samples([1, 4, 5.25, 5.5, 6]), self.rows)
        self.assertEqual(row["interior_bytes"], 25)
        self.assertFalse(row["overlaps_next"])

    def test_incomplete_or_changed_process(self):
        samples = self.samples([1, 4, 5.5, 7])
        with self.assertRaises(ValueError):
            envelopes(samples[:-1], self.rows)
        samples[-1]["proc"] = {"43/io": "read_bytes: 800"}
        with self.assertRaises(ValueError):
            envelopes(samples, self.rows)

    def test_all_stages_required(self):
        arm = dict(gates=["pass"], warmup="pass", measured=["pass"])
        self.assertTrue(eligible(arm))
        for bad in (dict(gates=["io", "pass"]), dict(warmup="memory"),
                    dict(measured=[]), dict(measured=["pass", "io"])):
            self.assertFalse(eligible(dict(arm, **bad)))
