from dataclasses import replace
import unittest
from trial_ledger import verify, fixture


class RoundS(unittest.TestCase):
    def setUp(self):
        self.rows = list(fixture())

    def change(self, uid, **changes):
        return verify([replace(e, **changes) if e.uid == uid else e for e in self.rows])

    def test_published(self):
        r = verify(self.rows)
        self.assertEqual(r["timings"]["T1"], dict(pickup=3, initial=7, acceptance=21))
        self.assertIsNone(r["timings"]["T10"]["acceptance"])
        for k, n in dict(offered=2, reported=2, accepted=1, pending=1, corrections=1,
                         competing=1, duplicate_work=1, bytes_known=512, seconds_missing=1,
                         per_staffed_hour=20).items():
            self.assertEqual(r[k], n)

    def test_costs(self):
        r = self.change("e4", size=None, seconds=0)
        self.assertEqual((r["bytes_missing"], r["seconds_missing"]), (1, 0))
        self.assertEqual(self.change("e4", seconds=3)["seconds_known"], 3)

    def test_tie(self):
        r = self.change("e3", time=3)
        self.assertEqual((r["review"], r["accepted"], r["pending"]), (["T1"], 0, 2))

    def test_duplicates(self):
        self.assertEqual(verify(self.rows), verify(self.rows + self.rows))
        with self.assertRaises(ValueError):
            verify(self.rows + [replace(self.rows[2], time=7)])

    def test_correction(self):
        self.assertEqual(verify(self.rows[:6])["accepted"], 0)
        for change in [dict(ref="e5"), dict(ref="e6"), dict(actor="A")]:
            with self.assertRaises(ValueError):
                self.change("e8", **change)

    def test_cutoff(self):
        self.assertEqual(self.change("e8", time=61)["accepted"], 0)
        self.assertEqual(self.change("e8", time=60)["accepted"], 1)

    def test_report_before_claim(self):
        with self.assertRaisesRegex(ValueError, "stale"):
            self.change("e5", time=1)

    def test_archive_order(self):
        self.assertEqual(verify(self.rows), verify(reversed(self.rows)))
