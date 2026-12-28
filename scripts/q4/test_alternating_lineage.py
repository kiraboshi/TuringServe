import unittest
from alternating_lineage import lineage, opener_survived


def fixture(replace=False):
    pos = "(pos_min = 441, pos_max = 441, n_tokens = 442, "
    for i in range(6):
        prefix = f"id  0 | task {i} | "
        yield prefix + "processing task, is_child = 0"
        if i > 2:
            yield prefix + "Checking checkpoint with [441, 441] against 560..."
            yield prefix + "restored context checkpoint " + pos + "n_past = 442, size = 63 MiB)"
        if i == 3 and replace:
            yield prefix + "erased invalidated context checkpoint " + pos + "size = 63 MiB)"
        if i == 2 or (i == 3 and replace):
            yield prefix + "created context checkpoint 1 of 2 " + pos + "size = 63 MiB)"
        yield prefix + "stop processing: n_tokens = 574, truncated = 0"


class Lineage(unittest.TestCase):
    counts = [0, 0, 0, 442, 442, 442]

    def test_recreation(self):
        self.assertTrue(opener_survived(lineage(fixture(), self.counts)))
        self.assertFalse(opener_survived(lineage(fixture(True), self.counts)))

    def test_bad_evidence(self):
        for lines in (list(fixture())[:-1], [s for s in fixture() if "created" not in s],
                      [s.replace("n_past = 442", "n_past = 13") for s in fixture()],
                      [s.replace("task 4", "task 3") for s in fixture()]):
            with self.assertRaises(ValueError):
                lineage(lines, self.counts)
        with self.assertRaises(ValueError):
            lineage(fixture(), [0]*6)

    def test_reset_and_capacity(self):
        for erase in ("erased invalidated", "erasing old"):
            lines = [s.replace("441", "28").replace("442", "29")
                     .replace("erased invalidated", erase)
                     .replace("n_tokens = 29, size", "n_tokens = 29, pos_next = 28, size")
                     for s in fixture(True)]
            rows = lineage(lines, [0, 0, 0, 29, 29, 29])
            self.assertEqual([r["restored"][0] for r in rows[3:]], [2, 3, 3])
            with self.assertRaises(ValueError):
                lineage([s for s in lines if erase not in s], [0, 0, 0, 29, 29, 29])

    def test_eviction(self):
        for text in ("KV memory is evicted with n_past = 1", "resetting slot cache to re-prefill cleanly"):
            lines = list(fixture())
            lines.insert(8, "id  0 | task 3 | " + text)
            with self.assertRaises(ValueError):
                lineage(lines, self.counts)

    def test_warmup_reset_same_position(self):
        pos = "pos_min = 28, pos_max = 28, n_tokens = 29, "
        create = "created context checkpoint 1 of 2 (" + pos + "size = 63 MiB)"
        erase = "erased invalidated context checkpoint (" + pos + "n_swa = 0, pos_next = 28, size = 63 MiB)"
        release = "stop processing: n_tokens = 36, truncated = 0"
        launch = "processing task, is_child = 0"
        lines = [f"0.00 id  0 | task {i} | {event}" for i, events in
                 enumerate([[launch, create, release], [launch, erase, create, release],
                            [launch, erase, release]]) for event in events]
        records = lineage(lines, [0, 0, 0])
        self.assertEqual(records[1]["events"][0][1], 0)
        self.assertEqual(records[2]["events"][0][1], 1)
        with self.assertRaises(ValueError):
            lineage(lines[:4] + lines[5:], [0, 0, 0])
