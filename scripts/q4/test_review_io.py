import unittest

from review_io import feasible_payload, review

OPEN = "slot launch_slot_: id  0 | task 17 | processing task, is_child = 0"
PREFILL = "q4-io width=1 unique=3822 bytes=4937777152 cached=3 misses=0 bypass=0"
STEP = "q4-io width=1 unique=320 bytes=401408 cached=120 misses=1 bypass=0"
LOG = f"""loading model 'Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
initializing slots, n_slots = 1
no implementations specified for speculative decoding
{OPEN}
{PREFILL}
{STEP}
{STEP}
slot print_timing: id  0 | task 17 | eval time = 4 ms / 3 tokens
slot release: id  0 | task 17 | stop processing: n_tokens = 55, truncated = 0
"""


class TestIO(unittest.TestCase):
    def test_excludes_width_one_prefill(self):
        row, = review(LOG)
        self.assertEqual((row["payload_bytes"], row["misses"], row["lookups"]),
                         (802816, 2, 1920))
        self.assertIsNone(row["direct_bytes"])

    def test_size_classes(self):
        for size in (401408, 450560, 557056):
            self.assertTrue(feasible_payload(1, size))
        self.assertTrue(feasible_payload(960, 414711808))
        self.assertFalse(feasible_payload(129, 129*557056))
        self.assertFalse(feasible_payload(641, 641*401408))
        with self.assertRaises(ValueError):
            review(LOG.replace("401408", "405504", 1))

    def test_zero_misses(self):
        row, = review(LOG.replace(STEP, STEP.replace("401408", "0").replace(
            "misses=1", "misses=0") + " direct=0"))
        self.assertIsNone(row["bytes_per_miss"])
        self.assertEqual(row["direct_bytes"], 0)

    def test_reject_ambiguous_or_incomplete(self):
        for old, new in [(OPEN, OPEN+"\n"+OPEN), (OPEN, ""), (STEP, PREFILL),
                         (PREFILL, STEP), (STEP+"\n", ""), ("task 17 | stop", "task 18 | stop"),
                         ("slots = 1", "slots = 2"), ("Qwen4", "other"), ("bytes=401408", ""),
                         ("cached=120", "cached=119"), ("truncated = 0", "truncated = 1"),
                         ("misses=1", "misses=961"), ("unique=320", "unique=319")]:
            with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                review(LOG.replace(old, new, 1))
