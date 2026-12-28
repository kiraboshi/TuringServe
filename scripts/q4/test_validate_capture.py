import unittest

from cold_screen import EXPECTED, PROMPTS, digest
from cross_project import WARM
from test_validate_stage import excerpt
from validate_capture import review

START = ["q4-pin: 120 tensors, 12656 MiB registered, budget 12900 MiB",
         "0.1 I srv    load_model: initializing slots, n_slots = 1",
         "TuringServe listening at http://127.0.0.1:1234"]
ALLOC = ("turing_moe_cache: allocated 4498.8 MiB (10920 slots, pools=1 slabs=1 "
         "admission=0; free VRAM before=5415.2 MiB)")
POST = "0.2 I srv  log_server_r: done request: POST /v1/chat/completions 127.0.0.1 200"
PRE = dict(seconds=5, memory_some_us=0, io_some_us=0)


def request(warm, count, full=False):
    rows = excerpt(full)
    naps = 1 if warm else 602
    rows[-6] = rows[-6].replace("naps_total=10", f"naps_total={naps}")
    if warm:
        rows = [line.replace("task 18", "task 7") for line in rows]
        rows[-6] = (rows[-6].replace("4734001152", "4744880128").replace("misses=0", "misses=24")
                    .replace("direct=0 stage_us=0", "direct=10878976 stage_us=60"))
        rows.insert(-6, ALLOC)
    rows[-4] = rows[-4].replace("/ 1 tokens", f"/ {count} tokens")
    rows[-3] = rows[-3].replace("/ 57 tokens", f"/ {56+count} tokens")
    rows[-1] = rows[-1].replace("= 56,", f"= {55+count},")
    decode = ["q4-io width=1 unique=320 bytes=0 reads=40 wait_us=0 cached=120 misses=0 "
              f"bypass=0 direct=0 stage_us=0 naps_total={naps+40*i} inline_ids=120 pairs=40"
              for i in range(1, count)]
    return rows[:-5] + [POST] + decode + rows[-5:]


def client_rows():
    return [dict(position=i, prompt_sha256=digest(PROMPTS[0]), done=True,
                          finish="length", text_sha256=EXPECTED[0] if i else WARM,
                          match=True if i else None, start_s=i*3, end_s=i*3+2, ttft_ms=250, wall=100+i*3,
                          timings=dict(predicted_n=n, prompt_n=56, cache_n=0, predicted_ms=500),
                          memory_some_us=0, memory_full_us=0, io_some_us=0, io_full_us=0)
                     for i, n in enumerate((16, 384))]


class Capture(unittest.TestCase):
    def setUp(self):
        self.w = request(True, 16)
        self.m = request(False, 384)
        self.log = START + self.w + self.m
        self.rows = client_rows()

    def test_controls(self):
        for full in (False, True):
            result = review(START + request(True, 16, full) + request(False, 384, full),
                            self.rows, PRE)
            self.assertTrue(result["structural_ok"] and result["pressure_eligible"])
            self.assertEqual(result["warmup"]["excluded_decode_rows"], 15)
            self.assertEqual(result["measured"]["excluded_decode_rows"], 383)

    def test_historical_warmup(self):
        self.rows[0].update(start_s=0.0005023119956604205, end_s=1.3811810849947506,
                            memory_some_us=30414, memory_full_us=30291,
                            io_some_us=23688, io_full_us=23501)
        result = review(self.log, self.rows, PRE)
        self.assertTrue(result["structural_ok"])
        self.assertAlmostEqual(result["pressure"]["warmup"]["memory_pct"], 2.20282955)
        self.assertFalse(result["pressure_eligible"])

    def test_pressure(self):
        for pre in ({}, dict(PRE, seconds=4), dict(PRE, memory_some_us=50000)):
            self.assertFalse(review(self.log, self.rows, pre)["pressure_eligible"])
        for i, field, value in [(0, "memory_some_us", 20000), (1, "io_some_us", 40000),
                                (0, "memory_full_us", None)]:
            rows = self.rows.copy()
            rows[i] = dict(rows[i], **{field: value})
            self.assertFalse(review(self.log, rows, PRE)["pressure_eligible"])

    def test_boundaries(self):
        for gap in (START, ["restart"], [self.w[0]], [self.w[2]], [POST], self.w):
            with self.assertRaises(ValueError):
                review(START + self.w + gap + self.m, self.rows, PRE)
        for log in (START + request(True, 15) + self.m, START + self.w + request(False, 383),
                    self.log + self.m, self.log[:-1], self.log[1:]):
            with self.assertRaises(ValueError):
                review(log, self.rows, PRE)

    def test_profile(self):
        for old, new in (("pairs=1", "pairs=0"), ("pairs=40", "pairs=0"),
                         ("misses=24", "misses=0"), ("10878976", "0"), ("4744880128", "4734001152"),
                         ("10920", "10921"), ("naps_total=602 ", "naps_total=1 "),
                         ("task 18", "task 7"), ("q4-stage layer=0", "invalid")):
            log = [line.replace(old, new) for line in self.log]
            self.assertNotEqual(log, self.log)
            with self.subTest(old=old), self.assertRaises(ValueError):
                review(log, self.rows, PRE)

    def test_client(self):
        for rows in (self.rows[::-1], self.rows[:1], self.rows * 2,
                     [dict(self.rows[0], text_sha256="bad"), self.rows[1]],
                     [self.rows[0], dict(self.rows[1], start_s=1)]):
            with self.assertRaises(ValueError):
                review(self.log, rows, PRE)

    def test_offline_timing(self):
        for index in (0, 1):
            for update in (dict(ttft_ms=0), dict(ttft_ms=2001), dict(ttft_ms=float("nan")),
                           dict(wall=0), dict(timings=dict(self.rows[index]["timings"], predicted_ms=2000.002))):
                rows = self.rows.copy()
                rows[index] = dict(rows[index], **update)
                with self.assertRaisesRegex(ValueError, "invalid timing"):
                    review(self.log, rows, PRE)
