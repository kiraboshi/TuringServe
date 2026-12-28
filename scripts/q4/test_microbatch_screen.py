import unittest

from microbatch_screen import cases, digest, validate


class PrefillTest(unittest.TestCase):
    def setUp(self):
        prompt, answer = list(cases(48))[1]
        self.row = dict(prompt_sha256=digest(prompt), answer=answer, text_sha256=digest(answer),
                        match=True, finish="stop", done=True, reuse=False, ttft_ms=1234,
                        timings=dict(cache_n=0, prompt_n=570, predicted_n=5, prompt_ms=1200))

    def test_valid(self):
        validate(self.row, 48)

    def test_invalid_stream(self):
        for fields in [dict(reuse=True), dict(answer="2258 "), dict(done=False),
                       dict(ttft_ms=float("nan")), dict(prompt_sha256="wrong")]:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                validate(dict(self.row, **fields), 48)

    def test_invalid_timings(self):
        for fields in [dict(cache_n=1), dict(prompt_n=569), dict(predicted_n=4),
                       dict(prompt_ms=0), dict(prompt_ms=float("inf"))]:
            timing = dict(self.row["timings"], **fields)
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                validate(dict(self.row, timings=timing), 48)


class PairTest(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        import json
        root = Path(__file__).resolve().parents[2]/"docs/evaluation/q4-hybrid"
        self.a, self.b = [json.loads((root/(name+".json")).read_text()) for name in ("mbA2", "mbB1")]

    def test_auto_slots_rejected(self):
        from compare_microbatch import compare
        with self.assertRaises(ValueError):
            compare(self.a, self.b)

    def test_pressure_threshold(self):
        from compare_microbatch import compare
        self.b["expert_slots"] = self.a["expert_slots"]
        self.b["requests"][0].update(start_s=0, end_s=1, memory_some_us=0, io_some_us=20000)
        self.assertFalse(compare(self.a, self.b)[0]["within_bands"])
        self.b["requests"][0]["io_some_us"] -= 1
        self.assertTrue(compare(self.a, self.b)[0]["within_bands"])
