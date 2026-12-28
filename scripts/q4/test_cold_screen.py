import json
import time
import unittest

from cold_screen import digest, parse_stream


class TestStream(unittest.TestCase):
    def lines(self, **updates):
        timing = dict(cache_n=0, predicted_n=384, predicted_ms=5000)
        timing.update(updates)
        for text, stop in [("a", None), ("β", None), ("", "length")]:
            row = dict(choices=[dict(index=0, delta=dict(content=text), finish_reason=stop)])
            if stop:
                row["timings"] = timing
            yield b"data: " + json.dumps(row).encode()
        yield b"data: [DONE]\n"

    def parse(self, lines):
        return parse_stream(lines, time.monotonic(), 384)

    def test_joined_text(self):
        self.assertEqual(self.parse(self.lines())["text_sha256"], digest("aβ"))

    def test_incomplete_or_cached(self):
        for fields in [dict(cache_n=1), dict(cache_n=None), dict(predicted_n=383),
                       dict(predicted_ms=0), dict(predicted_ms=float("nan"))]:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.parse(self.lines(**fields))

    def test_stream_end(self):
        lines = list(self.lines())
        for invalid in [lines[:-1], lines[:2] + lines[-1:], lines[:-1] + lines[-2:],
                        [line.replace(b'"length"', b'"stop"') for line in lines]]:
            with self.assertRaises(ValueError):
                self.parse(invalid)


if __name__ == "__main__":
    unittest.main()
