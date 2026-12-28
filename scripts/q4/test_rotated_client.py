import io
import unittest
from unittest.mock import patch

from cold_screen import EXPECTED, PROMPTS
from cross_project import COUNTS, WARM
from rotated_client import collect_arm


class Client(unittest.TestCase):
    def exercise(self, name, order, failure=None):
        output = io.StringIO()
        sent = []
        gate = dict(seconds=5, memory_some_us=0, io_some_us=0)
        if failure == "preflight":
            gate["io_some_us"] = 100000

        def post(port, path, body):
            i = len(sent)
            self.assertEqual(path, "v1/chat/completions")
            self.assertFalse(body["cache_prompt"])
            self.assertEqual(body["messages"][0]["content"], PROMPTS[order[i]])
            self.assertEqual(body["max_tokens"], 384 if i else 16)
            sent.append(body)
            return io.BytesIO()

        def stream(response, start, limit):
            i = len(sent)-1
            key = order[i]
            text = EXPECTED[key] if i else WARM
            if failure == "hash" and not i:
                text = "bad"
            ms = 100000 if failure == "duration" and i == 1 else 500
            return dict(text_sha256=text, ttft_ms=100, done=True, finish="length",
                        timings=dict(cache_n=0, prompt_n=COUNTS[key], predicted_n=limit, predicted_ms=ms))

        def counters():
            return dict(memory_some_us=10000 if failure == "pressure" and sent else 0, io_some_us=0)

        with patch("repeat_decode.urlopen", return_value=io.BytesIO(b'[{"is_processing":false}]')), \
                patch("repeat_decode.post", side_effect=post), \
                patch("repeat_decode.parse_stream", side_effect=stream), \
                patch("repeat_decode.pressure", side_effect=counters), \
                patch("repeat_decode.time.monotonic", side_effect=range(9)):
            if failure:
                with self.assertRaises(ValueError):
                    collect_arm(name, 1248, output, gate)
            else:
                collect_arm(name, 1248, output, gate)
        self.assertEqual(len(sent), len(output.getvalue().splitlines()))
        return len(sent)

    def test_both_rotations(self):
        self.assertEqual(self.exercise("r1_1", (0, 1, 2, 0)), 4)
        self.assertEqual(self.exercise("r2_4", (0, 2, 0, 1)), 4)

    def test_fail_before_next_post(self):
        for failure, expected in (("preflight", 0), ("hash", 1), ("pressure", 1), ("duration", 2)):
            with self.subTest(failure=failure):
                self.assertEqual(self.exercise("r1_2", (0, 1, 2, 0), failure), expected)
