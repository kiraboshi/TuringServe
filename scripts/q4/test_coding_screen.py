import unittest
from unittest.mock import patch

from coding_screen import RESET, digest, history, requests, run, validate


class CodeTest(unittest.TestCase):
    def setUp(self):
        self.req = list(requests("always"))[1]
        self.row = dict(answer="D", text_sha256=digest("D"), index=1, policy="always",
                        match=True, done=True, finish="stop", reuse=True,
                        prompt_sha256=digest(history(self.req["messages"])),
                        timings=dict(prompt_n=45, cache_n=120, predicted_n=2))
        self.ref = dict(timings=dict(prompt_n=165, cache_n=0, predicted_n=2))

    def test_history(self):
        validate(self.row, self.req, self.ref)
        messages = self.req["messages"]
        for changed in [messages[::-1], messages[1:], messages[:-1]]:
            with self.assertRaises(ValueError):
                validate(self.row, dict(self.req, messages=changed), self.ref)

    def test_stale_or_extra(self):
        for text in ("B", "D ", "D\n"):
            with self.assertRaises(ValueError):
                validate(dict(self.row, answer=text, text_sha256=digest(text)), self.req)

    def test_count(self):
        self.ref["timings"]["prompt_n"] += 1
        with self.assertRaises(ValueError):
            validate(self.row, self.req, self.ref)

    def test_stop_on_first_error(self):
        from io import BytesIO, StringIO
        with patch("coding_screen.urlopen", return_value=BytesIO(b'[{"is_processing":false}]')), \
             patch("coding_screen.query_messages", return_value=dict(self.row, time=0)) as send:
            out = StringIO()
            with self.assertRaises(ValueError):
                run(1248, out)
            self.assertEqual(send.call_count, 1)
            self.assertEqual(send.call_args.args[3], RESET["messages"])
            self.assertEqual(len(out.getvalue().splitlines()), 1)
