import unittest
from alternating import ARMS, FIXTURE, check, digest, plan, qualified


class Alternating(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(sum(len(plan(a)) for a in ARMS), 26)
        self.assertEqual([plan(a)[2][1] for a in ARMS[2:]], [False, True, True, False])
        for a in ARMS[2:]:
            self.assertEqual([k for k, _ in plan(a)], [0, 0, 17, 34, 17, 34])

    def test_reference(self):
        for key in (17, 34):
            prompt, answer = FIXTURE[key]
            self.assertEqual(int(answer), 1000 + 37 * key)
            self.assertIn(f"Item {key} = {answer}\n", prompt)
            row = dict(index=0, arm=f"cold{key}", key=key, reuse=False, match=True,
                       done=True, finish="stop", answer=answer, text_sha256=digest(answer),
                       prompt_sha256=digest(prompt), rendered_sha256=digest("chat" + prompt),
                       timings=dict(prompt_n=570, cache_n=0, predicted_n=5), seconds=1,
                       memory_some_us=0, io_some_us=0, ttft_ms=850)
            check(row, row["arm"], 0, {})
            i = 4 if key == 17 else 5
            turn = dict(row, arm="off1", index=i, reuse=True,
                        timings=dict(prompt_n=128, cache_n=442, predicted_n=5))
            check(turn, "off1", i, {key: row})
            for bad in (dict(rendered_sha256=digest("other")), dict(answer="1234"),
                        dict(done=False), dict(reuse=False), dict(index=2),
                        dict(timings=dict(prompt_n=128, cache_n=441, predicted_n=5))):
                with self.assertRaises(ValueError):
                    check(dict(turn, **bad), "off1", i, {key: row})
            self.assertTrue(qualified(turn))
            self.assertFalse(qualified(dict(turn, io_some_us=20000)))
            self.assertFalse(qualified(dict(turn, memory_some_us=10000)))

    def test_missing_renderer_stops_before_generation(self):
        from unittest.mock import patch
        from urllib.error import HTTPError
        from alternating import measure
        error = HTTPError("http://localhost/apply-template", 404, "missing", {}, None)
        with patch("alternating.post", side_effect=error), patch("alternating.query") as chat:
            with self.assertRaises(HTTPError):
                measure(1248, "cold17", 0, {})
            chat.assert_not_called()
