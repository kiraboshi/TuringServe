import json
import unittest
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import Mock, patch

from cold_screen import EXPECTED, PROMPTS
from collect_stage import collect, Identity
from cross_project import WARM
from test_validate_capture import START, PRE, request

ZERO = dict(memory_some_us=0, memory_full_us=0, io_some_us=0, io_full_us=0)


class Collector(unittest.TestCase):
    def setup_arm(self, mode="ON"):
        self.identity = Identity("pid-start", "a"*64, mode, "1" if mode == "ON" else None, "1")
        self.start = START[:-1] + [START[-1]+" (lab API disabled, authentication enabled)"]
        self.warm = request(True, 16)
        self.measured = request(False, 384)
        if mode == "OFF":
            self.warm = self.without_stage(self.warm)
            self.measured = self.without_stage(self.measured)
        self.ticks = [10, 10.25, 11, 12, 12.5, 14]
        self.decode = [100, 1000]
        self.sent = []
        self.events = []
        self.opts = dict(mode=mode, port=1234, credential="synthetic", expected=self.identity,
                         observe=lambda: self.identity, pressure=lambda: ZERO, preflight=PRE,
                         transport=self.transport, log=self.log)

    @staticmethod
    def without_stage(lines):
        return [line for line in lines if not line.startswith("q4-stage")]

    def log(self, count):
        self.events.append(count)
        return self.start + (self.warm if count else []) + (self.measured if count == 2 else [])

    @contextmanager
    def transport(self, port, credential, payload, verify, dispatched):
        self.assertEqual((port, credential), (1234, "synthetic"))
        verify()
        self.sent.append(payload)
        self.events.append("POST")
        dispatched()
        n = payload["max_tokens"]
        body = dict(choices=[dict(index=0, delta=dict(content=str(n)), finish_reason="length")],
                    timings=dict(cache_n=0, prompt_n=56, predicted_n=n, predicted_ms=self.decode[len(self.sent)-1]))
        yield [b"data: "+json.dumps(body).encode(), b"data: [DONE]"]

    def run_arm(self):
        # Synthetic SSE content stands in for the archived text only.
        with patch("time.monotonic", side_effect=self.ticks), patch("time.time", side_effect=[100, 102]), patch(
                "cold_screen.digest", side_effect=lambda text: {"16": WARM, "384": EXPECTED[0]}[text]):
            return collect(**self.opts)

    def test_both_modes(self):
        for mode in ("OFF", "ON"):
            self.setup_arm(mode)
            result = self.run_arm()
            self.assertEqual([r["ttft_ms"] for r in result["rows"]], [250, 500])
            self.assertEqual(self.events, [0, "POST", 1, 1, "POST", 2])
            self.assertEqual([r["max_tokens"] for r in self.sent], [16, 384])
            for r in self.sent:
                self.assertEqual(r["messages"], [dict(role="user", content=PROMPTS[0])])
                self.assertIs(r["cache_prompt"], False)
            self.assertEqual(result["measured"]["excluded_decode_rows"], 383)
            self.assertEqual("stage_calls" in result["warmup"], mode == "ON")
            self.assertNotIn("synthetic", json.dumps(result))

    def test_reject_before_post(self):
        for change in (dict(mode="off"), dict(mode="OFF"), dict(credential=""),
                       dict(preflight=dict(PRE, memory_some_us=50000)),
                       dict(expected=Identity("pid-start", "a"*64, "ON", None, "1"))):
            self.setup_arm()
            self.opts.update(change)
            with self.assertRaises(ValueError):
                self.run_arm()
            self.assertFalse(self.sent)

    def test_bad_listener(self):
        self.setup_arm()
        self.start[-1] = START[-1]
        with self.assertRaisesRegex(ValueError, "listener"):
            self.run_arm()
        self.assertFalse(self.sent)

    def test_stop_at_warmup(self):
        for mode, fault in (("ON", "missing"), ("OFF", "extra"), ("ON", "release"),
                            ("OFF", "release"), ("OFF", "pressure"), ("ON", "drift"),
                            ("ON", "restart"), ("ON", "changed log")):
            self.setup_arm(mode)
            if fault == "missing":
                self.warm = self.without_stage(self.warm)
            elif fault == "extra":
                self.warm = request(True, 16)
            elif fault == "release":
                self.warm.pop()
            elif fault == "pressure":
                self.opts["pressure"] = Mock(side_effect=[ZERO, dict(ZERO, memory_some_us=1000000)])
            elif fault in ("drift", "restart"):
                new = replace(self.identity, profile_sha256="b"*64) if fault == "drift" else replace(
                    self.identity, process="new-start")
                self.opts["observe"] = Mock(side_effect=[self.identity, self.identity, new])
            else:
                first = self.log(1)
                self.opts["log"] = Mock(side_effect=[self.start, first, first[:-1]])
            with self.subTest(mode=mode, fault=fault), self.assertRaises(ValueError):
                self.run_arm()
            self.assertEqual(len(self.sent), 1)

    def test_wrong_answer(self):
        self.setup_arm()
        with patch("time.monotonic", side_effect=self.ticks), patch("time.time", return_value=100), patch(
                "cold_screen.digest", return_value="wrong"), self.assertRaisesRegex(ValueError, "fixture"):
            collect(**self.opts)
        self.assertEqual(len(self.sent), 1)

    def test_second_request_still_checked(self):
        self.setup_arm()
        self.measured = self.without_stage(self.measured)
        with self.assertRaises(ValueError):
            self.run_arm()
        self.assertEqual(len(self.sent), 2)

    def test_authenticated_transport_without_socket(self):
        from nap_transport import request
        self.setup_arm()
        with patch("nap_transport.http.client.HTTPConnection") as factory:
            conn = factory.return_value
            reply = conn.getresponse.return_value.__enter__.return_value
            reply.status = 200
            reply.headers.get_content_type.return_value = "text/event-stream"
            with request(1234, "synthetic", {}, Mock(), Mock()):
                pass
            self.assertEqual(conn.request.call_args.args[3]["Authorization"], "Bearer synthetic")
            conn.request.reset_mock()
            with self.assertRaises(ValueError):
                with request(1234, "synthetic", {}, Mock(side_effect=ValueError), Mock()):
                    self.fail()
            conn.request.assert_not_called()

    def test_impossible_intervals(self):
        for mode in ("OFF", "ON"):
            for index in (0, 1):
                for fault in ("short", "early", "late", "decode"):
                    self.setup_arm(mode)
                    start = self.ticks[index*3]
                    if fault == "short":
                        self.ticks[index*3+1:index*3+3] = [start+0.00004, start+0.000086]
                    elif fault == "early":
                        self.ticks[index*3+1] = start
                    elif fault == "late":
                        self.ticks[index*3+1] = self.ticks[index*3+2]+0.01
                    else:
                        self.decode[index] = (index+1)*1000 + 0.002
                    with self.subTest(mode=mode, index=index, fault=fault):
                        with self.assertRaisesRegex(ValueError, "invalid timing"):
                            self.run_arm()
                        self.assertEqual(len(self.sent), index+1)

    def test_timing_boundaries(self):
        self.setup_arm()
        self.ticks = [10, 11, 11, 12, 14, 14]
        self.decode = [1000.001, 2000.001]
        self.assertEqual(len(self.run_arm()["rows"]), 2)
