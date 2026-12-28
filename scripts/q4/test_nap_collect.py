import copy
import json
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

from nap_collect import Monitor, collect, cpu


class Collector(unittest.TestCase):
    def setUp(self):
        self.now = 100
        self.sent = 0
        self.delay = 0
        self.deadline = Mock()
        self.frozen = False
        self.guard = Mock()
        stock = Path(__file__).resolve().parents[2]/"docs/evaluation/q4-hybrid/stock3.json"
        self.rows = json.loads(stock.read_text())["stream"][:4]
        self.alloc = (10920, 12656)
        self.psi = dict(memory_some_us=0, io_some_us=0)

    def clock(self):
        self.now += 0.0001
        return self.now

    def request(self, payload, before_send):
        self.now += self.delay
        before_send()
        self.deadline.assert_called_once()
        self.sent += 1
        self.assertEqual(payload["max_tokens"], 16 if self.sent == 1 else 384)
        return nullcontext(self.sent-1)

    def parse(self, i, start, limit):
        self.now += 11
        row = copy.deepcopy(self.rows[i])
        row["timings"]["predicted_ms"] = 8000
        return row

    def run_arm(self):
        def stat(pid, ticks, origin, clock):
            return dict(begin_s=clock()-origin, end_s=clock()-origin, pid=pid,
                        start_ticks=ticks, utime=0 if self.frozen else self.sent, stime=0)

        with patch("nap_collect.os.sysconf", return_value=100), patch("nap_collect.cpu", stat), \
                patch("nap_collect.parse_stream", self.parse):
            return collect(42, 99, self.guard, self.request, lambda: self.alloc, Mock(),
                           arm_deadline=self.deadline, clock=self.clock, wall=lambda: self.now+900, read=self.psi.copy,
                           sleep=lambda s: setattr(self, "now", self.now+s))

    def test_endpoints(self):
        arm = self.run_arm()
        self.assertEqual((arm["before"]["utime"], arm["after"]["utime"]), (1, 4))
        self.assertEqual(len(arm["rows"]), 4)

    def test_empty_cpu(self):
        self.frozen = True
        with self.assertRaisesRegex(ValueError, "empty measured CPU"):
            self.run_arm()

    def test_delayed_verification(self):
        self.delay = 0.101
        with self.assertRaisesRegex(ValueError, "dispatch deadline"):
            self.run_arm()
        self.assertEqual(self.sent, 0)

    def test_warmup_stop(self):
        self.rows[0]["text_sha256"] = "bad"
        with self.assertRaises(ValueError):
            self.run_arm()
        self.assertEqual(self.sent, 1)

    def test_allocation_stop(self):
        self.alloc = (8730, 12656)
        with self.assertRaises(ValueError):
            self.run_arm()
        self.assertEqual(self.sent, 1)

    def test_monitor_stop(self):
        self.guard.check.side_effect = [None, None, None, ValueError("stale")]
        with self.assertRaises(ValueError):
            self.run_arm()
        self.assertEqual(self.sent, 1)

    def test_stat(self):
        raw = b"42 (x ) y) S 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 99"
        with patch("nap_collect.Path.read_bytes", return_value=raw):
            row = cpu(42, 99, 0, self.clock)
            self.assertEqual((row["utime"], row["stime"]), (11, 12))
            with self.assertRaises(ValueError):
                cpu(42, 98, 0, self.clock)

    def test_monitor_limits(self):
        base = dict(cpu=70, gpu=60, throttle=1, slow=False, other=False, ac=True, free_mb=7100)
        def sample(row):
            return dict(row, sampled_s={k: self.clock() for k in row})

        m = Monitor(lambda: dict(sample(base), sampled_s=dict(sample(base)["sampled_s"], gpu=0)),
                    Mock(), 200, self.clock)
        with self.assertRaisesRegex(ValueError, "stale sensor"):
            m.poll()
        for key, value in dict(cpu=94, gpu=83, throttle=2, slow=True, other=True, ac=False).items():
            rows = iter([base, dict(base, **{key: value})])
            m = Monitor(lambda: sample(next(rows)), Mock(), 200, self.clock)
            m.poll()
            with self.subTest(key=key), self.assertRaises(ValueError):
                m.poll()
        m = Monitor(lambda: sample(base), Mock(), 200, self.clock)
        m.poll()
        self.now += 1.01
        with self.assertRaises(ValueError):
            m.poll()
