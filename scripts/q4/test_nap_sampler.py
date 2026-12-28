import unittest
from threading import Event
from unittest.mock import Mock

from nap_sampler import Sampler


class Sampling(unittest.TestCase):
    def setUp(self):
        self.t = 0.
        self.delays = dict(host=.0019717, gpu=.2248835, compute=.0228611, delivery=.0002164)
        self.values = dict(delivery=True, host=dict(ac=True, cpu=61., throttle=1),
                           gpu=dict(gpu=54.72, free_mb=7790, slow=False), compute=dict(other=False))
        self.calls = []
        self.abort = Mock()
        self.s = Sampler(self.read, lambda row, budget: self.read("delivery", budget),
                         self.abort, 20, clock=lambda: self.t, sleep=self.advance,
                         run=lambda call, timeout: call())

    def advance(self, delta):
        self.t += delta

    def read(self, phase, budget):
        self.calls.append((phase, self.t, budget))
        self.advance(self.delays[phase])
        return self.values.get(phase)

    def test_last_completed_poll(self):
        self.s.poll()
        self.assertAlmostEqual(self.t, .2499327)
        self.s.poll()
        self.assertAlmostEqual(self.calls[4][1], .400)
        self.assertAlmostEqual(self.calls[4][2], .600)
        self.assertAlmostEqual(self.calls[5][2], .350)
        self.assertEqual(len(self.s.events), 16)
        self.abort.assert_not_called()

    def test_stalled_second_query(self):
        self.s.poll()
        self.delays.update(gpu=.34, compute=.30)
        with self.assertRaisesRegex(ValueError, "late phase"):
            self.s.poll()
        self.assertAlmostEqual(self.calls[-1][2], .2580283)
        self.assertEqual(self.s.failure["phase"], "compute")
        self.assertEqual(self.s.failure["deadline"], 1.)
        self.assertEqual(self.s.origin, 0)
        with self.assertRaisesRegex(ValueError, "stopped"):
            self.s.poll()
        self.abort.assert_called_once()

    def test_expired_and_slow_wake(self):
        self.s.poll()
        self.s.sleep = lambda delay: self.advance(1)
        with self.assertRaises(ValueError):
            self.s.poll()
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(self.s.failure["phase"], "schedule")

    def test_slow_poll_skips_sleep(self):
        self.delays.update(gpu=.23, compute=.21)
        self.s.poll()
        end = self.t
        self.s.poll()
        self.assertEqual(self.calls[4][1], end)

    def test_delivery_cannot_renew_late(self):
        self.s.deadline = .250
        self.delays["delivery"] = .01
        with self.assertRaises(ValueError):
            self.s.poll()
        self.assertEqual(self.s.failure["phase"], "delivery")

    def test_hot_sensor(self):
        self.values["gpu"]["gpu"] = 83
        with self.assertRaisesRegex(ValueError, "temperature"):
            self.s.poll()
        self.assertEqual(self.s.failure["phase"], "validation")
        self.abort.assert_called_once()

    def test_blocked_callback_needs_no_cooperation(self):
        import time
        release = Event()
        def read(phase, budget):
            if phase == "gpu":
                release.wait(3)
            return self.values[phase]
        sampler = Sampler(read, Mock(), self.abort, time.monotonic()+5)
        try:
            with self.assertRaises(TimeoutError):
                sampler.poll()
            self.assertFalse(release.is_set())
            self.assertEqual(sampler.failure["phase"], "gpu")
            self.assertGreaterEqual(sampler.failure["at"], sampler.failure["deadline"])
            self.abort.assert_called_once()
        finally:
            release.set()

    def test_clock_rollback(self):
        self.s.poll()
        self.t = .1
        with self.assertRaisesRegex(ValueError, "invalid monotonic"):
            self.s.poll()
        self.assertIsNone(self.s.failure["at"])
        self.abort.assert_called_once()

    def test_missing_field(self):
        del self.values["compute"]["other"]
        with self.assertRaisesRegex(ValueError, "missing"):
            self.s.poll()
        self.assertEqual(self.s.failure["phase"], "compute")
        self.abort.assert_called_once()

    def test_missing_negative_and_nonboolean_ack(self):
        for value in (False, None, 0, 1, "ok", {"accepted": True}):
            with self.subTest(value=value):
                abort = Mock()
                deliver = Mock(return_value=value)
                sampler = Sampler(self.read, deliver, abort, self.t+5,
                                  clock=lambda: self.t, run=lambda call, timeout: call())
                origin = sampler.origin
                with self.assertRaisesRegex(ValueError, "delivery not acknowledged"):
                    sampler.poll()
                self.assertIsNone(sampler.monitor.last)
                self.assertEqual(sampler.origin, origin)
                self.assertEqual(sampler.failure["phase"], "delivery")
                with self.assertRaisesRegex(ValueError, "stopped"):
                    sampler.poll()
                abort.assert_called_once_with(sampler.failure)
                deliver.assert_called_once()

    def test_failed_delivery_retains_accepted_state(self):
        for failure in (False, BrokenPipeError("write"), EOFError("no reply"), TimeoutError("late")):
            with self.subTest(failure=failure):
                abort = Mock()
                deliver = Mock(side_effect=[True, failure])
                sampler = Sampler(self.read, deliver, abort, self.t+5, clock=lambda: self.t,
                                  sleep=self.advance, run=lambda call, timeout: call())
                sampler.poll()
                accepted = sampler.monitor
                stamps = accepted.stamps.copy()
                origin = sampler.origin
                error = ValueError if failure is False else type(failure)
                with self.assertRaises(error):
                    sampler.poll()
                self.assertIs(sampler.monitor, accepted)
                self.assertEqual(sampler.monitor.stamps, stamps)
                self.assertEqual(sampler.origin, origin)
                self.assertEqual(sampler.failure["error"], error.__name__)
                self.assertEqual(sampler.failure["phase"], "delivery")
                self.assertEqual([e["event"] for e in sampler.events if e["phase"] == "delivery"],
                                 ["start", "end", "start", "abort"])
                with self.assertRaisesRegex(ValueError, "stopped"):
                    sampler.poll()
                abort.assert_called_once_with(sampler.failure)
                self.assertEqual(deliver.call_count, 2)
