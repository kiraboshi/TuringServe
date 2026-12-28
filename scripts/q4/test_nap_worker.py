"""Disposable CPU-only sampler worker. No hardware queries or model processes."""
import multiprocessing as mp
from threading import current_thread
import time
import unittest

from nap_sampler import Sampler


def fixture(pipe, fault):
    values = dict(host=dict(ac=True, cpu=60., throttle=0),
                  gpu=dict(gpu=50., free_mb=7700, slow=False),
                  compute=dict(other=False), delivery=True)
    cycle = 0
    pipe.send("ready")
    while True:
        phase = pipe.recv()
        if phase == "host":
            cycle += 1
        if cycle == 2 and phase == "delivery":
            if fault == "disconnect":
                pipe.close()
                return
            if fault == "reject":
                pipe.send(False)
                continue
        if cycle == 2 and phase == fault:
            pipe.send("blocked")
            if phase == "delivery":
                time.sleep(5)
            else:
                pipe.recv()  # No further command will arrive.
        pipe.send(values[phase])


class WorkerTest(unittest.TestCase):
    def exercise(self, fault):
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe()
        worker = ctx.Process(target=fixture, args=(child, fault))
        worker.start()
        child.close()
        events = []
        blocked = []

        def stop():
            if worker.is_alive():
                worker.kill()
            worker.join(timeout=1)
            self.assertIsNotNone(worker.exitcode, "worker release unconfirmed")
            self.assertFalse(worker.is_alive())
            events.append("reaped")

        def abort(event):
            # A live supervisor would signal its workload here, before any join.
            events.append(("abort", event["phase"]))
            stop()

        def exchange(phase, budget):
            parent.send(phase)
            result = parent.recv()
            if result == "blocked":
                blocked.append(current_thread())
                events.append(("blocked", phase))
                return parent.recv()
            return result

        def deliver(row, budget):
            return exchange("delivery", budget)

        try:
            self.assertTrue(parent.poll(5))
            self.assertEqual(parent.recv(), "ready")
            sampler = Sampler(exchange, deliver, abort, time.monotonic()+10)
            sampler.poll()
            accepted = sampler.monitor
            stamps = accepted.stamps.copy()
            origin = sampler.origin
            error = {"disconnect": EOFError, "reject": ValueError}.get(fault, TimeoutError)
            phase = fault if error is TimeoutError else "delivery"
            with self.assertRaises(error):
                sampler.poll()
            expected = [("abort", phase), "reaped"]
            if error is TimeoutError:
                expected.insert(0, ("blocked", phase))
                reader, = blocked
                reader.join(timeout=1)
                self.assertFalse(reader.is_alive(), "reader remained blocked after worker exit")
            self.assertEqual(events, expected)
            self.assertIs(sampler.monitor, accepted)
            self.assertEqual(sampler.monitor.stamps, stamps)
            self.assertEqual(sampler.origin, origin)
            self.assertEqual(sampler.events[-1]["event"], "abort")
            self.assertEqual(sampler.failure["phase"], phase)
            self.assertNotIn(worker, mp.active_children())
            with self.assertRaisesRegex(ValueError, "stopped"):
                sampler.poll()
            self.assertEqual(sampler.origin, origin)
        finally:
            if worker.exitcode is None:
                stop()
            parent.close()
            worker.close()

    def test_blocked_read(self):
        self.exercise("gpu")

    def test_delayed_delivery(self):
        self.exercise("delivery")

    def test_negative_reply(self):
        self.exercise("reject")

    def test_disconnect_before_reply(self):
        self.exercise("disconnect")
