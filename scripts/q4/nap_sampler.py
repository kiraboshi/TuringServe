"""Offline telemetry prototype. An external supervisor still owns process termination.

Inject read(phase, timeout_s) returning the named fields, deliver(row, timeout_s)
and abort(event). Delivery must return the boolean True only after acceptance
of this row. Any other return or transport exception permanently stops polling.
No hardware access, launch command or automatic retry.
"""
from concurrent.futures import Future
from copy import copy, deepcopy
from threading import Thread
import time

from nap_collect import Monitor
from rotated_project import number, require

FIELDS = {"host": ("ac", "cpu", "throttle"), "gpu": ("gpu", "free_mb", "slow"),
          "compute": ("other",)}


def bounded(call, timeout):
    # Observe a stuck reader independently of its own timeout handling.
    result = Future()

    def worker():
        try:
            result.set_result(call())
        except BaseException as exc:
            result.set_exception(exc)

    Thread(target=worker, daemon=True).start()
    return result.result(timeout=timeout)


class Sampler:
    def __init__(self, read, deliver, abort, deadline, *, clock=time.monotonic,
                 sleep=time.sleep, run=bounded):
        require(number(deadline), "invalid deadline")
        self.read, self.deliver, self.abort = read, deliver, abort
        self.clock, self.sleep, self.run = clock, sleep, run
        self.deadline = deadline
        self.origin = self.last = clock()
        require(number(self.last) and self.last < deadline, "expired sampler")
        self.events = []
        self.failure = None
        self.monitor = Monitor(self.sample, abort, deadline, clock=self.now)

    def now(self):
        value = self.clock()
        require(number(value) and value >= self.last, "invalid monotonic clock")
        self.last = value
        return value

    def phase(self, name, action, cap=None):
        self.active = name
        self.limit = self.cutoff
        start = self.now()
        if cap is not None:
            self.limit = min(self.limit, start + cap)
        self.events.append(dict(phase=name, event="start", at=start, deadline=self.limit))
        require(start < self.limit, "no time remaining")
        limit = self.limit

        def invoke():
            remaining = limit - self.clock()
            require(0 < remaining <= limit-start, "worker missed deadline")
            return action(remaining)

        remaining = limit - self.now()
        require(remaining > 0, "phase deadline")
        result = self.run(invoke, remaining)
        end = self.now()
        require(end < limit, "late phase")
        self.events.append(dict(phase=name, event="end", at=end))
        return start, result

    def sample(self):
        stamps, row = {}, {}
        for name, fields in FIELDS.items():
            start, values = self.phase(name, lambda budget, key=name: self.read(key, budget),
                                       None if name == "host" else 0.350)
            require(set(values) == set(fields), "missing or unexpected sensor")
            stamps.update(dict.fromkeys(fields, start))
            row.update(values)
        self.active = "validation"
        self.limit = self.cutoff
        require(type(row["free_mb"]) is int and row["free_mb"] >= 0
                and all(number(row[k]) for k in ("cpu", "gpu")), "invalid sensor value")
        return dict(row, sampled_s=stamps)

    def poll(self):
        require(self.failure is None, "sampler stopped")
        self.cutoff = self.limit = min(self.deadline, self.origin + 1.0)
        self.active = "schedule"
        try:
            now = self.now()
            require(now < self.cutoff, "expired coverage")
            if self.monitor.last is not None:
                delay = max(0, self.origin + 0.4 - now)
                require(now + delay < self.cutoff, "deadline before next sample")
                if delay:
                    self.sleep(delay)
                    require(self.now() < self.cutoff, "late wake")
            # Monitor.poll updates its stamps before the delivery is acknowledged.
            # Keep the accepted monitor untouched until the complete poll succeeds.
            candidate = copy(self.monitor)
            row = candidate.poll()
            oldest = min(candidate.stamps.values())

            def deliver_checked(budget):
                ack = self.deliver(deepcopy(row), budget)
                require(ack is True, "delivery not acknowledged")

            self.phase("delivery", deliver_checked)
            self.monitor = candidate
            self.origin = oldest
            return deepcopy(row)
        except Exception as exc:
            try:
                detected = self.now()
            except Exception:
                detected = None
            self.failure = dict(phase=self.active, event="abort", at=detected,
                                deadline=self.limit, error=type(exc).__name__)
            self.events.append(self.failure)
            self.abort(self.failure)
            raise
