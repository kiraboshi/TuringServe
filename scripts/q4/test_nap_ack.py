"""Offline protocol example only. No live supervisor or telemetry."""
import hashlib
import json
import os
import tempfile
import unittest
from unittest.mock import Mock

from nap_sampler import Sampler


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class AckTest(unittest.TestCase):
    def exercise(self, fault):
        self.now = 10.
        receipts = []
        events = []
        abort = Mock()

        def read(phase, budget):
            return dict(host=dict(ac=True, cpu=52., throttle=0),
                        gpu=dict(gpu=48., free_mb=7700, slow=False),
                        compute=dict(other=False))[phase]

        def sleep(delay):
            self.now += delay

        with tempfile.TemporaryFile() as journal:
            def deliver(row, budget):
                seq = len(receipts)+1
                packet = encode(dict(session="fixture", sequence=seq, sample=row))
                expected = dict(session="fixture", sequence=seq,
                                digest=hashlib.sha256(packet).hexdigest(), accepted=True)
                # Simulate a separate receiver deriving the binding from received bytes.
                incoming = json.loads(packet)
                reply = dict(session=incoming["session"], sequence=incoming["sequence"],
                             digest=hashlib.sha256(packet).hexdigest(), accepted=True)
                if seq == 2:
                    if fault == "stale":
                        reply = receipts[0]
                    elif fault == "session":
                        reply["session"] = "previous"
                    elif fault == "digest":
                        reply["digest"] = "0"*64
                    elif fault == "negative":
                        reply["accepted"] = False
                if encode(reply) != encode(expected):
                    return False
                journal.write(encode(dict(packet=incoming, receipt=reply))+b"\n")
                journal.flush()
                if seq == 2 and fault == "sync":
                    raise OSError("simulated sync failure")
                os.fsync(journal.fileno())
                events.append(("sync", seq, sampler.origin))
                receipts.append(reply)
                if seq == 2 and fault == "late":
                    sleep(budget + .01)
                return True

            sampler = Sampler(read, deliver, abort, 20, clock=lambda: self.now,
                              sleep=sleep, run=lambda invoke, timeout: invoke())
            sampler.poll()
            origin = sampler.origin
            accepted = sampler.monitor
            if fault:
                with self.assertRaises(OSError if fault == "sync" else ValueError):
                    sampler.poll()
                self.assertEqual(sampler.failure["phase"], "delivery")
                self.assertEqual(sampler.origin, origin)
                self.assertIs(sampler.monitor, accepted)
                abort.assert_called_once()
                with self.assertRaisesRegex(ValueError, "stopped"):
                    sampler.poll()
                self.assertEqual(len(events), 2 if fault == "late" else 1)
            else:
                sampler.poll()
                self.assertEqual(events[-1], ("sync", 2, origin))
                self.assertGreater(sampler.origin, origin)
                abort.assert_not_called()
                journal.seek(0)
                records = [json.loads(line) for line in journal]
                self.assertEqual([r["receipt"] for r in records], receipts)
                for r in records:
                    self.assertEqual(hashlib.sha256(encode(r["packet"])).hexdigest(), r["receipt"]["digest"])

    def test_persist_before_renewal(self):
        self.exercise(None)

    def test_reject_before_renewal(self):
        for fault in ("stale", "session", "digest", "negative", "sync", "late"):
            with self.subTest(fault=fault):
                self.exercise(fault)
