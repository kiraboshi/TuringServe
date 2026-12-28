"""CPU-only supervisor rehearsal. No model, device, or live adapter."""
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time
import unittest

from test_nap_ack import encode

now = time.monotonic


def workload(control):
    control.send("ready")
    while True:
        control.send(("control", control.recv()))


def writer(channel, path, gate):
    channel.send("ready")
    with path.open("xb") as journal:
        while True:
            packet = channel.recv()
            if packet is None:
                return
            digest = hashlib.sha256(encode(packet)).hexdigest()
            journal.write(encode(packet)+b"\n")
            journal.flush()
            if packet["sequence"] == 2:
                channel.send(("blocked", digest))
                if not gate.wait(5):
                    return
            os.fsync(journal.fileno())
            channel.send(("synced", digest, now()))


def replay(path, events, initial):
    """Recover only explicitly renewed rows. A synced write alone grants nothing."""
    packets = [json.loads(line) for line in path.read_bytes().splitlines()]
    origin, accepted, durable = initial, [], []
    aborted = False
    for kind, digest, at in events:
        if kind == "abort":
            aborted = True
        elif kind == "synced":
            if len(durable) >= len(packets) or hashlib.sha256(encode(packets[len(durable)])).hexdigest() != digest:
                raise ValueError("wrong receipt")
            durable.append((digest, at))
        elif kind == "renew":
            i = len(accepted)
            if aborted or i >= len(durable) or durable[i][0] != digest:
                raise ValueError("unconfirmed renewal")
            packet = packets[i]
            stamp = packet["oldest"]
            if not (packet["session"] == "fixture" and packet["sequence"] == i+1
                    and origin < stamp <= durable[i][1] <= at < origin+1):
                raise ValueError("stale renewal")
            accepted.append(digest)
            origin = stamp
        else:
            raise ValueError("unexpected event")
    return origin, len(accepted), len(durable)


class Persistence(unittest.TestCase):
    def test_independent_cutoff_and_replay(self):
        ctx = mp.get_context("spawn")
        control, peer = ctx.Pipe()
        telemetry, sink = ctx.Pipe()
        gate = ctx.Event()
        events = []
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"rows"
            job = ctx.Process(target=workload, args=(peer,))
            store = ctx.Process(target=writer, args=(sink, path, gate))
            job.start()
            store.start()
            peer.close()
            sink.close()
            try:
                for channel in (control, telemetry):
                    self.assertTrue(channel.poll(5))
                    self.assertEqual(channel.recv(), "ready")
                initial = origin = now()
                for seq in (1, 2):
                    packet = dict(session="fixture", sequence=seq, oldest=now(), cpu=51)
                    digest = hashlib.sha256(encode(packet)).hexdigest()
                    deadline = origin+1
                    telemetry.send(packet)
                    control.send(seq)
                    self.assertTrue(control.poll(deadline-now()))
                    self.assertEqual(control.recv(), ("control", seq))
                    self.assertTrue(telemetry.poll(deadline-now()))
                    reply = telemetry.recv()
                    if seq == 1:
                        self.assertEqual(reply[:2], ("synced", digest))
                        events.append(reply)
                        accepted_at = now()
                        self.assertLess(accepted_at, deadline)
                        events.append(("renew", digest, accepted_at))
                        origin = packet["oldest"]
                        continue

                    self.assertEqual(reply, ("blocked", digest))
                    # The parent owns the workload and never waits on disk IO.
                    self.assertTrue(job.is_alive() and store.is_alive())
                    while now() < deadline:
                        self.assertFalse(telemetry.poll(max(0, deadline-now())))
                    job.kill()
                    events.append(("abort", digest, now()))
                    job.join(timeout=1)
                    self.assertIsNotNone(job.exitcode)
                    self.assertTrue(store.is_alive())
                    self.assertFalse(gate.is_set())
                    # Force a late durable receipt after the workload is gone.
                    gate.set()
                    self.assertTrue(telemetry.poll(3))
                    late = telemetry.recv()
                    self.assertEqual(late[:2], ("synced", digest))
                    self.assertGreater(late[2], events[-1][2])
                    events.append(late)
                telemetry.send(None)
                store.join(timeout=2)
                self.assertEqual(store.exitcode, 0)
                log = Path(tmp)/"events"
                log.write_bytes(encode(events))
                events = json.loads(log.read_bytes())
                self.assertEqual(replay(path, events, initial), (origin, 1, 2))
                with self.assertRaisesRegex(ValueError, "unconfirmed"):
                    replay(path, events+[("renew", digest, now())], initial)
                with self.assertRaisesRegex(ValueError, "stale"):
                    replay(path, events[:2]+[late, ("renew", digest, now())], initial)
                with self.assertRaisesRegex(ValueError, "wrong receipt"):
                    replay(path, [late], initial)
            finally:
                gate.set()
                for process in (job, store):
                    if process.is_alive():
                        process.kill()
                    process.join(timeout=2)
                    self.assertIsNotNone(process.exitcode)
                    process.close()
                control.close()
                telemetry.close()
