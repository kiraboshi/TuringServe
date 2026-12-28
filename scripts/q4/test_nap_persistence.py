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


def stalled_writer(channel, ready, fragment):
    with channel:
        channel.sendall(fragment)
        ready.send(True)
        time.sleep(30)


def receive_receipt(channel, deadline):
    """One length-prefixed frame. Readability can mean just one header byte."""
    import select
    channel.setblocking(False)
    data = bytearray()
    size = 4
    while True:
        remaining = deadline - now()
        if remaining <= 0 or not select.select([channel], [], [], remaining)[0]:
            raise TimeoutError("receipt deadline")
        try:
            chunk = channel.recv(size-len(data))
        except BlockingIOError:
            continue
        if not chunk:
            raise EOFError("incomplete receipt")
        data.extend(chunk)
        if len(data) == size:
            if size == 4:
                length = int.from_bytes(data, "big")
                if not 0 < length <= 4096:
                    raise ValueError("invalid receipt length")
                size += length
            else:
                if now() >= deadline:
                    raise TimeoutError("late receipt")
                return bytes(data[4:])


class PartialIPC(unittest.TestCase):
    def test_stuck_writer(self):
        import socket
        ctx = mp.get_context("spawn")
        for fragment in (b"\x00", (12).to_bytes(4, "big")+b"ab"):
            with self.subTest(fragment=fragment):
                reader, sender = socket.socketpair()
                ready, notify = ctx.Pipe(False)
                control, peer = ctx.Pipe()
                job = ctx.Process(target=workload, args=(peer,))
                store = ctx.Process(target=stalled_writer, args=(sender, notify, fragment))
                job.start()
                store.start()
                sender.close()
                peer.close()
                notify.close()
                try:
                    self.assertTrue(control.poll(5) and control.recv() == "ready")
                    self.assertTrue(ready.poll(5) and ready.recv() is True)
                    origin = now() - .8  # 200 ms left on the original one-second budget.
                    with self.assertRaises(TimeoutError):
                        receive_receipt(reader, origin+1)
                    job.kill()
                    job.join(timeout=1)
                    self.assertIsNotNone(job.exitcode)
                    self.assertTrue(store.is_alive())
                    store.kill()
                    store.join(timeout=1)
                    self.assertIsNotNone(store.exitcode)
                finally:
                    for process in (job, store):
                        if process.is_alive():
                            process.kill()
                        process.join(timeout=2)
                        process.close()
                    for endpoint in (reader, control, ready):
                        endpoint.close()

    def test_frame_contract(self):
        import socket
        for raw, error in ((b"\x00", EOFError), (b"\xff"*4, ValueError),
                           (b"\x00"*4, ValueError), (b"\x00\x00\x00\x02ok", None)):
            a, b = socket.socketpair()
            with a, b:
                b.sendall(raw)
                b.shutdown(socket.SHUT_WR)
                if error:
                    with self.assertRaises(error):
                        receive_receipt(a, now()+1)
                else:
                    self.assertEqual(receive_receipt(a, now()+1), b"ok")


def send_request(channel, frame, deadline):
    import select
    channel.setblocking(False)
    pending = memoryview(frame)
    while pending:
        remaining = deadline - now()
        if remaining <= 0 or not select.select([], [channel], [], remaining)[1]:
            raise TimeoutError("request deadline")
        try:
            sent = channel.send(pending)
        except BlockingIOError:
            continue
        if not sent:
            raise EOFError("request disconnected")
        pending = pending[sent:]
    if now() >= deadline:
        raise TimeoutError("late request")


class Backpressure(unittest.TestCase):
    def test_unread_and_partial_drain(self):
        import socket
        import threading
        payload = bytes(range(256))*4096
        frame = len(payload).to_bytes(4, "big")+payload
        for drain in (False, True):
            with self.subTest(drain=drain):
                a, b = socket.socketpair()
                with a, b:
                    a.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
                    b.settimeout(1)
                    prefix = bytearray()

                    def consume_once():
                        time.sleep(.15)
                        prefix.extend(b.recv(65536))

                    worker = threading.Thread(target=consume_once)
                    start = now()
                    deadline = start+.30
                    if drain:
                        worker.start()
                    try:
                        with self.assertRaisesRegex(TimeoutError, "request deadline"):
                            send_request(a, frame, deadline)
                        end = now()
                    finally:
                        if drain:
                            worker.join(2)
                            self.assertFalse(worker.is_alive())
                            self.assertTrue(prefix)
                    self.assertGreaterEqual(end, deadline)
                    self.assertLess(end, deadline+.10)
                    a.shutdown(socket.SHUT_WR)
                    rest = b.recv(65536)
                    self.assertTrue(rest)
                    self.assertEqual(b.recv(1), b"")
                    received = prefix+rest
                    self.assertLess(len(received), len(frame))
                    self.assertEqual(received, frame[:len(received)])

    def test_shared_round_trip_budget(self):
        import socket
        a, b = socket.socketpair()
        with a, b:
            deadline = now()+.2
            frame = b"\x00\x00\x00\x02ok"
            send_request(a, frame, deadline)
            self.assertEqual(receive_receipt(b, deadline), b"ok")
            with self.assertRaises(TimeoutError):
                receive_receipt(a, deadline)
            with self.assertRaises(TimeoutError):
                send_request(a, frame, deadline)
            b.setblocking(False)
            with self.assertRaises(BlockingIOError):
                b.recv(1)
