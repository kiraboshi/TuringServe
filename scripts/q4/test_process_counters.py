import select
import time
import copy
import subprocess
import sys
import unittest

from process_counters import capture, collect, difference, parse_io, parse_stat, phase_difference, sampler


def stat(minor=3, major=1, start=99):
    return (f"42 (tricky ) name\n) S 1 2 3 4 5 6 {minor} 987 {major} 654 7 8 9 10 11 12 13 14 {start} 0").encode()


def sample(t, minor, major, reads):
    data = iter([stat(minor, major), f"read_bytes: {reads}\n".encode(), stat(minor+1, major)])
    return capture(42, lambda _: next(data), iter(range(t, t+6)).__next__)


class Counters(unittest.TestCase):
    def test_offsets_and_bounds(self):
        a, b = sample(10, 3, 1, 20), sample(20, 6, 2, 30)
        self.assertEqual(a["stat_before"]["starttime"], 99)
        self.assertEqual(a["io"]["begin_ns"], 12)
        self.assertEqual(difference(a, b), dict(read_bytes=10, minflt=dict(lower=2, upper=4),
                                                 majflt=dict(lower=1, upper=1)))

    def test_bad_proc(self):
        for raw in (b"", b"rchar: 7", b"read_bytes: -1", b"read_bytes: 1\nread_bytes: 2"):
            with self.assertRaises(ValueError):
                parse_io(raw)
        for raw in (stat()[:24], stat(-1), stat().replace(b") S ", b") Z "), stat()[1:]):
            with self.assertRaises(ValueError):
                parse_stat(raw, 42)

    def test_identity(self):
        with self.assertRaises(ValueError):
            difference(
                sample(1, 1, 1, 1), dict(sample(10, 3, 2, 2), pid=43))
        data = iter([stat(), b"read_bytes: 1", stat(start=100)])
        with self.assertRaises(ValueError):
            capture(42, lambda _: next(data), iter(range(6)).__next__)
        b = sample(10, 3, 2, 2)
        for key in ("stat_before", "stat_after"):
            b[key]["starttime"] += 1
        with self.assertRaises(ValueError):
            difference(sample(1, 1, 1, 1), b)

    def test_regressions_and_overlap(self):
        a, b = sample(10, 3, 1, 20), sample(20, 6, 2, 30)
        for part, key, value in (("io", "read_bytes", 19), ("stat_after", "minflt", 5),
                                 ("stat_before", "majflt", 0), ("stat_before", "minflt", 3),
                                 ("io", "begin_ns", 21), ("stat_after", "end_ns", 24),
                                 ("stat_before", "begin_ns", 15)):
            bad = copy.deepcopy(b)
            bad[part][key] = value
            with self.assertRaises(ValueError):
                difference(a, bad)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux procfs")
    def test_local_child(self):
        with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"]) as child:
            try:
                result = collect(child.pid, 0.03)
                self.assertEqual(result["before"]["pid"], child.pid)
                self.assertGreaterEqual(result["delta"]["read_bytes"], 0)
            finally:
                child.terminate()

    def test_missing_fields(self):
        for part, field in (("io", "read_bytes"), ("stat_after", "starttime"),
                            ("stat_before", "minflt"), ("stat_after", "majflt"),
                            ("io", "end_ns")):
            b = sample(20, 6, 2, 30)
            del b[part][field]
            with self.assertRaises(ValueError):
                difference(sample(10, 3, 1, 20), b)

    def test_phase_boundaries(self):
        a, b = sample(10, 3, 1, 20), sample(30, 6, 2, 30)
        target = ("touch", 17, 25)
        events = [("setup", 1, 9), target, ("cleanup", 36, 40)]
        self.assertEqual(phase_difference(a, b, "touch", events), difference(a, b))
        for bad in ([], [target, target], [("touch", 15, 25)], [("touch", 17, 30)],
                    [("touch", 25, 17)], [target, ("other", 20, 22)],
                    [target, ("other", 11, 13)], [target, ("other", 26, 28)],
                    [target, ("other", 35, 40)]):
            with self.subTest(events=bad), self.assertRaises(ValueError):
                phase_difference(a, b, "touch", bad)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux procfs")
    def test_synchronized_minor_faults(self):
        program = """
import mmap, os
size = 8 * 1024 * 1024
pages = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
os.write(1, b'R')
if os.read(0, 1) == b'G':
    for offset in range(0, size, mmap.PAGESIZE):
        pages[offset] = 1
    os.write(1, b'D')
    os.read(0, 1)
"""
        with subprocess.Popen([sys.executable, "-I", "-c", program], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, bufsize=0) as child:
            def expect(marker):
                self.assertTrue(select.select([child.stdout], [], [], 5)[0])
                self.assertEqual(child.stdout.read(1), marker)

            try:
                expect(b"R")
                with sampler(child.pid) as snapshot:
                    a = snapshot()
                    begin = time.monotonic_ns()
                    child.stdin.write(b"G")
                    expect(b"D")
                    end = time.monotonic_ns()
                    b = snapshot()
                delta = phase_difference(a, b, "touch", [("touch", begin, end)])
                self.assertGreater(delta["minflt"]["lower"], 0)
                child.stdin.write(b"X")
                self.assertEqual(child.wait(timeout=5), 0)
            finally:
                if child.poll() is None:
                    child.terminate()
