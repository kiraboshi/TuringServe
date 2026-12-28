"""Compile the actual startup emitter and opt-in check with a synthetic CPU clock."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from startup_trace import parse

SOURCE = Path(__file__).resolve().parents[2] / "src/llama-model.cpp"
FLAG = "TURINGSERVE_Q4_STARTUP_TRACE"

HEADER = """
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
static int ticks = 0;
static int64_t ggml_time_us() { return ++ticks * 17; }

static void exercise(const std::string & mode) {
"""
DRIVER = """
    trace.finish();
    trace.begin("init_mappings");
    if (mode == "unwind") { throw 1; }
    trace.finish();
    trace.begin("buffer_setup");
    trace.finish();
    if (mode == "skip") {
        trace.skip("load_all_data");
        trace.skip("pin");
        return;
    }
    trace.begin("load_all_data");
    if (mode == "fail") {
        trace.finish("failed");
        return;
    }
    trace.finish();
    trace.begin("pin");
    trace.finish(mode == "partial" ? "partial" : "ok", 2, 8192);
}

int main(int argc, char ** argv) {
    if (argc != 2) { return 1; }
    try { exercise(argv[1]); } catch (int) {}
    std::printf("%d", ticks);
}
"""


class StartupEmitter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.exe = Path(tmp.name) / "emitter"
        source = SOURCE.read_text()
        begin = source.index("    struct startup_trace {")
        end = source.index('trace.begin("index");', begin) + len('trace.begin("index");')
        subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        "-x", "c++", "-", "-o", cls.exe],
                       input=HEADER + source[begin:end] + DRIVER, text=True,
                       check=True, timeout=30)

    def emit(self, mode, flag="1"):
        env = os.environ.copy()
        env.pop(FLAG, None)
        if flag is not None:
            env[FLAG] = flag
        return subprocess.run([self.exe, mode], text=True, capture_output=True,
                              env=env, check=True, timeout=5)

    def test_opt_in_only(self):
        for flag in (None, "", "0", "true", "10"):
            for mode in ("ok", "skip", "unwind"):
                with self.subTest(flag=flag, mode=mode):
                    proc = self.emit(mode, flag)
                    self.assertEqual((proc.stderr, proc.stdout), ("", "0"))

    def test_complete(self):
        proc = self.emit("ok")
        result = parse(proc.stderr.splitlines())
        self.assertEqual(proc.stdout, "10")
        self.assertTrue(result["complete"])
        self.assertEqual(list(result["measured_host_us"].values()), [17]*5)
        self.assertEqual(result["phases"]["pin"]["pinned_bytes"], 8192)

    def test_incomplete(self):
        for mode, phase, status in [
                ("skip", "load_all_data", "skipped"), ("skip", "pin", "skipped"),
                ("fail", "load_all_data", "failed"), ("unwind", "init_mappings", "failed"),
                ("partial", "pin", "partial")]:
            with self.subTest(mode=mode, phase=phase):
                result = parse(self.emit(mode).stderr.splitlines())
                self.assertFalse(result["complete"])
                self.assertNotIn(phase, result["measured_host_us"])
                self.assertEqual(result["phases"][phase]["status"], status)


if __name__ == "__main__":
    unittest.main()
