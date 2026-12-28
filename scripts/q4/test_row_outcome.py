"""Exercise the actual private wrapper against a synthetic host decoder."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from read_row_trace import parse

ROOT = Path(__file__).resolve().parents[2]
HEADER = r"""
#include "q4-provenance.h"
#include <cassert>
#define LLAMA_LOG_ERROR(...) ((void)0)
struct llama_context {
    int result;
    unsigned rows;
    int decode(llama_batch, q4_provenance::attempt * trace) {
        for (unsigned i = 0; i < rows; ++i) {
            auto origin = trace->record({17, q4_provenance::phase::prefill});
            assert(origin.submission == trace->id && origin.ubatch == i);
        }
        if (result == 99) throw 99;
        return result;
    }
};
"""
DRIVER = r"""
int main() {
    llama_context ctx{};
    auto run = [&](int ret, unsigned rows) {
        ctx = {ret, rows};
        int actual = q4_provenance::decode(&ctx, {}, {});
        assert(actual == ret);
    };
    run(1, 0);
    run(0, 2);
    run(-3, 1);
    run(-1, 0);
    run(0, 0);
    try { run(99, 1); } catch (int) {}
}
"""


class HostOutcome(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = (ROOT/"src/llama-context.cpp").read_text()
        wrapper = src[src.index("int32_t q4_provenance::decode("):src.index("int32_t llama_decode(")]
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/"test"
            subprocess.run(["c++", "-std=c++17", "-I", ROOT/"src", "-I", ROOT/"include",
                            "-I", ROOT/"ggml/include", "-x", "c++", "-", "-o", exe],
                           input=HEADER + wrapper + DRIVER, text=True, check=True, timeout=30)
            cls.lines = subprocess.run([exe], text=True, capture_output=True, check=True,
                                       timeout=5).stderr.splitlines(keepends=True)

    def test_retry_and_early_returns(self):
        entries = parse(self.lines)
        self.assertEqual([e["submission"] for e in entries], [1, 2, 3, 4, 5, 6])
        self.assertEqual([e["host_return"] for e in entries], [1, 0, -3, -1, 0, None])
        self.assertEqual([e["ubatches"] for e in entries], [0, 2, 1, 0, 0, None])
        self.assertEqual([e["outcome"] for e in entries], [
            "host_nonzero", "host_ok", "host_nonzero", "host_nonzero", "host_ok", "unresolved"])

    def test_missing_evidence(self):
        begin, a, b, end = self.lines[2:6]
        for lines in ([begin], [a, b, end], [begin, b, end], [begin, a, end],
                      [begin, a, b, end[:-1]], [begin, a, b], [a, b]):
            self.assertEqual(parse(lines)[0]["outcome"], "unresolved")

    def test_interleaved(self):
        first, end, begin, a, b, last = self.lines[:6]
        result = parse([first, begin, a, end, b, last])
        self.assertEqual([e["outcome"] for e in result], ["host_nonzero", "host_ok"])
        for lines in ([first, first], [first, end, end], [begin, a, a, last]):
            with self.assertRaises(ValueError):
                parse(lines)
