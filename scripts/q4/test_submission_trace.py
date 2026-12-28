"""Exercise the production scheduler scope with a CPU stand-in for graph submission."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from read_dense_trace import parse

GGML = Path(__file__).resolve().parents[2] / "ggml/src"
HEADER = r"""
#include "ggml-cuda/dense-trace.hpp"
#include <cassert>
#include <thread>
using ggml_backend_t = void *;
struct ggml_cgraph {};
using ggml_status = int;
namespace q4_submission { record current(ggml_backend_t, const ggml_cgraph *); }
static int ggml_backend_graph_compute_async(void *, ggml_cgraph *);
"""
DRIVER = r"""
using namespace q4_submission;
static q4_dense::trace output[4];
static int ggml_backend_graph_compute_async(void * b, ggml_cgraph * g) {
    const record ctx = current(b, g);
    if (!q4_dense::enabled()) {
        assert(ctx.split == -1 && !ctx.source.submission);
        return 0;
    }
    assert(current(nullptr, g).split == -1 && current(b, nullptr).split == -1);
    std::thread isolated([&] { assert(current(b, g).split == -1); });
    isolated.join();
    if (ctx.source.submission == 99) throw 1;
    if (ctx.part == view::full) {
        try {
            ggml_q4_dispatch(b, g, {99, 0, 44, phase::decode}, 4, view::full, 0, 3);
            assert(false);
        } catch (int) {}
        assert(current(b, g).source.submission == 7);
        assert(ggml_q4_dispatch(b, g, {}, 3, view::callback, 5, 7) == 9);
        assert(current(b, g).part == view::full);
    }
    auto & t = output[ctx.part == view::remainder ? 2 : ctx.split];
    const bool replay = ctx.part == view::remainder;
    t.prepare(0, ctx.end - ctx.begin, replay || ctx.part == view::prefix, !replay, ctx);
    if (!replay) t.slot(0, 8, 2048, 512, 56)->selected = q4_dense::path::mmq;
    return 9;
}
int main() {
    ggml_cgraph g;
    int backend = 1;
    origin src{7, 2, 11, phase::prefill};
    ggml_q4_dispatch(&backend, &g, src, 0, view::full, 0, 3);
    ggml_q4_dispatch(&backend, &g, src, 1, view::prefix, 0, 2);
    output[1].flush();
    src.request = -1;
    src.kind = phase::unknown;
    ggml_q4_dispatch(&backend, &g, src, 1, view::remainder, 2, 5);
    assert(current(&backend, &g).split == -1);
    output[0].flush();
    output[2].flush();
    output[3].flush();
}
"""


class SubmissionTrace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.exe = Path(tmp.name) / "submission"
        code = (GGML / "ggml-backend.cpp").read_text()
        scope = code[code.index("static thread_local const q4_submission::scope"):
                     code.index("static ggml_status ggml_q4_submit_view")]
        subprocess.run(["c++", "-std=c++17", "-pthread", "-I", GGML, "-x", "c++",
                        "-", "-o", cls.exe], input=HEADER + scope + DRIVER,
                       text=True, timeout=30, check=True)

    def run_driver(self, flag):
        env = dict(os.environ, TURINGSERVE_Q4_DENSE_TRACE=flag)
        return subprocess.run([self.exe], env=env, text=True, timeout=5,
                              capture_output=True, check=True).stderr.splitlines(keepends=True)

    def test_off(self):
        self.assertEqual(self.run_driver("0"), [])

    def test_scopes_and_interleaving(self):
        lines = self.run_driver("1")
        cb, full, prefix, replay = parse([lines[i] for i in (0, 2, 3, 1, 4, 5, 6)])
        self.assertEqual([r["view"] for r in (cb, full, prefix, replay)],
                         ["callback", "full", "prefix", "remainder"])
        self.assertEqual((cb["submission"], cb["split"], cb["begin"]), ("unknown", 3, 5))
        self.assertEqual((full["request"], full["phase"]), (11, "prefill"))
        self.assertEqual((prefix["mode"], prefix["submission"], prefix["ubatch"]), ("capture", 7, 2))
        self.assertEqual((replay["mode"], replay["nodes"]), ("replay", []))
        self.assertEqual((replay["request"], replay["phase"]), ("unknown", "unknown"))
        self.assertEqual((prefix["split"], prefix["end"]), (replay["split"], replay["begin"]))

    def test_invalid_provenance(self):
        lines = self.run_driver("1")
        for old, new in [("phase=prefill", "phase=unknown"), ("ubatch=2", "ubatch=unknown"),
                         ("split=1", "split=unknown"), ("begin=0", "begin=1"),
                         ("end=2", "end=0"), ("node=0", "node=2"),
                         ("submission=7", "submission=0")]:
            bad = lines.copy()
            index = 1 if old.startswith("node") else 0
            bad[index] = bad[index].replace(old, new)
            with self.subTest(new=new), self.assertRaises(ValueError):
                parse(bad)
