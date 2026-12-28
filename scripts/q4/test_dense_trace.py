"""CPU-only checks for the production trace recorder and branch placement."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from read_dense_trace import parse

CUDA = Path(__file__).resolve().parents[2] / "ggml/src/ggml-cuda"
FLAG = "TURINGSERVE_Q4_DENSE_TRACE"
DRIVER = r"""
#include "dense-trace.hpp"
using namespace q4_dense;
int main() {
    for (int mode = 0; mode < 3; ++mode) {
        trace t;
        if (enabled()) t.prepare(2, 9, mode != 0, mode == 1);
        int i = 2;
        for (auto p : {path::mmq, path::mmvq, path::split_mmq, path::split_mmvq, path::other}) {
            auto * out = t.slot(i++, 8, 2048, 512, 56);
            if (bool(out) != (enabled() && mode != 2)) return 1;
            if (out && p != path::other) out->selected = p;
        }
        t.flush();
    }
}
"""


class DenseTrace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.exe = Path(tmp.name) / "trace"
        subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", CUDA,
                        "-x", "c++", "-", "-o", cls.exe], input=DRIVER, text=True,
                       check=True, timeout=30)

    def read(self, flag):
        env = os.environ.copy()
        env.pop(FLAG, None)
        if flag is not None:
            env[FLAG] = flag
        proc = subprocess.run([self.exe], env=env, text=True, capture_output=True,
                              timeout=5, check=True)
        return [dict(field.split("=") for field in line.split()[1:])
                for line in proc.stderr.splitlines()]

    def test_default_off(self):
        for value in (None, "", "0", "true", "10"):
            self.assertEqual(self.read(value), [])

    def test_modes_and_selection(self):
        rows = self.read("1")
        self.assertEqual(len(rows), 13)
        for i, mode in enumerate(("direct", "capture", "replay"), 1):
            header, *nodes = [r for r in rows if r["invocation"] == str(i)]
            self.assertEqual(header["mode"], mode)
            self.assertEqual(header["device"], "2")
            for key in ("request", "phase", "ubatch", "split", "graph_id"):
                self.assertEqual(header[key], "unknown")
            self.assertEqual(int(header["selections"]), len(nodes))
            if mode == "replay":
                self.assertEqual(nodes, [])
                continue
            self.assertEqual([r["path"] for r in nodes],
                             ["mmq", "mmvq", "split_mmq", "split_mmvq", "other"])
            self.assertEqual([int(r["node"]) for r in nodes], list(range(2, 7)))
            self.assertTrue(all(r["n"] == "56" for r in nodes))

    def test_emitter_to_reader(self):
        proc = subprocess.run([self.exe], env={**os.environ, FLAG: "1"}, text=True,
                              capture_output=True, timeout=5, check=True)
        groups = parse(proc.stderr.splitlines(keepends=True))
        self.assertEqual([(g["mode"], len(g["nodes"])) for g in groups],
                         [("direct", 5), ("capture", 5), ("replay", 0)])

    def test_source_binding(self):
        source = (CUDA / "ggml-cuda.cu").read_text()
        for label, call in [
                ("mmq", "ggml_cuda_mul_mat_q("), ("mmvq", "ggml_cuda_mul_mat_vec_q("),
                ("split_mmq", "ggml_cuda_op_mul_mat(ctx, src0, src1, dst, ggml_cuda_op_mul_mat_q,"),
                ("split_mmvq", "ggml_cuda_op_mul_mat(ctx, src0, src1, dst, ggml_cuda_op_mul_mat_vec_q,")]:
            following = source.split("selection->selected = q4_dense::path::" + label + "; }", 1)[1]
            self.assertTrue(following.lstrip().startswith(call))
        self.assertIn("ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);", source)
        self.assertEqual(source.count("trace->slot("), 1)
