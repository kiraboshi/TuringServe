"""Exercise production host assignments with synthetic dimensions, without CUDA."""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from read_dense_trace import parse

CUDA = Path(__file__).resolve().parents[2] / "ggml/src/ggml-cuda"
DRIVER = r"""
#include "dense-trace.hpp"
#include <cassert>
using namespace q4_dense;
struct arguments { tile * dense_tile; int nrows_x; };
void observe(selection * slot, bool stream_k, bool fixup_needed) {
    arguments args{slot ? slot->direct_mmq() : nullptr, 512};
    const int mmq_x = 64, mmq_y = 128;
    const dimensions block_dims{32,8,1}, block_nums_xy_tiling{4,1,1};
    const dimensions block_nums_stream_k{fixup_needed ? 36u : 4u,1,1};
    const dimensions block_nums_fixup{36,4,1}, block_dims_fixup{32,4,1};
    if (!stream_k) {
        // TILING
    } else {
        // STREAM
    }
}
int main() {
    for (int mode = 0; mode < 3; ++mode) {
        trace t;
        if (enabled()) t.prepare(0, 8, mode != 0, mode == 1);
        observe(nullptr, true, true);  // routed fallback slice
        int i = 0;
        for (auto p : {path::mmq, path::mmq, path::mmq, path::split_mmq, path::mmvq}) {
            auto * slot = t.slot(i, 8, 2048, 512, 56);
            if (slot) {
                slot->selected = p;
                assert((slot->direct_mmq() != nullptr) == (p == path::mmq));
            }
            observe(slot, i != 0, i == 1);
            ++i;
        }
        t.flush();
    }
}
"""


class DenseTiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        code = (CUDA/"mmq.cuh").read_text()
        tiled, stream = re.findall(r"if \(args\.dense_tile\) \{[^;]+;\s*\}", code)
        driver = DRIVER.replace("// TILING", tiled).replace("// STREAM", stream)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.exe = Path(tmp.name)/"tiles"
        subprocess.run(["c++", "-std=c++17", "-I", CUDA, "-x", "c++", "-", "-o", cls.exe],
                       input=driver, text=True, check=True, timeout=30)

    def lines(self, flag):
        env = dict(os.environ, TURINGSERVE_Q4_DENSE_TRACE=flag)
        return subprocess.run([self.exe], env=env, check=True, capture_output=True,
                              timeout=5, text=True).stderr.splitlines(keepends=True)

    def test_host_selection(self):
        self.assertEqual(self.lines("0"), [])
        direct, capture, replay = parse(self.lines("1"))
        self.assertEqual(replay["nodes"], [])
        for group in (direct, capture):
            tiled, stream, nofix, split, vec = group["nodes"]
            self.assertEqual(tiled["launch"]["grid"], [4, 1, 1])
            self.assertFalse(tiled["launch"]["stream_k"])
            self.assertEqual(stream["launch"]["tile"], [64, 128])
            self.assertEqual(stream["launch"]["fixup_grid"], [36, 4, 1])
            self.assertEqual(stream["launch"]["fixup_block"], [32, 4, 1])
            self.assertTrue(nofix["launch"]["stream_k"])
            self.assertFalse(nofix["launch"]["fixup"])
            self.assertNotIn("launch", split)
            self.assertNotIn("launch", vec)

    def test_reject_false_detail(self):
        for old, new in [("path=mmq", "path=split_mmq"), ("fixup=1", "fixup=0"),
                         ("stream_k=1", "stream_k=0"), ("check=0", "check=1"),
                         ("fixup_grid=36", "fixup_grid=0")]:
            rows = self.lines("1")
            rows[2] = rows[2].replace(old, new)
            with self.subTest(old=old), self.assertRaises(ValueError):
                parse(rows)

    def test_explicit_binding(self):
        dispatch = (CUDA/"ggml-cuda.cu").read_text()
        self.assertEqual(dispatch.count("selection->direct_mmq()"), 1)
        self.assertIn("ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst, selection ? selection->direct_mmq() : nullptr);", dispatch)
        self.assertIn("ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);", dispatch)
        mmq = (CUDA/"mmq.cu").read_text()
        self.assertIn("use_stream_k, ne1, dense_tile}", mmq)
        self.assertIn("use_stream_k, src1_ncols}", mmq)
        self.assertIn("use_stream_k, ne12}", mmq)
