"""CPU smoke test for row attribution using the production ubatch_add body."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
FLAG = "TURINGSERVE_Q4_ROW_TRACE"

HEADER = r"""
#include "llama-batch.h"
#include <cassert>
#include <cstring>
#define LLAMA_LOG_DEBUG(...) ((void)0)
void llama_batch_allocr::ubatch_print(const llama_ubatch &, int) {}
"""
DRIVER = r"""
int main() {
    using namespace q4_provenance;
    batch_rows server;
    if (!enabled()) {
        assert(server.rows.empty());
        return 0;
    }
    server.mark(0, 1, 8, phase::decode);
    server.mark(1, 4, 9, phase::prefill);
    server.mark(4, 5, 9, phase::verify);
    server.mark(5, 6, 10, phase::prefill);

    llama_batch_allocr alloc(1);
    llama_token values[6] = {};
    llama_pos positions[6] = {};
    int32_t counts[6] = {1,1,1,1,1,1};
    llama_seq_id seq = 0;
    llama_seq_id * ids[6] = {&seq,&seq,&seq,&seq,&seq,&seq};
    int8_t outputs[6] = {};
    alloc.batch = {6, values, nullptr, positions, counts, ids, outputs};
    alloc.n_embd = 0;
    alloc.n_seq_max = 1;
    alloc.set_provenance(server.view(0, 6));
    const auto first = next_submission();
    auto submit = [&](uint64_t id, unsigned index, std::vector<int32_t> order) {
        auto ub = alloc.ubatch_add(order, 1, false);
        emit(id, index, ub.data->provenance);
    };
    submit(first, 0, {3,1,2});
    submit(first, 1, {0});
    submit(first, 2, {4});
    submit(first, 3, {2,4}); // same request, different phase
    submit(first, 4, {5,1}); // different requests, same phase

    // Retry a smaller slice at a nonzero offset. Indices are slice-local.
    alloc.batch.n_tokens = 2;
    alloc.set_provenance(server.view(2, 2));
    server.rows[2] = {}; // allocator must own its copy
    submit(next_submission(), 0, {1,0});
    alloc.set_provenance(server.view(2, 2));
    submit(next_submission(), 0, {1,0});
    alloc.set_provenance(server.view(5, 2)); // truncated metadata
    submit(next_submission(), 0, {0});
    alloc.set_provenance(server.view(0, 1)); // cardinality mismatch
    submit(next_submission(), 0, {0});
    assert(server.remap({-1}).request == -1);
    assert(server.remap({6}).request == -1);
    assert(server.remap({}).request == -1);
}
"""


class RowProvenance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.exe = Path(tmp.name) / "rows"
        source = (ROOT / "src/llama-batch.cpp").read_text()
        constructor = source[source.index("llama_batch_allocr::llama_batch_allocr("):
                             source.index("void llama_batch_allocr::set_tree_parent(")]
        add = source[source.index("llama_ubatch llama_batch_allocr::ubatch_add("):
                     source.index("void llama_batch_allocr::ubatch_print(")]
        # Access only the fixture's allocator internals, without linking a model runtime.
        subprocess.run(["c++", "-std=c++17", "-fno-access-control", "-I", ROOT/"src",
                        "-I", ROOT/"include", "-I", ROOT/"ggml/include",
                        "-x", "c++", "-", "-o", cls.exe],
                       input=HEADER + constructor + add + DRIVER, text=True, check=True, timeout=30)

    def run_trace(self, value):
        env = os.environ.copy()
        env.pop(FLAG, None)
        if value is not None:
            env[FLAG] = value
        return subprocess.run([self.exe], env=env, text=True, capture_output=True,
                              timeout=5, check=True).stderr.splitlines()

    def test_disabled(self):
        for value in (None, "0", "true", "10"):
            self.assertEqual(self.run_trace(value), [])

    def test_actual_remap_and_retry(self):
        expected = [(1, 0, 9, "prefill"), (1, 1, 8, "decode"), (1, 2, 9, "verify"),
                    (1, 3, "unknown", "unknown"), (1, 4, "unknown", "unknown"),
                    (2, 0, 9, "prefill")] + [(i, 0, "unknown", "unknown") for i in (3, 4, 5)]
        self.assertEqual(self.run_trace("1"), [
            f"q4-row submission={s} ubatch={u} request={r} phase={p}" for s, u, r, p in expected])
