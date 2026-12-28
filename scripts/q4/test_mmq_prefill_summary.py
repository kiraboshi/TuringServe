"""Synthetic checks for the offline prefill MMQ summary."""
import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mmq_prefill_summary as S

# Portable override: sibling parsers by default; tests can point at another
# directory with a relative path through the Q4_PERF_SCRIPTS env var.
ROW, DENSE = S.load_parsers(os.environ.get("Q4_PERF_SCRIPTS"))


def row_begin(s):
    return f"q4-row submission={s} event=begin\n"


def row(s, u, r, p):
    return f"q4-row submission={s} ubatch={u} request={r} phase={p}\n"


def row_ret(s, ret, n):
    return f"q4-row submission={s} event=host_return ret={ret} ubatches={n}\n"


def hdr(inv, mode, sub, ub, req, ph, split, view, begin, end, n):
    return (f"q4-dense invocation={inv} device=0 mode={mode} submission={sub} ubatch={ub} "
            f"request={req} phase={ph} split={split} view={view} begin={begin} end={end} "
            f"graph_id=unknown selections={n}\n")


def hdr_unknown(inv, mode, n):
    return (f"q4-dense invocation={inv} device=0 mode={mode} request=unknown phase=unknown "
            f"ubatch=unknown split=unknown graph_id=unknown selections={n}\n")


def node(inv, idx, path, launch=None, m=512, n=56):
    base = f"q4-dense invocation={inv} node={idx} path={path} weight_type=8 k=2048 m={m} n={n}"
    return base + ((" " + launch) if launch else "") + "\n"


TILE_NOSTREAM = ("tile=64,128 grid=4,1,1 block=32,8,1 stream_k=0 check=0 fixup=0 "
                 "fixup_grid=0,0,0 fixup_block=0,0,0")
TILE_STREAM_FIX = ("tile=64,128 grid=36,1,1 block=32,8,1 stream_k=1 check=0 fixup=1 "
                   "fixup_grid=36,4,1 fixup_block=32,4,1")
TILE_STREAM_NOFIX = ("tile=64,128 grid=4,1,1 block=32,8,1 stream_k=1 check=0 fixup=0 "
                     "fixup_grid=0,0,0 fixup_block=0,0,0")
TILE_X32 = ("tile=32,128 grid=4,2,1 block=32,8,1 stream_k=0 check=0 fixup=0 "
            "fixup_grid=0,0,0 fixup_block=0,0,0")


def run(lines):
    return S.summarize(lines, ROW, DENSE)


class Summary(unittest.TestCase):
    def test_direct_and_capture_prefill(self):
        lines = [
            row_begin(1), row(1, 0, 7, "prefill"), row(1, 1, 7, "prefill"), row_ret(1, 0, 2),
            hdr(1, "direct", 1, 0, 7, "prefill", 0, "full", 0, 3, 1),
            node(1, 0, "mmq", TILE_NOSTREAM),
            hdr(2, "capture", 1, 1, 7, "prefill", 0, "full", 0, 3, 2),
            node(2, 0, "mmq", TILE_STREAM_FIX),
            node(2, 1, "mmq", TILE_STREAM_NOFIX),
        ]
        out = run(lines)
        self.assertEqual(out["counted_prefill_mmq"]["direct"]["nodes"], 1)
        self.assertEqual(out["counted_prefill_mmq"]["capture"]["nodes"], 2)
        self.assertEqual(out["distributions"]["direct"]["tiles"], {"64,128": 1})
        self.assertEqual(out["distributions"]["capture"]["tiles"], {"64,128": 2})
        self.assertEqual(out["distributions"]["direct"]["fixup"], {"True": 0, "False": 1})
        self.assertEqual(out["distributions"]["capture"]["fixup"], {"True": 1, "False": 1})
        self.assertEqual(out["distributions"]["capture"]["stream_k"], {"True": 2, "False": 0})
        self.assertEqual(out["distributions"]["capture"]["fixup_grids"], {"36,4,1": 1})
        self.assertEqual(out["row_outcomes"]["host_ok"], 1)

    def test_split_views_both_orders_count_once(self):
        # Same host_ok prefill ubatch: split 0 direct MMQ with tile, split 1
        # direct MMVQ only -> one invocation, not two.
        for mmq_split in (0, 1):
            with self.subTest(mmq_split=mmq_split):
                mmq_inv, mmvq_inv = (1, 2) if mmq_split == 0 else (2, 1)
                lines = [
                    row_begin(1), row(1, 0, 7, "prefill"), row_ret(1, 0, 1),
                    hdr(mmq_inv, "direct", 1, 0, 7, "prefill", mmq_split,
                        "full" if mmq_split == 0 else "remainder",
                        0 if mmq_split == 0 else 3, 3 if mmq_split == 0 else 5, 1),
                    node(mmq_inv, 0, "mmq", TILE_NOSTREAM),
                    hdr(mmvq_inv, "direct", 1, 0, 7, "prefill", 1 - mmq_split,
                        "remainder" if mmq_split == 0 else "full",
                        3 if mmq_split == 0 else 0, 5 if mmq_split == 0 else 3, 1),
                    node(mmvq_inv, 0, "mmvq"),
                ]
                out = run(lines)
                self.assertEqual(out["counted_prefill_mmq"]["direct"]["nodes"], 1)
                self.assertEqual(out["counted_prefill_mmq"]["direct"]["invocations"], 1)
                self.assertEqual(out["counted_prefill_mmq"]["direct"]["matched_prefill_invocations"], 2)
                self.assertEqual(out["distributions"]["direct"]["tiles"], {"64,128": 1})

    def test_empty_and_excluded_only_views(self):
        lines = [
            row_begin(1), row(1, 0, 7, "prefill"), row_ret(1, 0, 1),
            # empty view: 0 selections
            hdr(1, "direct", 1, 0, 7, "prefill", 0, "full", 0, 3, 0),
            # excluded-only view: split path + legacy mmq without tile detail
            hdr(2, "direct", 1, 0, 7, "prefill", 1, "remainder", 3, 6, 3),
            node(2, 0, "split_mmq"),
            node(2, 1, "mmq"),
            node(2, 2, "mmvq"),
        ]
        out = run(lines)
        self.assertEqual(out["counted_prefill_mmq"]["direct"]["nodes"], 0)
        self.assertEqual(out["counted_prefill_mmq"]["direct"]["invocations"], 0)
        self.assertEqual(out["counted_prefill_mmq"]["direct"]["matched_prefill_invocations"], 2)
        self.assertEqual(out["excluded"]["split_path_node"], 1)
        self.assertEqual(out["excluded"]["legacy_no_tile_node"], 1)
        self.assertEqual(out["excluded"]["non_mmq_path_node"], 1)

    def test_direct_and_capture_distributions_separate(self):
        lines = [
            row_begin(1), row(1, 0, 7, "prefill"), row(1, 1, 7, "prefill"), row_ret(1, 0, 2),
            hdr(1, "direct", 1, 0, 7, "prefill", 0, "full", 0, 3, 1),
            node(1, 0, "mmq", TILE_NOSTREAM),
            hdr(2, "capture", 1, 1, 7, "prefill", 0, "full", 0, 3, 1),
            node(2, 0, "mmq", TILE_X32),
        ]
        out = run(lines)
        self.assertEqual(out["distributions"]["direct"]["tiles"], {"64,128": 1})
        self.assertEqual(out["distributions"]["capture"]["tiles"], {"32,128": 1})
        self.assertEqual(out["distributions"]["direct"]["fixup"], {"True": 0, "False": 1})
        self.assertEqual(out["distributions"]["capture"]["fixup"], {"True": 0, "False": 1})

    def test_replay_and_unknown(self):
        lines = [
            hdr_unknown(1, "replay", 0),
            hdr_unknown(2, "direct", 0),
        ]
        out = run(lines)
        self.assertEqual(out["excluded"]["replay"], 1)
        self.assertEqual(out["excluded"]["unknown_provenance"], 1)
        self.assertEqual(out["counted_prefill_mmq"]["direct"]["nodes"], 0)

    def test_nonzero_and_unresolved(self):
        lines = [
            row_begin(1), row(1, 0, 7, "prefill"), row_ret(1, 1, 1),
            row_begin(2), row(2, 0, 7, "prefill"),
            hdr(1, "direct", 1, 0, 7, "prefill", 0, "full", 0, 3, 1),
            node(1, 0, "mmq", TILE_NOSTREAM),
            hdr(2, "direct", 2, 0, 7, "prefill", 0, "full", 0, 3, 1),
            node(2, 0, "mmq", TILE_NOSTREAM),
        ]
        out = run(lines)
        self.assertEqual(out["excluded"]["nonzero_host_return"], 1)
        self.assertEqual(out["excluded"]["unresolved_attempt"], 1)
        self.assertEqual(out["counted_prefill_mmq"]["direct"]["nodes"], 0)
        self.assertEqual(out["row_outcomes"], {"host_ok": 0, "host_nonzero": 1, "unresolved": 1})

    def test_mismatch_and_non_prefill(self):
        lines = [
            row_begin(1), row(1, 0, 7, "prefill"), row_ret(1, 0, 1),
            row_begin(2), row(2, 0, 7, "decode"), row_ret(2, 0, 1),
            hdr(1, "direct", 1, 0, 8, "prefill", 0, "full", 0, 3, 1),
            node(1, 0, "mmq", TILE_NOSTREAM),
            hdr(2, "direct", 2, 0, 7, "decode", 0, "full", 0, 3, 1),
            node(2, 0, "mmq", TILE_NOSTREAM),
        ]
        out = run(lines)
        self.assertEqual(out["excluded"]["mismatched_ubatch_row"], 1)
        self.assertEqual(out["excluded"]["non_prefill_phase"], 1)
        self.assertEqual(out["counted_prefill_mmq"]["direct"]["nodes"], 0)

    def test_split_and_legacy_and_non_mmq(self):
        lines = [
            row_begin(1), row(1, 0, 7, "prefill"), row_ret(1, 0, 1),
            hdr(1, "direct", 1, 0, 7, "prefill", 0, "full", 0, 5, 4),
            node(1, 0, "split_mmq"),
            node(1, 1, "split_mmvq"),
            node(1, 2, "mmq"),
            node(1, 3, "mmvq"),
        ]
        out = run(lines)
        self.assertEqual(out["excluded"]["split_path_node"], 2)
        self.assertEqual(out["excluded"]["legacy_no_tile_node"], 1)
        self.assertEqual(out["excluded"]["non_mmq_path_node"], 1)
        self.assertEqual(out["counted_prefill_mmq"]["direct"]["nodes"], 0)

    def test_unmatched_submission(self):
        lines = [
            row_begin(1), row(1, 0, 7, "prefill"), row_ret(1, 0, 1),
            hdr(1, "direct", 9, 0, 7, "prefill", 0, "full", 0, 3, 1),
            node(1, 0, "mmq", TILE_NOSTREAM),
        ]
        out = run(lines)
        self.assertEqual(out["excluded"]["unmatched_submission"], 1)
        self.assertEqual(out["counted_prefill_mmq"]["direct"]["nodes"], 0)

    def test_portable_override(self):
        # Q4_PERF_SCRIPTS accepts a relative path; default is the sibling dir.
        self.assertEqual(Path(S.DEFAULT_PERF_SCRIPTS).resolve(), HERE)
        row, dense = S.load_parsers(os.path.relpath(HERE, HERE))
        self.assertEqual(row.__name__, "read_row_trace")
        self.assertEqual(dense.__name__, "read_dense_trace")


if __name__ == "__main__":
    unittest.main()
