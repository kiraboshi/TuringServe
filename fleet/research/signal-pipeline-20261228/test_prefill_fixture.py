#!/usr/bin/env python3
"""Regression tests for the R44 synthetic prefill-layout fixture (#35006).

Synthetic rows only. No model reads, no launches, no network.
"""

import copy
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from prefill_fixture import evaluate, FixtureError  # noqa: E402

# Base fixture mirroring the design:
#   G=RESHAPE(gamma), R=RMS_NORM(X), P=MUL(R,G), V=RESHAPE(P), U=VIEW(V),
#   C=MUL_MAT(W,U)
# ordered so R is immediately followed by P (candidate); G sits before R.
BASE = {
    "schema": "q4-prefill-layout-v1",
    "synthetic": True,
    "request": {"id": "req-1", "phase": "prefill", "ubatch": 56,
                "split": 0, "graph": 0, "device": 0},
    "nodes": [
        {"id": 0, "op": "NONE", "name": "X", "type": "F32",
         "shape": [2048, 56], "src": []},
        {"id": 1, "op": "NONE", "name": "gamma", "type": "F32",
         "shape": [2048, 1], "src": []},
        {"id": 2, "op": "RESHAPE", "name": "G", "type": "F32",
         "shape": [2048, 1], "src": [1], "view_src": 1, "view_offs": 0,
         "contiguous": True, "storage": "gamma"},
        {"id": 3, "op": "RMS_NORM", "name": "R", "type": "F32",
         "shape": [2048, 56], "src": [0]},
        {"id": 4, "op": "MUL", "name": "P", "type": "F32",
         "shape": [2048, 56], "src": [3, 2]},
        {"id": 5, "op": "RESHAPE", "name": "V", "type": "F32",
         "shape": [2048, 56], "src": [4], "view_src": 4, "view_offs": 0,
         "contiguous": True, "storage": "P"},
        {"id": 6, "op": "VIEW", "name": "U", "type": "F32",
         "shape": [2048, 56], "src": [5], "view_src": 5, "view_offs": 0,
         "contiguous": True, "storage": "P"},
        {"id": 7, "op": "MUL_MAT", "name": "C", "type": "F32",
         "shape": [512, 56], "src": ["ext:W", 6]},
    ],
    "external": {"W": {"type": "Q8_0", "shape": [2048, 512]}},
}


def run(fixture):
    return evaluate(copy.deepcopy(fixture))


def cand(res, node):
    for c in res["candidates"]:
        if c["node"] == node:
            return c
    raise AssertionError(f"no candidate for node {node}")


def verdict(res, node):
    for v in res["verdicts"]:
        if v["node"] == node:
            return v
    raise AssertionError(f"no verdict for node {node}")


class Structural(unittest.TestCase):
    def test_base_is_structural_candidate(self):
        r = run(BASE)
        c = cand(r, 7)
        self.assertEqual(c["status"], "structural_candidate")
        self.assertEqual(c["producer"], 4)
        self.assertEqual(c["norm"], 3)
        self.assertEqual(c["nrows"], 56)
        self.assertEqual(c["src0_type"], "Q8_0")
        # ordered IDs and source IDs preserved
        self.assertEqual(c["chain"], [6, 5])

    def test_move_g_between_r_and_p_rejects(self):
        f = copy.deepcopy(BASE)
        # order: X, gamma, R, G, P, V, U, C  -> G between R and P
        f["nodes"] = [
            f["nodes"][0], f["nodes"][1], f["nodes"][3], f["nodes"][2],
            f["nodes"][4], f["nodes"][5], f["nodes"][6], f["nodes"][7],
        ]
        r = run(f)
        c = cand(r, 7)
        self.assertEqual(c["status"], "reject")

    def test_wrong_r_edge_rejects(self):
        f = copy.deepcopy(BASE)
        # P no longer takes R as a source
        for n in f["nodes"]:
            if n["id"] == 4:
                n["src"] = [0, 2]
        r = run(f)
        c = cand(r, 7)
        self.assertEqual(c["status"], "reject")

    def test_intervening_arithmetic_after_p_rejects(self):
        f = copy.deepcopy(BASE)
        # replace V=RESHAPE(P) with V=SCALE(P): arithmetic between P and C
        for n in f["nodes"]:
            if n["id"] == 5:
                n["op"] = "SCALE"
                n["view_src"] = None
                n["storage"] = None
        r = run(f)
        c = cand(r, 7)
        self.assertEqual(c["status"], "reject")
        self.assertEqual(c["reason"], "intervening_arithmetic")

    def test_mul_mat_id_rejects(self):
        f = copy.deepcopy(BASE)
        for n in f["nodes"]:
            if n["id"] == 7:
                n["op"] = "MUL_MAT_ID"
        r = run(f)
        c = cand(r, 7)
        self.assertEqual(c["status"], "reject")
        self.assertEqual(c["reason"], "mul_mat_id_unsupported")

    def test_f16_weight_rejects(self):
        f = copy.deepcopy(BASE)
        f["external"]["W"]["type"] = "F16"
        r = run(f)
        c = cand(r, 7)
        self.assertEqual(c["status"], "reject")
        self.assertEqual(c["reason"], "src0_type_unsupported")

    def test_eight_rows_rejects(self):
        f = copy.deepcopy(BASE)
        for n in f["nodes"]:
            if n["id"] in (0, 3, 4, 5, 6):
                n["shape"] = [2048, 8]
            if n["id"] == 7:
                n["shape"] = [512, 8]
        r = run(f)
        c = cand(r, 7)
        self.assertEqual(c["status"], "reject")
        self.assertEqual(c["reason"], "batch_too_small")

    def test_nine_rows_is_candidate(self):
        f = copy.deepcopy(BASE)
        for n in f["nodes"]:
            if n["id"] in (0, 3, 4, 5, 6):
                n["shape"] = [2048, 9]
            if n["id"] == 7:
                n["shape"] = [512, 9]
        r = run(f)
        c = cand(r, 7)
        self.assertEqual(c["status"], "structural_candidate")
        self.assertEqual(c["nrows"], 9)

    def test_missing_external_metadata_is_unknown(self):
        f = copy.deepcopy(BASE)
        f["external"] = {}
        r = run(f)
        c = cand(r, 7)
        self.assertEqual(c["status"], "unknown")
        self.assertEqual(c["reason"], "missing_src0_metadata")

    def test_nonzero_view_offset_is_unknown(self):
        f = copy.deepcopy(BASE)
        for n in f["nodes"]:
            if n["id"] == 6:
                n["view_offs"] = 128
        r = run(f)
        c = cand(r, 7)
        self.assertEqual(c["status"], "unknown")
        self.assertEqual(c["reason"], "nonzero_view_offset")

    def test_unknown_contiguity_is_unknown(self):
        f = copy.deepcopy(BASE)
        for n in f["nodes"]:
            if n["id"] == 5:
                del n["contiguous"]
        r = run(f)
        c = cand(r, 7)
        self.assertEqual(c["status"], "unknown")
        self.assertEqual(c["reason"], "unknown_contiguity")

    def test_missing_view_storage_is_unknown(self):
        f = copy.deepcopy(BASE)
        for n in f["nodes"]:
            if n["id"] == 6:
                del n["storage"]
        r = run(f)
        c = cand(r, 7)
        self.assertEqual(c["status"], "unknown")
        self.assertEqual(c["reason"], "unknown_view_storage")

    def test_requires_synthetic_marker(self):
        f = copy.deepcopy(BASE)
        f["synthetic"] = False
        with self.assertRaises(FixtureError):
            run(f)

    def test_rejects_unknown_schema(self):
        f = copy.deepcopy(BASE)
        f["schema"] = "other"
        with self.assertRaises(FixtureError):
            run(f)


def _disp_entry(r, node):
    for e in r["dispatch"]["candidates"]:
        if e["node"] == node:
            return e
    raise AssertionError(f"no dispatch entry for node {node}")


class ViewChainStrict(unittest.TestCase):
    """R56: each view-chain mutation on node 6 must stop confirmed_reuse."""

    def _base_ctx(self):
        f = copy.deepcopy(BASE)
        ctx = {"request": "req-1", "phase": "prefill", "ubatch": 56,
               "split": 0, "graph": 0, "device": 0}
        f["dispatch"] = [dict(ctx, node=7, dispatch="dense_mmq")]
        f["scratch"] = [dict(ctx, writer=4, reader=7, format="q8_1_mmq",
                             packed=True)]
        return f

    def _mutate6(self, **kw):
        f = self._base_ctx()
        for n in f["nodes"]:
            if n["id"] == 6:
                n.update(kw)
        return f

    def test_base_confirms(self):
        r = run(self._base_ctx())
        self.assertEqual(verdict(r, 7)["verdict"], "confirmed_reuse")

    def test_view_offs_null_not_confirmed(self):
        f = self._mutate6(view_offs=None)
        r = run(f)
        self.assertNotEqual(verdict(r, 7)["verdict"], "confirmed_reuse")
        self.assertEqual(cand(r, 7)["status"], "unknown")

    def test_storage_different_not_confirmed(self):
        f = self._mutate6(storage="different")
        r = run(f)
        self.assertNotEqual(verdict(r, 7)["verdict"], "confirmed_reuse")
        self.assertEqual(cand(r, 7)["reason"], "view_storage_mismatch")

    def test_type_f16_not_confirmed(self):
        f = self._mutate6(type="F16")
        r = run(f)
        self.assertNotEqual(verdict(r, 7)["verdict"], "confirmed_reuse")
        self.assertEqual(cand(r, 7)["reason"], "view_not_f32")

    def test_shape_1_1_not_confirmed(self):
        f = self._mutate6(shape=[1, 1])
        r = run(f)
        self.assertNotEqual(verdict(r, 7)["verdict"], "confirmed_reuse")
        self.assertEqual(cand(r, 7)["status"], "reject")

    def test_contiguous_string_false_not_confirmed(self):
        f = self._mutate6(contiguous="false")
        r = run(f)
        self.assertNotEqual(verdict(r, 7)["verdict"], "confirmed_reuse")
        self.assertEqual(cand(r, 7)["reason"], "invalid_contiguity")

    def test_view_offs_string_zero_not_confirmed(self):
        f = self._mutate6(view_offs="0")
        r = run(f)
        self.assertEqual(cand(r, 7)["reason"], "invalid_view_offset")

    def test_contiguous_zero_int_not_confirmed(self):
        f = self._mutate6(contiguous=0)
        r = run(f)
        self.assertEqual(cand(r, 7)["reason"], "invalid_contiguity")

    def test_view_edge_mismatch(self):
        f = self._base_ctx()
        for n in f["nodes"]:
            if n["id"] == 6:
                n["view_src"] = 4
        r = run(f)
        self.assertNotEqual(verdict(r, 7)["verdict"], "confirmed_reuse")

    def test_w_shape_mismatch_rejects(self):
        f = self._base_ctx()
        f["external"]["W"]["shape"] = [1024, 512]
        r = run(f)
        self.assertEqual(cand(r, 7)["reason"], "src0_shape_mismatch")

    def test_c_shape_mismatch_rejects(self):
        f = self._base_ctx()
        for n in f["nodes"]:
            if n["id"] == 7:
                n["shape"] = [256, 56]
        r = run(f)
        self.assertEqual(cand(r, 7)["reason"], "mul_mat_shape_mismatch")

    def test_missing_c_shape_unknown(self):
        f = self._base_ctx()
        for n in f["nodes"]:
            if n["id"] == 7:
                n.pop("shape", None)
        r = run(f)
        self.assertEqual(cand(r, 7)["status"], "unknown")
        self.assertEqual(cand(r, 7)["reason"], "missing_mul_mat_shape")

    def test_missing_w_shape_unknown(self):
        f = self._base_ctx()
        f["external"]["W"].pop("shape", None)
        r = run(f)
        self.assertEqual(cand(r, 7)["status"], "unknown")
        self.assertEqual(cand(r, 7)["reason"], "missing_src0_shape")


class DispatchJoin(unittest.TestCase):
    def test_mock_dense_mmq_is_dispatch_match_only(self):
        f = copy.deepcopy(BASE)
        f["dispatch"] = [{"request": "req-1", "phase": "prefill", "ubatch": 56,
                          "split": 0, "graph": 0, "device": 0, "node": 7,
                          "dispatch": "dense_mmq"}]
        r = run(f)
        self.assertEqual(_disp_entry(r, 7)["state"], "match")
        # no scratch link -> not confirmed
        self.assertEqual(verdict(r, 7)["verdict"], "dispatch_match_only")

    def test_mmvq_is_mismatch(self):
        f = copy.deepcopy(BASE)
        f["dispatch"] = [{"request": "req-1", "phase": "prefill", "ubatch": 56,
                          "split": 0, "graph": 0, "device": 0, "node": 7,
                          "dispatch": "mmvq"}]
        r = run(f)
        self.assertEqual(_disp_entry(r, 7)["state"], "mismatch")
        self.assertEqual(verdict(r, 7)["verdict"], "dispatch_mismatch")

    def test_absent_dispatch_is_unknown(self):
        r = run(BASE)
        self.assertEqual(_disp_entry(r, 7)["state"], "unknown")
        self.assertEqual(verdict(r, 7)["verdict"], "structural_only")

    def test_wrong_split_is_unknown(self):
        f = copy.deepcopy(BASE)
        f["dispatch"] = [{"request": "req-1", "phase": "prefill", "ubatch": 56,
                          "split": 1, "graph": 0, "device": 0, "node": 7,
                          "dispatch": "dense_mmq"}]
        r = run(f)
        self.assertEqual(_disp_entry(r, 7)["state"], "unknown")

    # --- R46 findings -----------------------------------------------------
    def _base_with_ctx(self):
        f = copy.deepcopy(BASE)
        ctx = {"request": "req-1", "phase": "prefill", "ubatch": 56,
               "split": 0, "graph": 0, "device": 0}
        f["dispatch"] = [dict(ctx, node=7, dispatch="dense_mmq")]
        f["scratch"] = [dict(ctx, writer=4, reader=7, format="q8_1_mmq",
                             packed=True)]
        return f

    def test_complete_context_confirms_reuse(self):
        r = run(self._base_with_ctx())
        self.assertEqual(verdict(r, 7)["verdict"], "confirmed_reuse")

    def test_scratch_split_mismatch_not_linked(self):
        f = self._base_with_ctx()
        f["scratch"][0]["split"] = 1
        r = run(f)
        self.assertEqual(verdict(r, 7)["verdict"], "dispatch_match_only")

    def test_scratch_packed_omitted_not_linked(self):
        f = self._base_with_ctx()
        del f["scratch"][0]["packed"]
        r = run(f)
        self.assertEqual(verdict(r, 7)["verdict"], "dispatch_match_only")

    def test_scratch_packed_string_false_not_linked(self):
        f = self._base_with_ctx()
        f["scratch"][0]["packed"] = "false"
        r = run(f)
        self.assertEqual(verdict(r, 7)["verdict"], "dispatch_match_only")

    def test_scratch_wrong_format_not_linked(self):
        f = self._base_with_ctx()
        f["scratch"][0]["format"] = "q8_1"
        r = run(f)
        self.assertEqual(verdict(r, 7)["verdict"], "dispatch_match_only")

    def test_scratch_conflicting_duplicate_not_linked(self):
        f = self._base_with_ctx()
        f["scratch"].append({"request": "req-1", "phase": "prefill",
                             "ubatch": 56, "split": 0, "graph": 0,
                             "device": 0, "writer": 4, "reader": 7,
                             "format": "q8_1_mmq", "packed": False})
        r = run(f)
        self.assertEqual(verdict(r, 7)["verdict"], "dispatch_match_only")

    def test_scratch_incomplete_context_not_linked(self):
        f = self._base_with_ctx()
        del f["scratch"][0]["device"]
        r = run(f)
        self.assertEqual(verdict(r, 7)["verdict"], "dispatch_match_only")

    def test_device_removed_both_sides_is_unknown(self):
        f = copy.deepcopy(BASE)
        f["request"].pop("device", None)
        f["dispatch"] = [{"request": "req-1", "phase": "prefill", "ubatch": 56,
                          "split": 0, "graph": 0, "node": 7,
                          "dispatch": "dense_mmq"}]
        r = run(f)
        self.assertEqual(_disp_entry(r, 7)["state"], "unknown")
        self.assertEqual(_disp_entry(r, 7)["reason"],
                         "incomplete_request_context")

    def test_dispatch_row_missing_device_ignored(self):
        f = self._base_with_ctx()
        del f["dispatch"][0]["device"]
        r = run(f)
        self.assertEqual(_disp_entry(r, 7)["state"], "unknown")

    def test_conflicting_dispatch_duplicate_both_orders(self):
        for order in (("dense_mmq", "mmvq"), ("mmvq", "dense_mmq")):
            f = self._base_with_ctx()
            ctx = {"request": "req-1", "phase": "prefill", "ubatch": 56,
                   "split": 0, "graph": 0, "device": 0, "node": 7}
            f["dispatch"] = [dict(ctx, dispatch=order[0]),
                             dict(ctx, dispatch=order[1])]
            r = run(f)
            self.assertEqual(_disp_entry(r, 7)["state"], "unknown", order)
            self.assertEqual(_disp_entry(r, 7)["reason"],
                             "conflicting_duplicate", order)

    def test_identical_dispatch_duplicate_is_ok(self):
        f = self._base_with_ctx()
        ctx = {"request": "req-1", "phase": "prefill", "ubatch": 56,
               "split": 0, "graph": 0, "device": 0, "node": 7}
        f["dispatch"] = [dict(ctx, dispatch="dense_mmq"),
                         dict(ctx, dispatch="dense_mmq")]
        r = run(f)
        self.assertEqual(_disp_entry(r, 7)["state"], "match")

    def test_cli_json_with_scratch_present(self):
        import json
        import subprocess
        import tempfile
        f = self._base_with_ctx()
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(f, tf)
            path = tf.name
        try:
            proc = subprocess.run(
                [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                              "prefill_fixture.py"), path],
                capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = json.loads(proc.stdout)  # must be valid JSON
            self.assertIn("verdicts", out)
            self.assertIsInstance(out["scratch"], list)
        finally:
            os.unlink(path)

    # --- R52 findings: type-strict joins --------------------------------
    def test_dispatch_device_false_does_not_match_zero(self):
        f = self._base_with_ctx()
        f["dispatch"][0]["device"] = False
        r = run(f)
        self.assertEqual(_disp_entry(r, 7)["state"], "unknown")

    def test_scratch_reader_float_does_not_match_int(self):
        f = self._base_with_ctx()
        f["scratch"][0]["reader"] = 7.0
        r = run(f)
        self.assertEqual(verdict(r, 7)["verdict"], "dispatch_match_only")

    def test_scratch_duplicate_packed_true_then_one(self):
        f = self._base_with_ctx()
        ctx = {"request": "req-1", "phase": "prefill", "ubatch": 56,
               "split": 0, "graph": 0, "device": 0}
        f["scratch"] = [dict(ctx, writer=4, reader=7, format="q8_1_mmq",
                             packed=True),
                        dict(ctx, writer=4, reader=7, format="q8_1_mmq",
                             packed=1)]
        r = run(f)
        self.assertEqual(verdict(r, 7)["verdict"], "dispatch_match_only")

    def test_scratch_duplicate_packed_one_then_true(self):
        f = self._base_with_ctx()
        ctx = {"request": "req-1", "phase": "prefill", "ubatch": 56,
               "split": 0, "graph": 0, "device": 0}
        f["scratch"] = [dict(ctx, writer=4, reader=7, format="q8_1_mmq",
                             packed=1),
                        dict(ctx, writer=4, reader=7, format="q8_1_mmq",
                             packed=True)]
        r = run(f)
        self.assertEqual(verdict(r, 7)["verdict"], "dispatch_match_only")

    def test_scratch_first_good_then_bad_row_blocks(self):
        f = self._base_with_ctx()
        ctx = {"request": "req-1", "phase": "prefill", "ubatch": 56,
               "split": 0, "graph": 0, "device": 0}
        f["scratch"] = [dict(ctx, writer=4, reader=7, format="q8_1_mmq",
                             packed=True),
                        dict(ctx, writer=4, reader=7, format="q8_1",
                             packed=True)]
        r = run(f)
        self.assertEqual(verdict(r, 7)["verdict"], "dispatch_match_only")

    def test_unhashable_dispatch_value_is_safe(self):
        f = self._base_with_ctx()
        f["dispatch"][0]["dispatch"] = ["dense_mmq"]
        r = run(f)
        self.assertEqual(_disp_entry(r, 7)["state"], "unknown")

    def test_unhashable_dispatch_duplicate_is_safe(self):
        f = self._base_with_ctx()
        ctx = {"request": "req-1", "phase": "prefill", "ubatch": 56,
               "split": 0, "graph": 0, "device": 0, "node": 7}
        f["dispatch"] = [dict(ctx, dispatch={"k": "dense_mmq"}),
                         dict(ctx, dispatch="mmvq")]
        r = run(f)
        self.assertEqual(_disp_entry(r, 7)["state"], "unknown")

    def test_unhashable_scratch_format_is_safe(self):
        f = self._base_with_ctx()
        f["scratch"][0]["format"] = ["q8_1_mmq"]
        r = run(f)
        self.assertEqual(verdict(r, 7)["verdict"], "dispatch_match_only")

    def test_scratch_writer_float_does_not_match(self):
        f = self._base_with_ctx()
        f["scratch"][0]["writer"] = 4.0
        r = run(f)
        self.assertEqual(verdict(r, 7)["verdict"], "dispatch_match_only")

    def test_dispatch_ubatch_float_does_not_match(self):
        f = self._base_with_ctx()
        f["dispatch"][0]["ubatch"] = 56.0
        r = run(f)
        self.assertEqual(_disp_entry(r, 7)["state"], "unknown")

    def test_dispatch_split_bool_does_not_match(self):
        f = self._base_with_ctx()
        f["dispatch"][0]["split"] = False
        r = run(f)
        self.assertEqual(_disp_entry(r, 7)["state"], "unknown")

    def test_cli_json_with_unhashable_fields(self):
        import json
        import subprocess
        import tempfile
        f = self._base_with_ctx()
        f["dispatch"][0]["dispatch"] = ["dense_mmq"]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(f, tf)
            path = tf.name
        try:
            proc = subprocess.run(
                [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                              "prefill_fixture.py"), path],
                capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = json.loads(proc.stdout)
            self.assertIn("verdicts", out)
        finally:
            os.unlink(path)

    def test_scratch_wrong_reader_not_linked(self):
        f = self._base_with_ctx()
        f["scratch"][0]["reader"] = 99
        r = run(f)
        self.assertEqual(verdict(r, 7)["verdict"], "dispatch_match_only")

    def test_reject_candidate_stays_reject_with_dispatch(self):
        f = copy.deepcopy(BASE)
        f["external"]["W"]["type"] = "F16"
        f["dispatch"] = [{"request": "req-1", "phase": "prefill", "ubatch": 56,
                          "split": 0, "graph": 0, "device": 0, "node": 7,
                          "dispatch": "dense_mmq"}]
        r = run(f)
        self.assertEqual(verdict(r, 7)["verdict"], "reject")


def run_selftest():
    suite = unittest.TestLoader().loadTestsFromModule(sys.modules[__name__])
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    unittest.main(verbosity=2)
