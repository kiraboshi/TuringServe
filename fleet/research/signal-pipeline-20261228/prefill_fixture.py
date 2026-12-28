#!/usr/bin/env python3
"""Offline synthetic prefill-layout fixture for upstream #35006 (R44).

Tests the #35006 eligibility logic (RMSNorm Q8_1 activation reuse for dense MMQ)
on a *synthetic* ordered layout, separating the structural match from the
observed dispatch. No model reads, no launches, no network.

Fixture schema `q4-prefill-layout-v1`:

{
  "schema": "q4-prefill-layout-v1",
  "synthetic": true,
  "request": {"id": ..., "phase": "prefill", "ubatch": N, "split": 0,
              "graph": 0, "device": 0},
  "nodes": [
    {"id": 0, "op": "NONE", "name": "X", "type": "F32", "shape": [2048, 56],
     "src": []},
    ...
  ],
  "external": {"W": {"type": "Q8_0", "shape": [2048, 512]}},
  "dispatch": [ ... optional ... ],
  "scratch":  [ ... optional ... ]
}

Node fields: id, op, name, type, shape, src. VIEW/RESHAPE nodes may carry
view_src, view_offs, contiguous, storage. External tensors are referenced in
src as "ext:<name>".

The evaluator mirrors the #35006 producer/consumer rules:
  - a producer is a MUL node that directly follows an RMS_NORM node in the
    ordered node list (nodes[i] RMS_NORM, nodes[i+1] MUL, RMS_NORM in MUL.src)
  - a consumer is a MUL_MAT whose src1 resolves through zero-offset contiguous
    VIEW/RESHAPE nodes to that MUL
  - eligibility: producer F32, 2D matrix, ne0 % 32 == 0, nrows > 8,
    src0 quantized in the #35006 list
Structural results never imply observed dispatch or a measured gain.
"""

from __future__ import annotations

import argparse
import json
import sys

MMVQ_MAX_BATCH_SIZE = 8
QK8_1 = 32
QK8_1_MMQ = 32

# Types the #35006 diff accepts for src0.
QUANT_SRC0_TYPES = {
    "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0",
    "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
}

VIEW_OPS = {"VIEW", "RESHAPE"}


def _type_name(value):
    if isinstance(value, int):
        # ggml type ids for the common dense weights (GGUF enum).
        return {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 8: "Q8_0", 12: "Q4_K",
                13: "Q5_K", 14: "Q6_K", 30: "BF16"}.get(value, str(value))
    return value


class FixtureError(Exception):
    pass


def _node_map(fixture):
    nodes = fixture.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        raise FixtureError("fixture needs a non-empty ordered nodes list")
    by_id = {}
    for n in nodes:
        if not isinstance(n, dict) or "id" not in n:
            raise FixtureError("node missing id")
        nid = n["id"]
        if nid in by_id:
            raise FixtureError(f"duplicate node id {nid}")
        by_id[nid] = n
    return by_id


def _external(fixture, ref):
    ext = fixture.get("external") or {}
    if ref not in ext:
        return None
    return ext[ref]


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_shape(v):
    return isinstance(v, list) and len(v) >= 1 and all(_is_int(x) for x in v)


def _resolve_views(fixture, by_id, start_ref):
    """Follow VIEW/RESHAPE nodes from start_ref to the base tensor.

    Strict view metadata: an explicit integer zero offset, an explicit boolean
    True contiguous flag, a string storage id shared by the chain (and by the
    base when the base declares one), type F32, a shape matching the base, and
    source edges consistent with view_src.

    Returns (base_node_or_None, chain, status, reason).
    status: "ok" | "unknown" | "reject"
    """
    chain = []
    cur = start_ref
    seen = set()
    chain_storage = None
    chain_shape = None
    while True:
        if isinstance(cur, str) and cur.startswith("ext:"):
            return None, chain, "reject", "external_view_src"
        if cur not in by_id:
            return None, chain, "reject", "missing_src"
        node = by_id[cur]
        op = node.get("op")
        if op not in VIEW_OPS:
            return node, chain, "ok", None
        chain.append(cur)
        if cur in seen:
            return None, chain, "reject", "view_cycle"
        seen.add(cur)
        # explicit integer zero offset
        if "view_offs" not in node or node["view_offs"] is None:
            return None, chain, "unknown", "unknown_view_offset"
        if not _is_int(node["view_offs"]):
            return None, chain, "unknown", "invalid_view_offset"
        if node["view_offs"] != 0:
            return None, chain, "unknown", "nonzero_view_offset"
        # explicit boolean True contiguous
        if "contiguous" not in node or node["contiguous"] is None:
            return None, chain, "unknown", "unknown_contiguity"
        if not isinstance(node["contiguous"], bool):
            return None, chain, "unknown", "invalid_contiguity"
        if node["contiguous"] is not True:
            return None, chain, "unknown", "noncontiguous_view"
        # type must be F32
        if "type" not in node or node["type"] is None:
            return None, chain, "unknown", "unknown_view_type"
        if _type_name(node["type"]) != "F32":
            return None, chain, "reject", "view_not_f32"
        # shape must be a well-formed shape
        if "shape" not in node or node["shape"] is None:
            return None, chain, "unknown", "unknown_view_shape"
        if not _is_shape(node["shape"]):
            return None, chain, "unknown", "invalid_view_shape"
        # storage must be a string and consistent across the chain
        if "storage" not in node or node["storage"] is None:
            return None, chain, "unknown", "unknown_view_storage"
        if not isinstance(node["storage"], str):
            return None, chain, "unknown", "invalid_view_storage"
        if chain_storage is None:
            chain_storage = node["storage"]
            chain_shape = tuple(node["shape"])
        else:
            if node["storage"] != chain_storage:
                return None, chain, "reject", "view_storage_mismatch"
            if tuple(node["shape"]) != chain_shape:
                return None, chain, "reject", "view_shape_mismatch"
        # source edge consistency: src[0] must be the viewed tensor and
        # view_src (when present) must equal src[0].
        srcs = node.get("src") or []
        if not srcs:
            return None, chain, "reject", "view_missing_src"
        direct = srcs[0]
        base = node.get("view_src")
        if base is not None and base != direct:
            return None, chain, "reject", "view_edge_mismatch"
        if base is None:
            base = direct
        cur = base


def _producers(fixture, by_id):
    """Return {mul_id: (norm_id, mul_node)} for adjacent RMS_NORM -> MUL."""
    nodes = fixture["nodes"]
    producers = {}
    for i in range(len(nodes) - 1):
        r = nodes[i]
        m = nodes[i + 1]
        if r.get("op") != "RMS_NORM" or m.get("op") != "MUL":
            continue
        if r["id"] in (m.get("src") or []):
            producers[m["id"]] = r["id"]
    return producers


def _evaluate_mul_mat(fixture, by_id, producers, c):
    """Classify one MUL_MAT node. Returns a candidate dict or None."""
    srcs = c.get("src") or []
    if len(srcs) < 2:
        return None
    src0_ref, src1_ref = srcs[0], srcs[1]
    base, chain, status, reason = _resolve_views(fixture, by_id, src1_ref)
    if status != "ok":
        # If the chain reaches a producer only through an unknown view, report
        # unknown; otherwise this is a rejection of an arithmetic chain.
        if status == "unknown":
            return {"node": c["id"], "status": "unknown", "reason": reason,
                    "chain": chain}
        # resolve failure: an intervening arithmetic node or missing edge
        return {"node": c["id"], "status": "reject",
                "reason": reason or "unresolved_src1", "chain": chain}
    if base is None or base["id"] not in producers:
        # The chain resolved to a non-producer. Distinguish the reject reasons
        # the design names: intervening arithmetic after P, a MUL whose RMS_NORM
        # is not adjacent (G moved between R/P), or a MUL whose R edge is wrong.
        if base is not None and base.get("op") == "MUL":
            srcs_of_base = base.get("src") or []
            # does the MUL take an RMS_NORM as a source at all?
            rms_src = [s for s in srcs_of_base if s in by_id
                       and by_id[s].get("op") == "RMS_NORM"]
            if not rms_src:
                return {"node": c["id"], "status": "reject",
                        "reason": "wrong_r_edge", "chain": chain}
            rms_id = rms_src[0]
            nodes = fixture["nodes"]
            pos = {n["id"]: k for k, n in enumerate(nodes)}
            if pos.get(base["id"]) != pos.get(rms_id, -99) + 1:
                return {"node": c["id"], "status": "reject",
                        "reason": "producer_not_adjacent", "chain": chain}
            return {"node": c["id"], "status": "reject",
                    "reason": "wrong_r_edge", "chain": chain}
        if base is not None and base.get("op") not in ("RMS_NORM", "MUL"):
            return {"node": c["id"], "status": "reject",
                    "reason": "intervening_arithmetic", "chain": chain}
        return None

    producer = base
    norm_id = producers[producer["id"]]
    # producer checks
    if _type_name(producer.get("type")) != "F32":
        return {"node": c["id"], "status": "reject", "reason": "producer_not_f32",
                "producer": producer["id"], "norm": norm_id, "chain": chain}
    shape = producer.get("shape") or []
    if len(shape) != 2 or not _is_shape(shape):
        return {"node": c["id"], "status": "reject", "reason": "producer_not_matrix",
                "producer": producer["id"], "norm": norm_id, "chain": chain}
    ne0, nrows = shape[0], shape[1]
    if ne0 % QK8_1_MMQ != 0:
        return {"node": c["id"], "status": "reject", "reason": "ne0_not_aligned",
                "producer": producer["id"], "norm": norm_id, "chain": chain}
    if nrows <= MMVQ_MAX_BATCH_SIZE:
        return {"node": c["id"], "status": "reject", "reason": "batch_too_small",
                "producer": producer["id"], "norm": norm_id, "chain": chain}
    # the view chain must carry the same shape as the producer
    for vid in chain:
        vshape = by_id[vid].get("shape")
        if list(vshape) != list(shape):
            return {"node": c["id"], "status": "reject",
                    "reason": "view_shape_mismatch",
                    "producer": producer["id"], "norm": norm_id, "chain": chain}
        vst = by_id[vid].get("storage")
        # the base declares storage? then it must match too
        if producer.get("storage") is not None and vst != producer["storage"]:
            return {"node": c["id"], "status": "reject",
                    "reason": "view_storage_mismatch",
                    "producer": producer["id"], "norm": norm_id, "chain": chain}
    # src0 (W) metadata and dimensions
    if isinstance(src0_ref, str) and src0_ref.startswith("ext:"):
        w = _external(fixture, src0_ref[4:])
        if w is None or "type" not in w:
            return {"node": c["id"], "status": "unknown", "reason": "missing_src0_metadata",
                    "producer": producer["id"], "norm": norm_id, "chain": chain}
        wtype = _type_name(w["type"])
        wshape = w.get("shape")
    else:
        wnode = by_id.get(src0_ref)
        if wnode is None or "type" not in wnode:
            return {"node": c["id"], "status": "unknown", "reason": "missing_src0_metadata",
                    "producer": producer["id"], "norm": norm_id, "chain": chain}
        wtype = _type_name(wnode["type"])
        wshape = wnode.get("shape")
    if wtype not in QUANT_SRC0_TYPES:
        return {"node": c["id"], "status": "reject", "reason": "src0_type_unsupported",
                "producer": producer["id"], "norm": norm_id, "chain": chain}
    # W dimensions: W.shape[0] must equal producer ne0 (2048)
    if wshape is None or not _is_shape(wshape) or len(wshape) != 2:
        return {"node": c["id"], "status": "unknown", "reason": "missing_src0_shape",
                "producer": producer["id"], "norm": norm_id, "chain": chain}
    if wshape[0] != ne0:
        return {"node": c["id"], "status": "reject", "reason": "src0_shape_mismatch",
                "producer": producer["id"], "norm": norm_id, "chain": chain}
    # C dimensions: C.shape == [W.shape[1], nrows]
    cshape = c.get("shape")
    if cshape is None or not _is_shape(cshape) or len(cshape) != 2:
        return {"node": c["id"], "status": "unknown", "reason": "missing_mul_mat_shape",
                "producer": producer["id"], "norm": norm_id, "chain": chain}
    if cshape[0] != wshape[1] or cshape[1] != nrows:
        return {"node": c["id"], "status": "reject", "reason": "mul_mat_shape_mismatch",
                "producer": producer["id"], "norm": norm_id, "chain": chain}
    return {"node": c["id"], "status": "structural_candidate", "reason": None,
            "producer": producer["id"], "norm": norm_id, "chain": chain,
            "nrows": nrows, "ne0": ne0, "src0_type": wtype}


def evaluate(fixture):
    """Evaluate a synthetic layout fixture.

    Returns a dict with the per-candidate structural result and the separate
    dispatch join. It never reports an observed gain.
    """
    if fixture.get("schema") != "q4-prefill-layout-v1":
        raise FixtureError("unsupported fixture schema")
    if fixture.get("synthetic") is not True:
        raise FixtureError("fixture must be marked synthetic: true")
    by_id = _node_map(fixture)
    producers = _producers(fixture, by_id)

    candidates = []
    for n in fixture["nodes"]:
        if n.get("op") == "MUL_MAT":
            res = _evaluate_mul_mat(fixture, by_id, producers, n)
            if res is not None:
                candidates.append(res)
        elif n.get("op") == "MUL_MAT_ID":
            # #35006 explicitly excludes routed expert MMQ
            candidates.append({"node": n["id"], "status": "reject",
                               "reason": "mul_mat_id_unsupported"})

    dispatch = _join_dispatch(fixture, candidates)
    scratch = _scratch_rows(fixture)
    verdicts = _verdicts(candidates, dispatch, scratch, fixture)
    return {
        "synthetic": True,
        "request": fixture.get("request"),
        "candidates": candidates,
        "dispatch": dispatch,
        "scratch": scratch,
        "verdicts": verdicts,
        "note": "synthetic layout only; structural match is not observed dispatch or gain",
    }


# Required context fields for both joins. A join key is complete only when every
# field is present and not None on BOTH the fixture request and the join row,
# and every field has the exact expected JSON type (bool is not an int here).
DISPATCH_CONTEXT_FIELDS = ("request", "phase", "ubatch", "split", "graph", "device")
SCRATCH_CONTEXT_FIELDS = ("request", "phase", "ubatch", "split", "graph", "device")

# Expected JSON types for the context fields and identifier fields. JSON has no
# int/float distinction for consumers, so we require exact Python types: bool is
# never accepted as an integer, and a float ID (e.g. 7.0) never matches 7.
CONTEXT_TYPES = {
    "request": str,
    "phase": str,
    "ubatch": int,
    "split": int,
    "graph": int,
    "device": int,
    "node": int,
    "writer": int,
    "reader": int,
}


def _typed(value, expected):
    """True when value is exactly the expected JSON type (bool excluded for int)."""
    if expected is int:
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, expected)


def _context_key(obj, fields):
    """Return the typed context tuple, or None when any field is missing/None
    or has the wrong JSON type."""
    if not isinstance(obj, dict):
        return None
    vals = []
    for f in fields:
        if f not in obj or obj[f] is None:
            return None
        if f in CONTEXT_TYPES and not _typed(obj[f], CONTEXT_TYPES[f]):
            return None
        vals.append(obj[f])
    return tuple(vals)


def _req_context(req):
    """Request context as a tuple; None if the fixture request is incomplete."""
    # the fixture request uses "id" for the request name
    if not isinstance(req, dict):
        return None
    if "id" not in req or req["id"] is None:
        return None
    if not _typed(req["id"], str):
        return None
    merged = {"request": req["id"]}
    for k in DISPATCH_CONTEXT_FIELDS:
        if k == "request":
            continue
        merged[k] = req.get(k)
    return _context_key(merged, DISPATCH_CONTEXT_FIELDS)


def _canon(value):
    """Hashable, type-tagged canonical form for a JSON value, or raise ValueError.

    Handles unhashable JSON containers (lists, dicts) safely. Two values compare
    equal only when their JSON type and content both match (bool != int,
    int != float).
    """
    if value is None:
        return ("none",)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        return ("float", value)
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, (list, tuple)):
        return ("list", tuple(_canon(v) for v in value))
    if isinstance(value, dict):
        items = []
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError("non-string key")
            items.append((k, _canon(v)))
        items.sort(key=lambda kv: kv[0])
        return ("dict", tuple(items))
    raise ValueError("unsupported value type")


def _canon_or_none(value):
    try:
        return _canon(value)
    except ValueError:
        return None


def _join_dispatch(fixture, candidates):
    """Join candidates to dispatch rows on a complete, typed context key.

    Returns {"candidates": [{"node": N, "state": ..., "reason": ...}], ...}
    with no tuple dict keys so the result is JSON-serializable.
    """
    req = fixture.get("request") or {}
    rows = fixture.get("dispatch") or []
    out = []
    req_ctx = _req_context(req)

    # index rows by their canonical full key; keep all rows per key to detect
    # conflicts. Unhashable / malformed rows are counted and ignored.
    by_key = {}
    incomplete_rows = 0
    for row in rows:
        if not isinstance(row, dict):
            incomplete_rows += 1
            continue
        ctx = _context_key(row, DISPATCH_CONTEXT_FIELDS)
        node = row.get("node")
        if (ctx is None or node is None or not _typed(node, int)
                or "dispatch" not in row or row["dispatch"] is None):
            incomplete_rows += 1
            continue
        key = tuple(_canon(v) for v in (ctx + (node,)))
        val = _canon_or_none(row["dispatch"])
        if val is None:
            incomplete_rows += 1
            continue
        by_key.setdefault(key, []).append(val)

    for cand in candidates:
        node = cand["node"]
        entry = {"node": node, "state": "unknown", "reason": None}
        if req_ctx is None:
            entry["reason"] = "incomplete_request_context"
            out.append(entry)
            continue
        if not _typed(node, int):
            entry["reason"] = "invalid_node_id"
            out.append(entry)
            continue
        key = tuple(_canon(v) for v in (req_ctx + (node,)))
        values = by_key.get(key)
        if not values:
            # any row for this node with a different/incomplete context -> unknown
            if any(isinstance(r, dict) and r.get("node") == node for r in rows):
                entry["reason"] = "context_mismatch_or_incomplete"
            else:
                entry["reason"] = "absent"
            out.append(entry)
            continue
        uniq = set(values)
        if len(uniq) > 1:
            entry["state"] = "unknown"
            entry["reason"] = "conflicting_duplicate"
            out.append(entry)
            continue
        val = values[0]
        if val == ("str", "dense_mmq"):
            entry["state"] = "match"
        elif val == ("str", "mmvq"):
            entry["state"] = "mismatch"
        else:
            entry["state"] = "unknown"
            entry["reason"] = "unrecognized_dispatch_value"
        out.append(entry)
    return {"candidates": out, "incomplete_rows": incomplete_rows}


def _scratch_rows(fixture):
    """Return the scratch rows as a list (JSON-serializable), not a dict."""
    rows = fixture.get("scratch") or []
    return [r for r in rows if isinstance(r, dict)]


def _scratch_link_for(req_ctx, rows, producer, reader):
    """Resolve a packed scratch link for (producer, reader).

    Requires the full request context to match with exact JSON types, an explicit
    `packed is True` (strict boolean; not omitted, not 1, not a string) and
    `format == "q8_1_mmq"` on EVERY matched row. Conflicting duplicates make the
    link ambiguous -> not linked. Comparison is type-strict and order-independent.
    """
    if req_ctx is None:
        return False, "incomplete_request_context"
    if not _typed(producer, int) or not _typed(reader, int):
        return False, "invalid_identifier_type"
    key = tuple(_canon(v) for v in (req_ctx + (producer, reader)))
    matches = []
    for row in rows:
        ctx = _context_key(row, SCRATCH_CONTEXT_FIELDS)
        if ctx is None:
            continue
        writer = row.get("writer")
        rd = row.get("reader")
        if not _typed(writer, int) or not _typed(rd, int):
            continue
        rkey = tuple(_canon(v) for v in (ctx + (writer, rd)))
        if rkey != key:
            continue
        matches.append(row)
    if not matches:
        return False, "absent"
    # Every matched row must carry the strict signature. Compare the full
    # type-tagged signature (format, packed) across all rows; order-independent.
    sigs = set()
    for m in matches:
        f = _canon_or_none(m.get("format"))
        p = _canon_or_none(m.get("packed"))
        if f is None or p is None:
            return False, "invalid_scratch_field"
        sigs.add((f, p))
    if len(sigs) > 1:
        return False, "conflicting_duplicate"
    (sig,) = sigs
    if sig[1] != ("bool", True):
        return False, "packed_not_explicit_true"
    if sig[0] != ("str", "q8_1_mmq"):
        return False, "format_not_q8_1_mmq"
    return True, None


def _verdicts(candidates, dispatch, scratch, fixture=None):
    req = (fixture or {}).get("request") or {}
    req_ctx = _req_context(req)
    scratch_rows = _scratch_rows(fixture or {})
    disp_by_node = {e["node"]: e for e in dispatch["candidates"]}
    verdicts = []
    for cand in candidates:
        node = cand["node"]
        d_entry = disp_by_node.get(node, {"node": node, "state": "unknown",
                                          "reason": "absent"})
        d = d_entry.get("state", "unknown")
        struct = cand["status"]
        if struct == "reject":
            verdicts.append({"node": node, "verdict": "reject",
                             "reason": cand.get("reason")})
            continue
        if struct == "unknown":
            verdicts.append({"node": node, "verdict": "unknown",
                             "reason": cand.get("reason")})
            continue
        # structural_candidate
        linked, link_reason = _scratch_link_for(
            req_ctx, scratch_rows, cand.get("producer"), node)
        if d == "match" and linked:
            verdicts.append({"node": node, "verdict": "confirmed_reuse",
                             "structural": struct, "dispatch": d})
        elif d == "match":
            verdicts.append({"node": node, "verdict": "dispatch_match_only",
                             "structural": struct, "dispatch": d,
                             "scratch_reason": link_reason})
        elif d == "mismatch":
            verdicts.append({"node": node, "verdict": "dispatch_mismatch",
                             "structural": struct, "dispatch": d})
        else:
            verdicts.append({"node": node, "verdict": "structural_only",
                             "structural": struct, "dispatch": d,
                             "dispatch_reason": d_entry.get("reason")})
    return verdicts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("fixture", nargs="?", help="path to a synthetic fixture JSON")
    ap.add_argument("--selftest", action="store_true", help="run built-in fixtures")
    args = ap.parse_args(argv)
    if args.selftest:
        from test_prefill_fixture import run_selftest
        return run_selftest()
    if not args.fixture:
        ap.error("fixture path required unless --selftest")
    with open(args.fixture, encoding="utf-8") as f:
        fixture = json.load(f)
    print(json.dumps(evaluate(fixture), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
