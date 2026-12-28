"""Offline summary of prefill MMQ tile/fixup host records.

Reads ONE process's stderr stream (file or stdin) that carries both the
`q4-row` host-attempt records and the `q4-dense` selection records, parses
them with the perf parsers `read_row_trace` and `read_dense_trace`
(perf checkout, commit 02a6ead), joins them, and reports counts of direct
dense MMQ tile/grid/fixup decisions for prefill only.

The parsers default to siblings of this file (`read_row_trace.py`,
`read_dense_trace.py`). Override with `--perf-scripts DIR` or the
`Q4_PERF_SCRIPTS` environment variable (a relative path is fine).

Host-side launch decisions only: no timing, no GPU-completion inference.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_PERF_SCRIPTS = HERE

MODES = ("direct", "capture", "replay")


def load_parsers(perf_scripts=None):
    perf_scripts = perf_scripts or os.environ.get("Q4_PERF_SCRIPTS") or DEFAULT_PERF_SCRIPTS
    path = Path(perf_scripts)
    if not path.is_absolute():
        path = HERE / path
    sys.path.insert(0, str(path))
    import read_dense_trace
    import read_row_trace
    return read_row_trace, read_dense_trace


def _new_dist():
    return {
        "tiles": {},
        "fixup": {True: 0, False: 0},
        "stream_k": {True: 0, False: 0},
        "check": {True: 0, False: 0},
        "grids": {},
        "blocks": {},
        "fixup_grids": {},
        "fixup_blocks": {},
    }


def _bump(table, key):
    table[key] = table.get(key, 0) + 1


def summarize(lines, read_row_trace, read_dense_trace):
    """Return a JSON-serialisable summary dict for one input stream."""
    attempts = read_row_trace.parse(lines)
    groups = read_dense_trace.parse(lines)

    by_submission = {}
    for a in attempts:
        by_submission[a["submission"]] = a

    row_outcomes = {"host_ok": 0, "host_nonzero": 0, "unresolved": 0}
    for a in attempts:
        row_outcomes[a["outcome"]] = row_outcomes.get(a["outcome"], 0) + 1

    inv_by_mode = {m: 0 for m in MODES}
    excluded = {
        "replay": 0,
        "unknown_provenance": 0,
        "nonzero_host_return": 0,
        "unresolved_attempt": 0,
        "mismatched_ubatch_row": 0,
        "unmatched_submission": 0,
        "non_prefill_phase": 0,
        "split_path_node": 0,
        "legacy_no_tile_node": 0,
        "non_mmq_path_node": 0,
    }
    counted = {
        "direct": {"invocations": 0, "matched_prefill_invocations": 0, "nodes": 0},
        "capture": {"invocations": 0, "matched_prefill_invocations": 0, "nodes": 0},
    }
    distributions = {"direct": _new_dist(), "capture": _new_dist()}
    split_views = {}

    for g in groups:
        mode = g["mode"]
        inv_by_mode[mode] = inv_by_mode.get(mode, 0) + 1

        if mode == "replay":
            excluded["replay"] += 1
            continue

        if (g["submission"] == "unknown" or g["ubatch"] == "unknown"
                or g["request"] == "unknown" or g["phase"] == "unknown"):
            excluded["unknown_provenance"] += 1
            continue

        a = by_submission.get(g["submission"])
        if a is None:
            excluded["unmatched_submission"] += 1
            continue
        if a["outcome"] == "host_nonzero":
            excluded["nonzero_host_return"] += 1
            continue
        if a["outcome"] != "host_ok":
            excluded["unresolved_attempt"] += 1
            continue

        row = None
        for r in a["rows"]:
            if r["ubatch"] == g["ubatch"]:
                row = r
                break
        if (row is None or row["request"] != g["request"]
                or row["phase"] != g["phase"]):
            excluded["mismatched_ubatch_row"] += 1
            continue

        if g["phase"] != "prefill":
            excluded["non_prefill_phase"] += 1
            continue

        _bump(split_views, g["view"])
        mode_counted = counted[mode]
        mode_counted["matched_prefill_invocations"] += 1
        dist = distributions[mode]
        before = mode_counted["nodes"]
        for n in g["nodes"]:
            path = n["path"]
            if path == "mmq":
                if "launch" not in n:
                    excluded["legacy_no_tile_node"] += 1
                    continue
                d = n["launch"]
                mode_counted["nodes"] += 1
                _bump(dist["tiles"], f"{d['tile'][0]},{d['tile'][1]}")
                dist["fixup"][d["fixup"]] = dist["fixup"].get(d["fixup"], 0) + 1
                dist["stream_k"][d["stream_k"]] = dist["stream_k"].get(d["stream_k"], 0) + 1
                dist["check"][d["check"]] = dist["check"].get(d["check"], 0) + 1
                _bump(dist["grids"], ",".join(map(str, d["grid"])))
                _bump(dist["blocks"], ",".join(map(str, d["block"])))
                if d["fixup"]:
                    _bump(dist["fixup_grids"], ",".join(map(str, d["fixup_grid"])))
                    _bump(dist["fixup_blocks"], ",".join(map(str, d["fixup_block"])))
            elif path in ("split_mmq", "split_mmvq"):
                excluded["split_path_node"] += 1
            else:
                excluded["non_mmq_path_node"] += 1
        # Per-invocation node delta: a view that contributes zero counted nodes
        # (empty, or excluded-only) is not an invocation.
        if mode_counted["nodes"] > before:
            mode_counted["invocations"] += 1

    def serialise_dist(d):
        return {
            "tiles": dict(sorted(d["tiles"].items())),
            "fixup": {str(k): v for k, v in d["fixup"].items()},
            "stream_k": {str(k): v for k, v in d["stream_k"].items()},
            "check": {str(k): v for k, v in d["check"].items()},
            "grids": dict(sorted(d["grids"].items())),
            "blocks": dict(sorted(d["blocks"].items())),
            "fixup_grids": dict(sorted(d["fixup_grids"].items())),
            "fixup_blocks": dict(sorted(d["fixup_blocks"].items())),
        }

    return {
        "input_stream": "one process stderr stream",
        "row_attempts": len(attempts),
        "row_outcomes": row_outcomes,
        "dense_invocations": len(groups),
        "dense_by_mode": inv_by_mode,
        "excluded": excluded,
        "counted_prefill_mmq": counted,
        "distributions": {m: serialise_dist(distributions[m]) for m in ("direct", "capture")},
        "matched_prefill_views": dict(sorted(split_views.items())),
        "note": "host launch decisions only; no timing, no GPU completion",
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stream", nargs="?", help="log file; stdin if omitted")
    ap.add_argument("--perf-scripts", default=None,
                    help="directory with read_row_trace.py/read_dense_trace.py "
                         "(default: siblings of this file, or Q4_PERF_SCRIPTS)")
    args = ap.parse_args(argv)
    read_row_trace, read_dense_trace = load_parsers(args.perf_scripts)
    if args.stream:
        lines = Path(args.stream).read_text().splitlines(keepends=True)
    else:
        lines = sys.stdin.readlines()
    try:
        print(json.dumps(summarize(lines, read_row_trace, read_dense_trace), indent=2))
    except ValueError as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
