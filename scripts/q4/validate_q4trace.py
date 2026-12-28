#!/usr/bin/env python3
"""Offline validator for Q4TRACE server trace output (ordinary single-slot only).

Reads a captured stderr file containing Q4TRACE lines emitted by
common/q4-trace.cpp and validates it against the ordinary single-slot,
speculation-off assumptions. Reports CHUNKS ONLY. It never infers logical
steps from chunk counts, because the trace has no logical step id.

Trace formats (common/q4-trace.cpp):
  Q4TRACE init trace=1 ckpt_trace=1
  Q4TRACE graph phase=<prompt|decode> n_tokens=<N> n_rs_seq=<N>
          recompute=<0|1> ret=<N> wall_us=<N>
          target_graphs=<c> decode_graphs=<c> recompute_graphs=<c>
          draft_calls=<c> draft_tokens=<c>
          update_tgt=<c> update_bytes=<c> load_tgt=<c> load_bytes=<c>
  Q4TRACE summary where=<name> target_graphs=<c> decode_graphs=<c>
          recompute_graphs=<c> draft_calls=<c> draft_tokens=<c>
          update_tgt=<c> update_bytes=<c> load_tgt=<c> load_bytes=<c>

Scope:
  - ordinary single-slot only, speculation off
  - one init line required
  - bound each request including warmup by a summary where=final_response
  - cross-check ordered launches/results; reject orphan or trailing graphs
  - verify global target +1 per graph, decode +1 iff phase=decode
  - exact summary totals, zero draft/recompute/errors
  - prompt chunks (including 1-token tails) must precede decode and sum to
    prompt_n for uncached requests
  - each decode chunk n_tokens must be 1 for ordinary; count predicted_n - 1
  - zero-step ratio is undefined, not zero

Exit codes: 0 clean, 1 issues found, 2 fail-closed (unparseable input).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

INIT_RE = re.compile(r"^Q4TRACE init trace=1 ckpt_trace=(\d+)$")
GRAPH_RE = re.compile(
    r"^Q4TRACE graph phase=(prompt|decode) n_tokens=(\d+) n_rs_seq=(\d+) "
    r"recompute=(\d+) ret=(-?\d+) wall_us=(-?\d+) "
    r"target_graphs=(\d+) decode_graphs=(\d+) recompute_graphs=(\d+) "
    r"draft_calls=(\d+) draft_tokens=(\d+) "
    r"update_tgt=(\d+) update_bytes=(\d+) load_tgt=(\d+) load_bytes=(\d+)$"
)
SUMMARY_RE = re.compile(
    r"^Q4TRACE summary where=(\S+) "
    r"target_graphs=(\d+) decode_graphs=(\d+) recompute_graphs=(\d+) "
    r"draft_calls=(\d+) draft_tokens=(\d+) "
    r"update_tgt=(\d+) update_bytes=(\d+) load_tgt=(\d+) load_bytes=(\d+)$"
)
LAUNCH_RE = re.compile(r"launch_slot_: id\s+\d+ \| task (-?\d+) \| processing task")
TASK_LINE_RE = re.compile(r"slot \w+: id\s+\d+ \| task (-?\d+) \|")
# per-task prompt token count from the server log
NEW_PROMPT_RE = re.compile(r"\| task (-?\d+) \| new prompt, .*task\.n_tokens = (\d+)")
CACHED_RE = re.compile(r"\| task (-?\d+) \| cached n_tokens = (\d+),")


class FailClosed(Exception):
    """Input cannot be validated at all."""


def parse_trace(text: str):
    """Parse Q4TRACE lines. Returns (init, graphs, summaries) or raises FailClosed."""
    init = None
    graphs = []
    summaries = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line.startswith("Q4TRACE "):
            continue
        m = INIT_RE.match(line)
        if m:
            if init is not None:
                raise FailClosed(f"line {lineno}: duplicate init line")
            init = {"ckpt_trace": int(m.group(1)), "line": lineno}
            continue
        m = GRAPH_RE.match(line)
        if m:
            graphs.append({
                "phase": m.group(1),
                "n_tokens": int(m.group(2)),
                "n_rs_seq": int(m.group(3)),
                "recompute": int(m.group(4)),
                "ret": int(m.group(5)),
                "wall_us": int(m.group(6)),
                "target_graphs": int(m.group(7)),
                "decode_graphs": int(m.group(8)),
                "recompute_graphs": int(m.group(9)),
                "draft_calls": int(m.group(10)),
                "draft_tokens": int(m.group(11)),
                "update_tgt": int(m.group(12)),
                "update_bytes": int(m.group(13)),
                "load_tgt": int(m.group(14)),
                "load_bytes": int(m.group(15)),
                "line": lineno,
            })
            continue
        m = SUMMARY_RE.match(line)
        if m:
            summaries.append({
                "where": m.group(1),
                "target_graphs": int(m.group(2)),
                "decode_graphs": int(m.group(3)),
                "recompute_graphs": int(m.group(4)),
                "draft_calls": int(m.group(5)),
                "draft_tokens": int(m.group(6)),
                "update_tgt": int(m.group(7)),
                "update_bytes": int(m.group(8)),
                "load_tgt": int(m.group(9)),
                "load_bytes": int(m.group(10)),
                "line": lineno,
            })
            continue
        raise FailClosed(f"line {lineno}: unrecognised Q4TRACE line: {line[:100]}")
    return init, graphs, summaries


def parse_server_log(text: str):
    """Extract ordered launches and per-task prompt sizes from the server log."""
    launches = []
    prompt_n = {}
    cached = {}
    for raw in text.splitlines():
        m = LAUNCH_RE.search(raw)
        if m:
            launches.append(int(m.group(1)))
            continue
        m = NEW_PROMPT_RE.search(raw)
        if m:
            prompt_n[int(m.group(1))] = int(m.group(2))
            continue
        m = CACHED_RE.search(raw)
        if m:
            cached[int(m.group(1))] = int(m.group(2))
    return launches, prompt_n, cached


def validate(trace_text: str, server_log: str | None = None,
             results: list | None = None, warmup: dict | None = None,
             require_single_slot: bool = True):
    """Validate the trace. Returns a report dict. Raises FailClosed on bad input.

    warmup and results are the runner's separate timing records; they are matched
    to the final_response summaries in order (warmup first, then results).
    """
    init, graphs, summaries = parse_trace(trace_text)
    issues: list[str] = []

    if init is None:
        issues.append("missing init line")
    else:
        # common/q4-trace.cpp:36-43 sets g_ckpt = g_trace || env(...), so
        # trace=1 implies ckpt_trace=1 in this build even with no checkpoint
        # events. trace=1 ckpt_trace=0 is therefore impossible here: reject it.
        if init["ckpt_trace"] != 1:
            issues.append(
                f"init has ckpt_trace={init['ckpt_trace']}, expected 1 for "
                f"trace=1 in this build (q4-trace.cpp:38); any other value "
                f"including 0 is invalid")
        # init is lazy: it can follow the task launch, but must precede the
        # first graph line.
        if graphs and init["line"] > graphs[0]["line"]:
            issues.append("init line appears after the first graph line")

    if not graphs:
        issues.append("no graph lines at all")

    # counter monotonicity and +1 per graph
    prev_target = 0
    prev_decode = 0
    prev_recompute = 0
    for i, g in enumerate(graphs):
        if g["target_graphs"] != prev_target + 1:
            issues.append(
                f"graph {i} (line {g['line']}): target_graphs {g['target_graphs']} "
                f"!= {prev_target + 1} (gap or duplicate)")
        want_decode = prev_decode + (1 if g["phase"] == "decode" else 0)
        if g["decode_graphs"] != want_decode:
            issues.append(
                f"graph {i} (line {g['line']}): decode_graphs {g['decode_graphs']} "
                f"!= {want_decode} for phase={g['phase']}")
        want_recompute = prev_recompute + (1 if g["recompute"] else 0)
        if g["recompute_graphs"] != want_recompute:
            issues.append(
                f"graph {i} (line {g['line']}): recompute_graphs "
                f"{g['recompute_graphs']} != {want_recompute}")
        if g["ret"] != 0:
            issues.append(f"graph {i} (line {g['line']}): ret={g['ret']} (error)")
        if g["recompute"]:
            issues.append(f"graph {i} (line {g['line']}): recompute=1")
        prev_target = g["target_graphs"]
        prev_decode = g["decode_graphs"]
        prev_recompute = g["recompute_graphs"]

    # draft telemetry must be zero for speculation-off
    for i, g in enumerate(graphs):
        if g["draft_calls"] or g["draft_tokens"]:
            issues.append(
                f"graph {i} (line {g['line']}): draft_calls={g['draft_calls']} "
                f"draft_tokens={g['draft_tokens']} (speculation off expected 0)")

    # ---- per-response validation -------------------------------------
    # Every request is bounded by its own summary where=final_response.
    # Each cumulative boundary must be exact for the graphs seen so far.
    final_summaries = [s for s in summaries if s["where"] == "final_response"]
    if not summaries:
        issues.append("no summary lines at all")
    if not final_summaries:
        issues.append("no summary where=final_response")

    per_response = []
    prev_sum_line = 0
    prev_t = prev_d = prev_r = 0
    for si, sm in enumerate(final_summaries):
        block = [g for g in graphs if prev_sum_line < g["line"] < sm["line"]]
        n_t = len(block)
        n_d = sum(1 for g in block if g["phase"] == "decode")
        n_r = sum(1 for g in block if g["recompute"])
        # cumulative boundary exactness
        if sm["target_graphs"] != prev_t + n_t:
            issues.append(
                f"response {si} (line {sm['line']}): summary target_graphs "
                f"{sm['target_graphs']} != {prev_t} + {n_t} graphs in block")
        if sm["decode_graphs"] != prev_d + n_d:
            issues.append(
                f"response {si} (line {sm['line']}): summary decode_graphs "
                f"{sm['decode_graphs']} != {prev_d} + {n_d} decode chunks")
        if sm["recompute_graphs"] != prev_r + n_r:
            issues.append(
                f"response {si} (line {sm['line']}): summary recompute_graphs "
                f"{sm['recompute_graphs']} != {prev_r} + {n_r}")
        if sm["draft_calls"] or sm["draft_tokens"]:
            issues.append(f"response {si}: summary draft counters non-zero")
        if not block:
            issues.append(f"response {si} (line {sm['line']}): empty block (no graphs)")
        # phase order and ordinary decode shape within this response
        phases = [g["phase"] for g in block]
        if "decode" in phases:
            first_decode = phases.index("decode")
            if any(p == "prompt" for p in phases[first_decode:]):
                issues.append(f"response {si}: prompt chunk after decode started")
        for g in block:
            if g["phase"] == "decode" and g["n_tokens"] != 1:
                issues.append(
                    f"response {si} (line {g['line']}): ordinary decode chunk "
                    f"n_tokens={g['n_tokens']} != 1")
            if g["phase"] == "prompt" and g["n_tokens"] <= 0:
                issues.append(
                    f"response {si} (line {g['line']}): prompt chunk "
                    f"n_tokens={g['n_tokens']} <= 0 (zero-token prompt graph)")
        per_response.append({
            "response": si,
            "summary_line": sm["line"],
            "prompt_chunks": [g["n_tokens"] for g in block if g["phase"] == "prompt"],
            "prompt_chunk_sum": sum(g["n_tokens"] for g in block if g["phase"] == "prompt"),
            "decode_chunks": n_d,
            "target_graphs": sm["target_graphs"],
            "decode_graphs": sm["decode_graphs"],
        })
        prev_t, prev_d, prev_r = sm["target_graphs"], sm["decode_graphs"], sm["recompute_graphs"]
        prev_sum_line = sm["line"]

    # trailing graphs after the last final_response summary
    if final_summaries:
        trailing = [g for g in graphs if g["line"] > final_summaries[-1]["line"]]
        if trailing:
            issues.append(
                f"{len(trailing)} graph line(s) after the last final_response summary")

    # summaries not marked final_response are unexpected in this screen
    other = [s for s in summaries if s["where"] != "final_response"]
    if other:
        issues.append(
            f"{len(other)} summary line(s) with where != final_response")

    # per-response prompt_n and predicted_n-1 cross-checks against warmup/results.
    # Every final_response block needs exactly one ordered timing record
    # (warmup first, then results in order). Records are validated strictly:
    # typed positive integers, no missing fields, no empty records.
    timing_records = []
    if warmup is not None:
        timing_records.append(("warmup", warmup))
    if results is not None:
        for i, r in enumerate(results):
            timing_records.append((f"results[{i}]", r))
    if timing_records:
        if len(timing_records) != len(per_response):
            issues.append(
                f"{len(timing_records)} timing record(s) (warmup+results) != "
                f"{len(per_response)} final_response summaries; one ordered row "
                f"per response is required")
        for (label, rec), pr in zip(timing_records, per_response):
            if not isinstance(rec, dict) or not rec:
                issues.append(f"{label}: empty or non-object timing record")
                continue
            t = rec.get("timings")
            if not isinstance(t, dict) or not t:
                issues.append(f"{label}: missing timings object")
                continue
            pn = t.get("prompt_n")
            pred = t.get("predicted_n")
            cache = t.get("cache_n")
            ok = True
            # typed positive ints
            if not isinstance(pn, int) or isinstance(pn, bool) or pn < 1:
                issues.append(f"{label}: prompt_n must be a positive integer, got {pn!r}")
                ok = False
            if not isinstance(pred, int) or isinstance(pred, bool) or pred < 1:
                issues.append(f"{label}: predicted_n must be a positive integer, got {pred!r}")
                ok = False
            if not isinstance(cache, int) or isinstance(cache, bool) or cache < 0:
                issues.append(f"{label}: cache_n must be a non-negative integer, got {cache!r}")
                ok = False
            elif cache != 0:
                issues.append(
                    f"{label}: cache_n={cache}; this uncached fixture requires cache_n=0")
            if ok:
                if pr["prompt_chunk_sum"] != pn:
                    issues.append(
                        f"{label}: prompt chunks sum {pr['prompt_chunk_sum']} != "
                        f"prompt_n {pn}")
                if pr["decode_chunks"] != pred - 1:
                    issues.append(
                        f"{label}: decode chunks {pr['decode_chunks']} != "
                        f"predicted_n-1 {pred - 1}")
            pr["label"] = label
            pr["prompt_n"] = pn
            pr["predicted_n"] = pred
            pr["cache_n"] = cache

    # optional cross-check against the server log
    log_check = None
    if server_log is not None:
        launches, prompt_n, cached = parse_server_log(server_log)
        proc = [t for t in launches if t >= 0]
        if require_single_slot:
            slots = re.findall(r"launch_slot_: id\s+(\d+) \| task \d+ \| processing task", server_log)
            if any(int(slot) != 0 for slot in slots):
                issues.append("expected all launches on slot zero")
            if any(int(n) != 1 for n in re.findall(r"initializing slots, n_slots = (\d+)", server_log)):
                issues.append("server configured for multiple slots")
        if len(set(proc)) != len(proc):
            issues.append("duplicate processing task")
        for task, block in zip(proc, per_response):
            if task in prompt_n and prompt_n[task] != block["prompt_chunk_sum"]:
                issues.append(f"task {task}: server prompt length differs from trace")
        log_check = {
            "launches": len(launches),
            "processing_launches": len(proc),
            "prompt_tasks": len(prompt_n),
            "prompt_n_values": sorted(set(prompt_n.values())),
        }
        if len(proc) != len(final_summaries):
            issues.append(
                f"server log has {len(proc)} processing-task launch(es) but "
                f"{len(final_summaries)} final_response summaries")

    # chunk-level summary (chunks only; no logical-step inference)
    prompt_chunks = [g for g in graphs if g["phase"] == "prompt"]
    decode_chunks = [g for g in graphs if g["phase"] == "decode"]
    zero_step = len(decode_chunks) == 0
    report = {
        "valid": not issues,
        "issues": issues,
        "init": init,
        "chunks": {
            "prompt": len(prompt_chunks),
            "decode": len(decode_chunks),
            "total": len(graphs),
        },
        "decode_chunk_n_tokens": sorted({g["n_tokens"] for g in decode_chunks}),
        "summaries": len(summaries),
        "final_summaries": len(final_summaries),
        "responses": per_response,
        "log_check": log_check,
        "note": (
            "chunks only; trace has no logical step id, so a split step cannot be "
            "distinguished from two steps. ratio undefined when decode chunks = 0."
        ),
        "ratio_undefined": zero_step,
    }
    return report


def split_blocks(graphs, final_summaries):
    """Split graph lines into blocks ending at each final_response summary."""
    if not final_summaries:
        return [graphs] if graphs else []
    ends = [s["line"] for s in final_summaries]
    blocks = []
    prev = 0
    for end in ends:
        blocks.append([g for g in graphs if prev < g["line"] < end])
        prev = end
    tail = [g for g in graphs if g["line"] > ends[-1]]
    if tail:
        blocks.append(tail)
    return blocks


def synth_ordinary(decode_tokens=5, prompt_chunks=(256, 256, 58), extra="",
                   responses=1):
    """Build a synthetic ordinary single-slot trace + log.

    responses > 1 emits that many final_response blocks (e.g. warmup + measured).
    """
    lines = ["Q4TRACE init trace=1 ckpt_trace=1"]
    t = 0
    d = 0
    r = 0
    for _ in range(responses):
        for n in prompt_chunks:
            t += 1
            lines.append(
                f"Q4TRACE graph phase=prompt n_tokens={n} n_rs_seq=0 recompute=0 "
                f"ret=0 wall_us=100000 target_graphs={t} decode_graphs={d} "
                f"recompute_graphs={r} draft_calls=0 draft_tokens=0 update_tgt=0 "
                f"update_bytes=0 load_tgt=0 load_bytes=0")
        for _i in range(decode_tokens - 1):
            t += 1
            d += 1
            lines.append(
                f"Q4TRACE graph phase=decode n_tokens=1 n_rs_seq=0 recompute=0 "
                f"ret=0 wall_us=19000 target_graphs={t} decode_graphs={d} "
                f"recompute_graphs={r} draft_calls=0 draft_tokens=0 update_tgt=0 "
                f"update_bytes=0 load_tgt=0 load_bytes=0")
        lines.append(
            f"Q4TRACE summary where=final_response target_graphs={t} "
            f"decode_graphs={d} recompute_graphs={r} draft_calls=0 draft_tokens=0 "
            f"update_tgt=0 update_bytes=0 load_tgt=0 load_bytes=0")
    if extra:
        lines.append(extra)
    log_lines = []
    for i in range(responses):
        log_lines.append(
            f"slot launch_slot_: id  0 | task {i * 10} | processing task, is_child = 0")
        log_lines.append(
            f"slot update_slots: id  0 | task {i * 10} | new prompt, n_ctx_slot = 2048, "
            f"n_keep = 0, task.n_tokens = {sum(prompt_chunks)}")
    # sampler launches with task -1 must be ignored by the launch matcher
    log_lines.append("slot launch_slot_: id  0 | task -1 | sampler chain: logits -> top-k")
    log = "\n".join(log_lines) + "\n"
    return "\n".join(lines), log


def selftest() -> int:
    checks = []

    def check(name, cond):
        checks.append((name, bool(cond)))

    # 1. clean ordinary trace
    trace, log = synth_ordinary()
    rep = validate(trace, log)
    check("clean ordinary valid", rep["valid"])
    check("clean ordinary decode chunks", rep["chunks"]["decode"] == 4)
    check("clean ordinary prompt chunks", rep["chunks"]["prompt"] == 3)

    # 2. missing init
    rep = validate("\n".join(trace.splitlines()[1:]), log)
    check("missing init rejected", not rep["valid"] and any("init" in i for i in rep["issues"]))

    # 3. missing summary
    rep = validate("\n".join(trace.splitlines()[:-1]), log)
    check("missing summary rejected", not rep["valid"])

    # 4. counter gap
    lines = trace.splitlines()
    lines[2] = lines[2].replace("target_graphs=2", "target_graphs=3")
    rep = validate("\n".join(lines), log)
    check("counter gap rejected", not rep["valid"] and any("target_graphs" in i for i in rep["issues"]))

    # 5. ret error
    lines = trace.splitlines()
    lines[3] = lines[3].replace("ret=0", "ret=1")
    rep = validate("\n".join(lines), log)
    check("ret error rejected", not rep["valid"] and any("ret=1" in i for i in rep["issues"]))

    # 6. recompute
    lines = trace.splitlines()
    lines[3] = lines[3].replace("recompute=0", "recompute=1")
    rep = validate("\n".join(lines), log)
    check("recompute rejected", not rep["valid"] and any("recompute" in i for i in rep["issues"]))

    # 7. draft telemetry non-zero
    lines = trace.splitlines()
    lines[3] = lines[3].replace("draft_calls=0 draft_tokens=0", "draft_calls=2 draft_tokens=4")
    rep = validate("\n".join(lines), log)
    check("draft telemetry rejected", not rep["valid"] and any("draft" in i for i in rep["issues"]))

    # 8. prompt after decode
    lines = trace.splitlines()
    lines[5], lines[6] = lines[6], lines[5]
    rep = validate("\n".join(lines), log)
    check("prompt after decode rejected", not rep["valid"])

    # 9. decode chunk n_tokens != 1  (first decode line is index 4)
    lines = trace.splitlines()
    assert "phase=decode" in lines[4], lines[4][:60]
    lines[4] = lines[4].replace("n_tokens=1", "n_tokens=3")
    rep = validate("\n".join(lines), log)
    check("decode n_tokens>1 rejected", not rep["valid"] and any("n_tokens" in i for i in rep["issues"]))

    # 10. trailing graph after final summary
    lines = trace.splitlines()
    last_summary = lines[-1]
    trailing_graph = lines[-2].replace("target_graphs=7", "target_graphs=8")
    lines.append(trailing_graph)
    rep = validate("\n".join(lines), log)
    check("trailing graph rejected", not rep["valid"] and any("after the last" in i for i in rep["issues"]))

    # 11. zero decode chunks -> ratio undefined, not zero
    trace2, log2 = synth_ordinary(decode_tokens=1)
    rep = validate(trace2, log2)
    check("zero decode chunks ratio undefined", rep["ratio_undefined"])

    # 12. duplicate init fails closed
    try:
        validate("Q4TRACE init trace=1 ckpt_trace=0\n" + trace, log)
        check("duplicate init fails closed", False)
    except FailClosed:
        check("duplicate init fails closed", True)

    # 13. unparseable line fails closed
    try:
        validate("Q4TRACE garbage\n", log)
        check("unparseable fails closed", False)
    except FailClosed:
        check("unparseable fails closed", True)

    # 14. summary total mismatch
    lines = trace.splitlines()
    lines[-1] = lines[-1].replace("target_graphs=7", "target_graphs=6")
    rep = validate("\n".join(lines), log)
    check("summary total mismatch rejected", not rep["valid"])

    # 17. ckpt_trace=1 is normal (LLAMA_Q4_TRACE implies it), not a failure
    trace_c, log_c = synth_ordinary()
    rep = validate(trace_c, log_c)
    check("ckpt_trace=1 accepted", rep["valid"])

    # 17b. trace=1 ckpt_trace=0 is impossible in this build -> rejected
    trace_bad, log_bad = synth_ordinary()
    trace_bad = trace_bad.replace("ckpt_trace=1", "ckpt_trace=0", 1)
    rep = validate(trace_bad, log_bad)
    check("ckpt_trace=0 rejected", not rep["valid"])

    # 17c. init after the first graph line rejected (lazy init must precede graphs)
    lines = trace.splitlines()
    init_line = lines.pop(0)
    lines.insert(1, init_line)
    rep = validate("\n".join(lines), log)
    check("init after first graph rejected",
          not rep["valid"] and any("init line appears after" in i for i in rep["issues"]))

    # 17d. two responses (warmup + measured), each with its own timing record
    trace2r, log2r = synth_ordinary(responses=2)
    w = {"timings": {"prompt_n": 570, "predicted_n": 5, "cache_n": 0}}
    res = [{"timings": {"prompt_n": 570, "predicted_n": 5, "cache_n": 0}}]
    rep = validate(trace2r, log2r, res, warmup=w)
    check("two responses valid", rep["valid"])
    check("two responses counted", len(rep["responses"]) == 2)
    check("two responses decode chunks", rep["chunks"]["decode"] == 8)

    # 17e. missing first summary (warmup block unclosed) rejected
    lines2 = [l for l in trace2r.splitlines()]
    first_summary = next(i for i, l in enumerate(lines2) if "summary" in l)
    lines2.pop(first_summary)
    rep = validate("\n".join(lines2), log2r)
    check("missing first summary rejected", not rep["valid"])

    # 17f. compensating per-block error: move one decode from block0 to block1
    # (total stays 8, but each response boundary is wrong)
    lines3 = trace2r.splitlines()
    sums = [i for i, l in enumerate(lines3) if "summary" in l]
    # block0 summary says decode_graphs=4; change it to 3 and block1 to 9
    lines3[sums[0]] = lines3[sums[0]].replace("decode_graphs=4", "decode_graphs=3")
    lines3[sums[1]] = lines3[sums[1]].replace("decode_graphs=8", "decode_graphs=9")
    rep = validate("\n".join(lines3), log2r)
    check("compensating per-block error rejected", not rep["valid"])

    # 17g. results count mismatch vs summaries rejected
    rep = validate(trace2r, log2r, results=[{"timings": {"predicted_n": 5}}])
    check("results count != summaries rejected", not rep["valid"])

    # 17h. empty results row must be rejected (previously passed)
    trace2r, log2r = synth_ordinary(responses=2)
    w2 = {"timings": {"prompt_n": 570, "predicted_n": 5, "cache_n": 0}}
    rep = validate(trace2r, log2r, [{}], warmup=w2)
    check("empty results row rejected", not rep["valid"])

    # 17i. empty warmup rejected
    rep = validate(trace2r, log2r,
                   [{"timings": {"prompt_n": 570, "predicted_n": 5, "cache_n": 0}}],
                   warmup={})
    check("empty warmup rejected", not rep["valid"])

    # 17j. results-only (no warmup) for a two-response trace rejected
    rep = validate(trace2r, log2r,
                   [{"timings": {"prompt_n": 570, "predicted_n": 5, "cache_n": 0}}])
    check("missing warmup record rejected", not rep["valid"])

    # 17k. typed violations
    for bad, why in [
        ({"prompt_n": "570", "predicted_n": 5, "cache_n": 0}, "string prompt_n"),
        ({"prompt_n": 570, "predicted_n": "5", "cache_n": 0}, "string predicted_n"),
        ({"prompt_n": 570, "predicted_n": 5, "cache_n": "0"}, "string cache_n"),
        ({"prompt_n": 0, "predicted_n": 5, "cache_n": 0}, "zero prompt_n"),
        ({"prompt_n": 570, "predicted_n": 0, "cache_n": 0}, "zero predicted_n"),
        ({"prompt_n": 570, "predicted_n": 5, "cache_n": -1}, "negative cache_n"),
        ({"prompt_n": 570, "predicted_n": 5}, "missing cache_n"),
        ({"prompt_n": True, "predicted_n": 5, "cache_n": 0}, "bool prompt_n"),
    ]:
        rep = validate(trace2r, log2r, [{"timings": bad}], warmup=w2)
        check(f"typed violation rejected: {why}", not rep["valid"])

    # 17l. concatenating both permits predicted_n 4/6 -> rejected
    w46 = {"timings": {"prompt_n": 570, "predicted_n": 4, "cache_n": 0}}
    r46 = [{"timings": {"prompt_n": 570, "predicted_n": 6, "cache_n": 0}}]
    rep = validate(trace2r, log2r, r46, warmup=w46)
    check("split predicted_n 4/6 rejected", not rep["valid"])

    # 17m. invalid ckpt_trace values rejected
    for v in ("0", "2", "99"):
        tb = synth_ordinary()[0].replace("ckpt_trace=1", f"ckpt_trace={v}", 1)
        rep = validate(tb, synth_ordinary()[1])
        check(f"ckpt_trace={v} rejected", not rep["valid"])

    # 17b. results cross-check: matching predicted_n (complete record)
    trace3, log3 = synth_ordinary(decode_tokens=5)
    results = [{"timings": {"prompt_n": 570, "predicted_n": 5, "cache_n": 0}}]
    rep = validate(trace3, log3, results)
    check("results predicted_n matches decode chunks", rep["valid"])

    # 18. results cross-check: mismatch rejected
    results_bad = [{"timings": {"prompt_n": 570, "predicted_n": 7, "cache_n": 0}}]
    rep = validate(trace3, log3, results_bad)
    check("results predicted_n mismatch rejected", not rep["valid"])

    # ---- CLI-level tests (subprocess, real files) -------------------------
    import subprocess
    import tempfile

    def cli_case(name, trace_text, log_text, warmup_text=None,
                 results_text=None, expect=0):
        with tempfile.TemporaryDirectory() as d:
            td = Path(d)
            (td / "trace.txt").write_text(trace_text)
            (td / "log.txt").write_text(log_text)
            cmd = [sys.executable, __file__, "--trace", str(td / "trace.txt"),
                   "--log", str(td / "log.txt")]
            if warmup_text is not None:
                (td / "warmup").write_text(warmup_text)
                cmd += ["--warmup", str(td / "warmup")]
            if results_text is not None:
                (td / "results").write_text(results_text)
                cmd += ["--results", str(td / "results")]
            cp = subprocess.run(cmd, capture_output=True, text=True)
            check(f"CLI {name} (expect exit {expect}, got {cp.returncode})",
                  cp.returncode == expect)

    import json as _json
    t2, l2 = synth_ordinary(responses=2)
    wrow = _json.dumps({"timings": {"prompt_n": 570, "predicted_n": 5, "cache_n": 0}})
    rrow = _json.dumps({"timings": {"prompt_n": 570, "predicted_n": 5, "cache_n": 0}})

    cli_case("valid two-response", t2, l2, wrow, rrow + "\n", expect=0)
    cli_case("two warmup rows rejected", t2, l2, wrow + "\n" + wrow + "\n",
             rrow + "\n", expect=2)
    cli_case("empty supplied timing files rejected", t2, l2, "", "", expect=2)
    cli_case("null warmup", t2, l2, "null", rrow, expect=2)
    cli_case("wrong slot", t2, l2.replace("id  0", "id  1"), wrow, rrow, expect=1)
    cli_case("duplicate launch", t2, l2.replace("task 10", "task 0"), wrow, rrow, expect=1)
    cli_case("wrong server prompt count", t2, l2.replace("= 570", "= 571"), wrow, rrow, expect=1)
    # balanced zero-token prompt chunk: fixture prompt chunks are (256, 256, 58);
    # replace the first 256 with 0 and the second with 512 so the sum is unchanged.
    lines = t2.splitlines()
    z = []
    done0 = done512 = False
    for ln in lines:
        if "phase=prompt" in ln and "n_tokens=256" in ln and not done0:
            z.append(ln.replace("n_tokens=256", "n_tokens=0")); done0 = True; continue
        if "phase=prompt" in ln and "n_tokens=256" in ln and not done512:
            z.append(ln.replace("n_tokens=256", "n_tokens=512")); done512 = True; continue
        z.append(ln)
    assert done0 and done512, "fixture prompt chunks changed"
    cli_case("balanced zero-token prompt chunk rejected", "\n".join(z), l2,
             wrow, rrow + "\n", expect=1)
    rrow_c1 = _json.dumps({"timings": {"prompt_n": 570, "predicted_n": 5, "cache_n": 1}})
    cli_case("measured cache_n=1 rejected", t2, l2, wrow, rrow_c1 + "\n", expect=1)

    passed = sum(1 for _, ok in checks if ok)
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'} {name}")
    print(f"{passed}/{len(checks)} checks passed")
    return 0 if passed == len(checks) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace", type=Path, help="captured stderr file with Q4TRACE lines")
    ap.add_argument("--log", type=Path, help="server log for launch/prompt cross-check")
    ap.add_argument("--results", type=Path, help="results JSONL for cross-check")
    ap.add_argument("--warmup", type=Path, help="warmup JSON for cross-check")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()
    if not args.trace:
        print("--trace required (or --selftest)", file=sys.stderr)
        return 2
    try:
        trace_text = args.trace.read_text()
        log_text = args.log.read_text() if args.log else None
        results = None
        results_empty = False
        if args.results:
            rrows = [l for l in args.results.read_text().splitlines() if l.strip()]
            if not rrows:
                results_empty = True
            else:
                results = [json.loads(l) for l in rrows]
        warmup = None
        warmup_supplied = args.warmup is not None
        warmup_empty = False
        if args.warmup:
            txt = args.warmup.read_text()
            rows = [l for l in txt.splitlines() if l.strip()]
            if not rows:
                warmup_empty = True
            elif len(rows) != 1:
                print(f"FAIL-CLOSED: warmup file has {len(rows)} rows; exactly one "
                      f"warmup record is required", file=sys.stderr)
                return 2
            else:
                warmup = json.loads(rows[0])
                if not isinstance(warmup, dict):
                    raise ValueError("warmup must be a JSON object")
    except (OSError, ValueError) as exc:
        print(f"FAIL-CLOSED: {exc}", file=sys.stderr)
        return 2
    try:
        if (warmup_supplied and warmup_empty) or results_empty:
            print("FAIL-CLOSED: a supplied timing file is empty; empty timing "
                  "files cannot skip timing checks", file=sys.stderr)
            return 2
        rep = validate(trace_text, log_text, results, warmup=warmup)
    except FailClosed as exc:
        print(f"FAIL-CLOSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(rep, indent=1))
    return 0 if rep["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
