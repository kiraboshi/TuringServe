#!/usr/bin/env python3
"""Independent offline review probes for r119_scorer.py (abort/residency evidence gaps).

Reads and writes only temporary synthetic series directories; no GPU, model,
cache eviction, or server launch. Run from this directory:
    python3 r119_review.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r119_scorer as S
import test_r119_scorer as T


def fresh() -> Path:
    d = Path(tempfile.mkdtemp())
    T.make_series(d)
    for a in range(4):
        p = d / f"arm-{a}" / "result.json"
        r = T.read_json(p)
        r.setdefault("t_cleanup_end", r["t_attempt_start"] + 13.5)
        T.write_json(p, r)
    return d


def codes(arm: dict) -> list[str]:
    return [f["code"] for f in arm["failures"]]


def probe_abort_evidence_after_abort() -> str:
    d = fresh()
    r = T.read_json(d / "arm-1" / "result.json")
    r.update(completed=False, abort_reason="telemetry_probe_timeout_350ms",
             abort_stage="post_spawn", t_abort=112.2, t_finish=None)
    T.write_json(d / "arm-1" / "result.json", r)
    t = T.read_jsonl(d / "arm-1" / "telemetry.jsonl")
    for e in t:
        if e["t"] >= 112.75:
            e["probe_latency_ms"] = 500.0
    T.write_jsonl(d / "arm-1" / "telemetry.jsonl", t)
    a = S.score_series(d)["arms"][1]
    return f"status={a['status']} abort_evidence_ok={a['abort_evidence_ok']} fails={codes(a)}"


def probe_cpu_ceiling_after_abort() -> str:
    d = fresh()
    r = T.read_json(d / "arm-1" / "result.json")
    r.update(completed=False, abort_reason="cpu_ceiling",
             abort_stage="post_spawn", t_abort=112.2, t_finish=None)
    T.write_json(d / "arm-1" / "result.json", r)
    t = T.read_jsonl(d / "arm-1" / "telemetry.jsonl")
    for e in t:
        if e["t"] >= 112.75:
            e["cpu_c"] = 90.0
    T.write_jsonl(d / "arm-1" / "telemetry.jsonl", t)
    a = S.score_series(d)["arms"][1]
    return f"status={a['status']} abort_evidence_ok={a['abort_evidence_ok']} fails={codes(a)}"


def probe_shard_roster() -> str:
    d = fresh()
    for a in range(4):
        p = d / f"arm-{a}" / "eviction.json"
        e = T.read_json(p)
        e["shards"] = [{"name": "dummy", "bytes": 1, "resident_bytes": 0}]
        T.write_json(p, e)
    out = S.score_series(d)
    return f"verdict={out['verdict']} arm0_fails={codes(out['arms'][0])}"


def probe_fallback_content_censoring() -> str:
    d = fresh()
    r = T.read_json(d / "arm-1" / "result.json")
    r.update(completed=False, abort_reason="telemetry_probe_timeout_350ms",
             abort_stage="post_spawn", t_abort=112.6, t_finish=None)
    T.write_json(d / "arm-1" / "result.json", r)
    c = T.read_jsonl(d / "arm-1" / "client.jsonl")
    for e in c:
        if e.get("event") == "first_content":
            e["source"] = "token_ids"
    T.write_jsonl(d / "arm-1" / "client.jsonl", c)
    a = S.score_series(d)["arms"][1]
    return f"status={a['status']} after_fc={a['abort_after_first_content']} fails={codes(a)}"


def probe_residency_psi_wait_samples() -> str:
    d = fresh()
    # Drop every preflight sample after psi_wait_end_t: no quiet PSI reading at
    # or after the wait, and no PSI sample between the wait and spawn.
    for a in range(4):
        e = T.read_json(d / f"arm-{a}" / "eviction.json")
        p = d / f"arm-{a}" / "preflight.jsonl"
        recs = T.read_jsonl(p)
        recs = [r for r in recs if r["t"] <= e["psi_wait_end_t"]]
        T.write_jsonl(p, recs)
    out = S.score_series(d)
    return f"verdict={out['verdict']} arm0_fails={codes(out['arms'][0])[:6]}"


def main() -> int:
    probes = [
        ("abort-evidence-after-t_abort", probe_abort_evidence_after_abort),
        ("cpu-ceiling-after-t_abort", probe_cpu_ceiling_after_abort),
        ("shard-roster-omission", probe_shard_roster),
        ("fallback-content-censoring", probe_fallback_content_censoring),
        ("residency-psi-wait-samples", probe_residency_psi_wait_samples),
    ]
    for name, fn in probes:
        try:
            print(f"{name}: {fn()}")
        except Exception as exc:  # noqa: BLE001
            print(f"{name}: ERROR {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
