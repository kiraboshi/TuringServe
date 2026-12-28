#!/usr/bin/env python3
"""Offline scorer for the R119 one-shot cold-start comparison design.

This module reads only recorded JSON/JSONL/log evidence.  It never reads model
weights, touches the page cache, starts a server, or uses a GPU.

The scorer implements the revision-6 design in
``docs/evaluation/q4-hybrid/r119.md``.  It is intentionally strict: a missing
required field is a failed arm, not a silently ignored value.

Usage:
    python3 r119_scorer.py --series-dir PATH [--json]

Series directory layout:
    series.json
    arm-0/{profile.json,preflight.jsonl,telemetry.jsonl,server.log,
           client.jsonl,result.json,eviction.json|warm.json}
    arm-1/...
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable, Optional


class ScorerError(Exception):
    """Invalid evidence or unusable series input."""


# Revision 6 fixes the limits in IMMUTABLE_LIMITS. The scorer reports and
# ignores attempts to change those limits through series.json["frozen"].
DEFAULTS: dict[str, Any] = {
    "series_budget_s": 720.0,
    "arm_cap_s": 180.0,
    "cooldown_s": 45.0,
    "probe_cap_ms": 350.0,
    "watchdog_s": 1.0,
    "dispatch_tolerance_ms": 100.0,
    "ready_poll_ms": 50.0,
    "cold_shard_max_pct": 5.0,
    "cold_shard_max_mib": 256.0,
    "warm_shard_min_pct": 95.0,
    "preflight_psi_memory_us_per_s": 10000.0,
    "preflight_psi_io_us_per_s": 20000.0,
    "loading_psi_ceiling_pct": 60.0,
    "request_psi_memory_pct": 1.0,
    "request_psi_io_pct": 2.0,
    "cpu_ready_c": 72.0,
    "cpu_pre_spawn_c": 79.0,
    "gpu_pre_spawn_c": 65.0,
    "cpu_ceiling_c": 85.0,
    "gpu_ceiling_c": 80.0,
    "free_vram_min_mib": 7000.0,
    "free_vram_floor_mib": 700.0,
    "telemetry_gap_max_ms": 550.0,
    "readiness_window_s": 5.0,
    "readiness_min_samples": 11,
    "readiness_gap_max_s": 0.55,
    "max_residency_to_spawn_s": 1.0,
    "expected_stop_reason": "stop",
    "expected_finish_reason": "stop",
    "expected_generated_count": None,
    "expected_prompt_tokens": None,
    "expected_output_hash": None,
    "expected_model": None,
    "expected_build_commit": None,
    "expected_prompt_hash": None,
    "expected_max_tokens": None,
    "expected_project": None,
    "expected_hint": False,
    "expected_cache": False,
    "expected_fan_policy": "auto",
    "expected_mapping_env": "TURINGSERVE_Q4_DEMAND_MAP",
    "expected_shards": None,
}

# Revision-6 limits are immutable.  A series may freeze identity/expected
# output fields, but it may not relax these thresholds or the 720 s budget.
IMMUTABLE_LIMITS: set[str] = {
    key for key in DEFAULTS if not key.startswith("expected_")
}


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - report the exact file
        raise ScorerError(f"{path}: invalid JSON: {exc}") from exc


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception as exc:  # noqa: BLE001
            raise ScorerError(f"{path}:{lineno}: invalid JSONL: {exc}") from exc
        if not isinstance(obj, dict):
            raise ScorerError(f"{path}:{lineno}: expected JSON object")
        records.append(obj)
    return records


def parse_server_log(path: Path) -> list[dict[str, Any]]:
    """Parse JSONL server markers, with a small key=value fallback."""
    if not path.exists():
        return []
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:  # noqa: BLE001 - fallback below
            obj = None
        if isinstance(obj, dict):
            events.append(obj)
            continue
        fields: dict[str, Any] = {}
        for token in line.split():
            if "=" in token:
                key, value = token.split("=", 1)
                fields[key] = value
        if fields:
            events.append(fields)
    return events


def as_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def is_none_like(value: Any) -> bool:
    if value is None or value is False:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"", "none", "null", "off", "0", "false"}
    if isinstance(value, (int, float)):
        return value == 0
    return False


def add_failure(failures: list[dict[str, Any]], code: str, detail: str) -> None:
    failures.append({"code": code, "detail": detail})


def find_event(events: Iterable[dict[str, Any]], name: str) -> Optional[dict[str, Any]]:
    for event in events:
        if event.get("event") == name or event.get("type") == name:
            return event
    return None


def find_events(events: Iterable[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    return [e for e in events if e.get("event") == name or e.get("type") == name]


def event_t(event: Optional[dict[str, Any]]) -> Optional[float]:
    if not event:
        return None
    return as_float(event.get("t"))


def first_event_t(events: Iterable[dict[str, Any]], name: str) -> Optional[float]:
    return event_t(find_event(events, name))


def health_ready_event(events: Iterable[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """First public /health response with HTTP 200 and JSON status == ok."""
    for event in events:
        if event.get("event") != "health" and event.get("type") != "health":
            continue
        if event.get("status") != 200:
            continue
        body = event.get("body")
        body_status = None
        if isinstance(body, dict):
            body_status = body.get("status")
        elif "body_status" in event:
            body_status = event.get("body_status")
        if body_status == "ok":
            return event
    return None


def first_nonempty_content_event(
    events: Iterable[dict[str, Any]],
    require_sse_source: bool = False,
) -> Optional[dict[str, Any]]:
    for event in events:
        if event.get("event") != "first_content" and event.get("type") != "first_content":
            continue
        if require_sse_source and event.get("source") != "sse_delta_content":
            continue
        content = event.get("content")
        if isinstance(content, str) and content != "":
            return event
    return None


def last_record_before(
    records: list[dict[str, Any]], t_before: Optional[float], key: str
) -> Optional[dict[str, Any]]:
    candidates: list[tuple[float, dict[str, Any]]] = []
    for record in records:
        if record.get(key) is None:
            continue
        t = as_float(record.get("t"))
        if t is None:
            continue
        if t_before is None or t <= t_before:
            candidates.append((t, record))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0])
    return candidates[-1][1]


def records_at_or_before(
    records: Iterable[dict[str, Any]],
    t_cutoff: Optional[float],
    key: str = "t",
) -> list[dict[str, Any]]:
    """Keep records at or before a cutoff; no cutoff means keep all."""
    if t_cutoff is None:
        return list(records)
    out: list[dict[str, Any]] = []
    for record in records:
        t = as_float(record.get(key))
        if t is not None and t <= t_cutoff + 1e-9:
            out.append(record)
    return out


def min_metric(records: Iterable[dict[str, Any]], key: str) -> Optional[float]:
    values = [as_float(r.get(key)) for r in records]
    values = [v for v in values if v is not None]
    return min(values) if values else None


def max_metric(records: Iterable[dict[str, Any]], key: str) -> Optional[float]:
    values = [as_float(r.get(key)) for r in records]
    values = [v for v in values if v is not None]
    return max(values) if values else None


def phase_samples(
    telemetry: list[dict[str, Any]],
    phase: str,
    t_start: Optional[float] = None,
    t_end: Optional[float] = None,
) -> list[dict[str, Any]]:
    """Select a phase explicitly, falling back to a timestamp window."""
    samples = [r for r in telemetry if r.get("phase") == phase]
    if not samples and t_start is not None and t_end is not None:
        samples = [
            r for r in telemetry
            if t_start <= (as_float(r.get("t")) if as_float(r.get("t")) is not None else -1.0) <= t_end
        ]
    return samples


def approx_equal(a: Optional[float], b: Optional[float], eps: float = 1e-9) -> bool:
    if a is None or b is None:
        return False
    return abs(a - b) <= eps


def guard_ok(record: dict[str, Any], fan_policy: str) -> tuple[bool, list[str]]:
    """Check AC, throttle/clock, competing PID, and fan guard fields."""
    problems: list[str] = []
    if record.get("ac_power") is not True:
        problems.append("ac_power not true")
    if record.get("gpu_lock") is not True:
        problems.append("gpu_lock not true")
    if record.get("port_clear") is not True:
        problems.append("port_clear not true")
    if record.get("lease_clear") is not True:
        problems.append("lease_clear not true")
    if not is_none_like(record.get("throttle")):
        problems.append(f"throttle={record.get('throttle')!r}")
    clock = as_float(record.get("clock_mhz"))
    if clock is None or clock <= 0:
        problems.append(f"clock_mhz={record.get('clock_mhz')!r}")
    if not is_none_like(record.get("competing_pid")):
        problems.append(f"competing_pid={record.get('competing_pid')!r}")
    if record.get("fan") != fan_policy:
        problems.append(f"fan={record.get('fan')!r} expected {fan_policy!r}")
    return (not problems), problems


def any_guard_violation(records: Iterable[dict[str, Any]], fan_policy: str) -> bool:
    for record in records:
        if any(
            key in record
            for key in (
                "ac_power", "gpu_lock", "port_clear", "lease_clear",
                "throttle", "clock_mhz", "competing_pid", "fan",
            )
        ):
            ok, _ = guard_ok(record, fan_policy)
            if not ok:
                return True
    return False


def score_arm(
    arm_dir: Path,
    arm_name: str,
    series: dict[str, Any],
    frozen: dict[str, Any],
    order_index: int,
    expected_mapping: str,
    previous_end_t: Optional[float],
) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    warnings: list[str] = []
    arm_id = arm_name

    profile = read_json(arm_dir / "profile.json", {}) or {}
    preflight = read_jsonl(arm_dir / "preflight.jsonl")
    telemetry = read_jsonl(arm_dir / "telemetry.jsonl")
    server_events = parse_server_log(arm_dir / "server.log")
    client_events = read_jsonl(arm_dir / "client.jsonl")
    result = read_json(arm_dir / "result.json", {}) or {}

    attempted = bool(result.get("attempted", True))
    abort_reason = result.get("abort_reason")
    abort_stage = result.get("abort_stage")
    if abort_stage is None and abort_reason:
        abort_stage = "pre_spawn" if not result.get("spawned", False) else "post_spawn"
    aborted = bool(abort_reason) or abort_stage is not None or result.get("aborted") is True
    completed = bool(result.get("completed", False)) and not aborted
    spawned = bool(result.get("spawned", False))

    t_spawn = as_float(result.get("t_spawn"))
    if t_spawn is None:
        t_spawn = first_event_t(server_events, "spawn")
    if t_spawn is not None:
        spawned = True

    t_tcp_connect = as_float(result.get("t_tcp_connect"))
    if t_tcp_connect is None:
        t_tcp_connect = first_event_t(client_events, "tcp_connect")

    ready_event = health_ready_event(client_events)
    t_ready = event_t(ready_event)

    t_offload = as_float(result.get("t_offload"))
    if t_offload is None:
        t_offload = first_event_t(server_events, "offload")

    request_event = find_event(client_events, "request")
    t_request = event_t(request_event)

    content_event = first_nonempty_content_event(client_events)
    t_first_content = event_t(content_event)
    censoring_content_event = first_nonempty_content_event(
        client_events, require_sse_source=True
    )
    t_censoring_first_content = event_t(censoring_content_event)

    finish_event = find_event(client_events, "finish")
    t_finish = event_t(finish_event)
    if t_finish is None:
        t_finish = as_float(result.get("t_finish"))

    t_abort = as_float(result.get("t_abort"))
    if t_abort is None:
        t_abort = first_event_t(client_events, "abort")
    t_attempt_start = as_float(result.get("t_attempt_start"))
    t_cleanup_end = as_float(result.get("t_cleanup_end"))
    if t_cleanup_end is None:
        t_cleanup_end = as_float(result.get("cleanup_end_t"))

    abort_after_first_content = bool(
        aborted
        and t_censoring_first_content is not None
        and t_abort is not None
        and t_abort >= t_censoring_first_content
    )
    if aborted:
        if abort_after_first_content:
            status = "post_content_abort"
        elif abort_stage == "pre_spawn":
            status = "pre_spawn_abort"
        else:
            status = "post_spawn_abort"
    elif completed:
        status = "complete"
    elif not attempted:
        status = "planned_not_attempted"
    else:
        status = "failed"

    # ------------------------------------------------------------------
    # Profile / identity
    # ------------------------------------------------------------------
    if attempted:
        if profile.get("arm_id") not in (None, arm_id):
            add_failure(failures, "profile_arm_id", f"profile arm_id {profile.get('arm_id')!r} != {arm_id!r}")
        if profile.get("mapping") != expected_mapping:
            add_failure(failures, "profile_mapping", f"mapping {profile.get('mapping')!r} != order {expected_mapping!r}")
        if profile.get("order_index") not in (None, order_index):
            add_failure(failures, "profile_order_index", f"order_index {profile.get('order_index')!r} != {order_index}")
        for field in ("model", "build_commit", "prompt_hash", "max_tokens", "project", "hint", "cache", "fan_policy"):
            expected_key = f"expected_{field}"
            expected = frozen.get(expected_key)
            if expected is not None and profile.get(field) != expected:
                add_failure(failures, f"profile_{field}", f"{field} {profile.get(field)!r} != {expected!r}")
        env = profile.get("env") if isinstance(profile.get("env"), dict) else {}
        mapping_env = frozen.get("expected_mapping_env") or DEFAULTS["expected_mapping_env"]
        expected_env_value = "1" if expected_mapping == "demand" else "0"
        if mapping_env in env and str(env.get(mapping_env)) != expected_env_value:
            add_failure(
                failures,
                "profile_mapping_env",
                f"{mapping_env}={env.get(mapping_env)!r} expected {expected_env_value!r}",
            )
        elif mapping_env not in env:
            add_failure(failures, "profile_mapping_env_missing", f"env missing {mapping_env}")
        if series.get("series_kind", "S1") == "S1" and profile.get("cache_state") != "cold":
            add_failure(
                failures,
                "s1_cache_state",
                f"S1 requires cold cache_state, got {profile.get('cache_state')!r}",
            )

    # ------------------------------------------------------------------
    # Cleanup is required for every attempted arm, including aborted arms.
    # ------------------------------------------------------------------
    cleanup = result.get("cleanup") if isinstance(result.get("cleanup"), dict) else {}
    cleanup_keys = [
        "process_exit", "port_clear", "lease_clear", "keys_clear",
        "fan_restored", "no_leftover_model",
    ]
    cleanup_ok = all(cleanup.get(key) is True for key in cleanup_keys)
    if attempted and not cleanup_ok:
        missing = [key for key in cleanup_keys if cleanup.get(key) is not True]
        add_failure(failures, "cleanup", f"cleanup missing/false: {', '.join(missing)}")

    # ------------------------------------------------------------------
    # Abort evidence through the abort stage only.
    # ------------------------------------------------------------------
    if aborted:
        if t_abort is None:
            add_failure(failures, "abort_time_missing", "aborted arm has no t_abort")
        if not abort_reason:
            add_failure(failures, "abort_reason_missing", "aborted arm has no abort_reason")
        if abort_stage == "pre_spawn":
            if t_spawn is not None:
                add_failure(failures, "pre_spawn_abort_has_spawn", "pre-spawn abort has t_spawn")
            if result.get("spawned") is True:
                add_failure(failures, "pre_spawn_abort_spawned", "pre-spawn abort has spawned=true")
        elif abort_stage == "post_spawn":
            if t_spawn is None:
                add_failure(failures, "post_spawn_abort_missing_spawn", "post-spawn abort has no t_spawn")
            if t_spawn is not None and t_abort is not None and t_abort < t_spawn:
                add_failure(failures, "abort_before_spawn", "t_abort < t_spawn")
        else:
            add_failure(failures, "abort_stage_unknown", f"abort_stage={abort_stage!r}")
        if abort_after_first_content:
            add_failure(
                failures,
                "abort_after_first_content",
                "abort after first content is a gate failure",
            )

    if attempted and not aborted and not completed:
        add_failure(failures, "not_completed", "attempted arm is neither aborted nor completed")

    # Per-arm cap and setup budget.  Setup is included in the same 720 s
    # series; an arm whose setup exceeds 30 s is stopped/reported.
    arm_end = t_finish if completed else (t_abort if aborted else None)
    setup_s: Optional[float] = None
    arm_elapsed_s: Optional[float] = None
    if attempted:
        if t_attempt_start is None:
            add_failure(failures, "attempt_start_missing", "missing t_attempt_start")
        else:
            setup_end = t_spawn if t_spawn is not None else (t_abort if aborted else None)
            if setup_end is not None:
                setup_s = setup_end - t_attempt_start
                if setup_s < 0:
                    add_failure(failures, "setup_negative", f"setup {setup_s:.3f}s < 0")
                elif setup_s > 30.0 + 1e-9:
                    add_failure(failures, "setup_over_30s", f"setup {setup_s:.3f}s > 30s")
            if arm_end is not None:
                arm_elapsed_s = arm_end - t_attempt_start
                if arm_elapsed_s < 0:
                    add_failure(failures, "arm_elapsed_negative", f"arm elapsed {arm_elapsed_s:.3f}s < 0")
                elif arm_elapsed_s > float(frozen["arm_cap_s"]) + 1e-9:
                    add_failure(
                        failures,
                        "arm_cap",
                        f"arm elapsed {arm_elapsed_s:.3f}s > {frozen['arm_cap_s']}s",
                    )

    # The whole arm window, including setup and cleanup, must sit inside the
    # series window.  Cleanup end is recorded explicitly so it cannot hide
    # outside the 720 s series budget.
    series_t_start = as_float(series.get("t_start"))
    series_t_end = as_float(series.get("t_end"))
    if attempted:
        if t_cleanup_end is None:
            add_failure(failures, "cleanup_end_missing", "result.json has no t_cleanup_end")
        elif arm_end is not None and t_cleanup_end < arm_end - 1e-9:
            add_failure(
                failures,
                "cleanup_before_arm_end",
                f"t_cleanup_end {t_cleanup_end} < arm end {arm_end}",
            )
        if series_t_start is not None and t_attempt_start is not None:
            if t_attempt_start < series_t_start - 1e-9:
                add_failure(
                    failures,
                    "arm_before_series_start",
                    f"t_attempt_start {t_attempt_start} < series t_start {series_t_start}",
                )
        if series_t_end is not None:
            if arm_end is not None and arm_end > series_t_end + 1e-9:
                add_failure(
                    failures,
                    "arm_after_series_end",
                    f"arm end {arm_end} > series t_end {series_t_end}",
                )
            if t_cleanup_end is not None and t_cleanup_end > series_t_end + 1e-9:
                add_failure(
                    failures,
                    "cleanup_after_series_end",
                    f"t_cleanup_end {t_cleanup_end} > series t_end {series_t_end}",
                )

    # ------------------------------------------------------------------
    # Preflight: readiness window, PSI, VRAM, thermal, guards.
    # ------------------------------------------------------------------
    preflight_failures: list[dict[str, Any]] = []
    cpu_ready_records = [
        r for r in preflight if r.get("phase") == "cpu_ready" and as_float(r.get("cpu_c")) is not None
    ]
    if not cpu_ready_records:
        cpu_ready_records = [r for r in preflight if as_float(r.get("cpu_c")) is not None]
    if attempted:
        if len(cpu_ready_records) < int(frozen["readiness_min_samples"]):
            add_failure(
                preflight_failures,
                "cpu_readiness_samples",
                f"{len(cpu_ready_records)} < {int(frozen['readiness_min_samples'])}",
            )
        times = sorted(as_float(r.get("t")) for r in cpu_ready_records if as_float(r.get("t")) is not None)
        if len(times) >= 2:
            span = times[-1] - times[0]
            if span < float(frozen["readiness_window_s"]) - 1e-9:
                add_failure(
                    preflight_failures,
                    "cpu_readiness_window",
                    f"span {span:.3f}s < {frozen['readiness_window_s']}s",
                )
            gaps = [b - a for a, b in zip(times, times[1:])]
            max_gap = max(gaps) if gaps else 0.0
            if max_gap > float(frozen["readiness_gap_max_s"]) + 1e-9:
                add_failure(
                    preflight_failures,
                    "cpu_readiness_gap",
                    f"max gap {max_gap:.3f}s > {frozen['readiness_gap_max_s']}s",
                )
        bad_cpu = [r for r in cpu_ready_records if as_float(r.get("cpu_c")) >= float(frozen["cpu_ready_c"])]
        if bad_cpu:
            add_failure(
                preflight_failures,
                "cpu_readiness_temp",
                f"{len(bad_cpu)} sample(s) >= {frozen['cpu_ready_c']}C",
            )

        pre_spawn_record = last_record_before(preflight, t_spawn, "cpu_c")
        if pre_spawn_record is None:
            add_failure(preflight_failures, "pre_spawn_cpu_missing", "no pre-spawn CPU sample")
        else:
            cpu_pre = as_float(pre_spawn_record.get("cpu_c"))
            if cpu_pre is None or cpu_pre >= float(frozen["cpu_pre_spawn_c"]):
                add_failure(
                    preflight_failures,
                    "pre_spawn_cpu",
                    f"pre-spawn CPU {cpu_pre} >= {frozen['cpu_pre_spawn_c']}C",
                )

        gpu_pre_record = last_record_before(preflight, t_spawn, "gpu_c")
        if gpu_pre_record is None:
            add_failure(preflight_failures, "pre_spawn_gpu_missing", "no pre-spawn GPU sample")
        else:
            gpu_pre = as_float(gpu_pre_record.get("gpu_c"))
            if gpu_pre is None or gpu_pre >= float(frozen["gpu_pre_spawn_c"]):
                add_failure(
                    preflight_failures,
                    "pre_spawn_gpu",
                    f"pre-spawn GPU {gpu_pre} >= {frozen['gpu_pre_spawn_c']}C",
                )

        free_vram = min_metric(preflight, "free_vram_mib")
        if free_vram is None or free_vram <= float(frozen["free_vram_min_mib"]):
            add_failure(
                preflight_failures,
                "preflight_free_vram",
                f"free VRAM {free_vram} <= {frozen['free_vram_min_mib']} MiB",
            )

        psi_mem = max_metric(preflight, "memory_some_us_per_s")
        psi_io = max_metric(preflight, "io_some_us_per_s")
        if psi_mem is None or psi_mem >= float(frozen["preflight_psi_memory_us_per_s"]):
            add_failure(
                preflight_failures,
                "preflight_psi_memory",
                f"memory_some {psi_mem} >= {frozen['preflight_psi_memory_us_per_s']}",
            )
        if psi_io is None or psi_io >= float(frozen["preflight_psi_io_us_per_s"]):
            add_failure(
                preflight_failures,
                "preflight_psi_io",
                f"io_some {psi_io} >= {frozen['preflight_psi_io_us_per_s']}",
            )

        guard_records = [
            r for r in preflight if any(k in r for k in ("ac_power", "throttle", "competing_pid", "fan"))
        ]
        if not guard_records:
            add_failure(preflight_failures, "preflight_guards_missing", "no guard fields in preflight")
        for index, record in enumerate(guard_records):
            ok, problems = guard_ok(record, str(frozen["expected_fan_policy"]))
            if not ok:
                add_failure(
                    preflight_failures,
                    "preflight_guard",
                    f"record {index}: {'; '.join(problems)}",
                )

    if completed:
        failures.extend(preflight_failures)

    # ------------------------------------------------------------------
    # Telemetry: probe cap, watchdog, gaps, thermal/VRAM, PSI, guards.
    # ------------------------------------------------------------------
    telemetry_failures: list[dict[str, Any]] = []
    telemetry_times = sorted(t for t in (as_float(r.get("t")) for r in telemetry) if t is not None)
    max_gap_ms: Optional[float] = None
    if len(telemetry_times) >= 2:
        max_gap_ms = max((b - a) * 1000.0 for a, b in zip(telemetry_times, telemetry_times[1:]))
    loading_samples = phase_samples(telemetry, "loading", t_spawn, t_ready)
    request_samples = phase_samples(telemetry, "request", t_request, t_first_content)

    if attempted and spawned:
        if not telemetry:
            add_failure(telemetry_failures, "telemetry_missing", "spawned arm has no telemetry")
        else:
            if len(telemetry) < 2:
                add_failure(telemetry_failures, "telemetry_samples", "fewer than 2 telemetry samples")
            if max_metric(telemetry, "cpu_c") is None:
                add_failure(telemetry_failures, "telemetry_cpu_missing", "no CPU telemetry")
            if max_metric(telemetry, "gpu_c") is None:
                add_failure(telemetry_failures, "telemetry_gpu_missing", "no GPU telemetry")
            if min_metric(telemetry, "free_vram_mib") is None:
                add_failure(telemetry_failures, "telemetry_vram_missing", "no free-VRAM telemetry")
            if max_metric(telemetry, "probe_latency_ms") is None:
                add_failure(telemetry_failures, "telemetry_probe_missing", "no probe-latency telemetry")
            probe_bad = [
                r for r in telemetry
                if (as_float(r.get("probe_latency_ms")) is not None
                    and as_float(r.get("probe_latency_ms")) > float(frozen["probe_cap_ms"]))
            ]
            if probe_bad:
                add_failure(
                    telemetry_failures,
                    "probe_cap",
                    f"{len(probe_bad)} probe(s) > {frozen['probe_cap_ms']} ms",
                )
            if max_gap_ms is not None and max_gap_ms > float(frozen["watchdog_s"]) * 1000.0 + 1e-9:
                add_failure(
                    telemetry_failures,
                    "watchdog",
                    f"telemetry gap {max_gap_ms:.1f} ms > {frozen['watchdog_s']} s",
                )
            if max_gap_ms is not None and max_gap_ms > float(frozen["telemetry_gap_max_ms"]) + 1e-9:
                add_failure(
                    telemetry_failures,
                    "telemetry_gap",
                    f"telemetry gap {max_gap_ms:.1f} ms > {frozen['telemetry_gap_max_ms']} ms",
                )

            cpu_peak = max_metric(telemetry, "cpu_c")
            gpu_peak = max_metric(telemetry, "gpu_c")
            vram_min = min_metric(telemetry, "free_vram_mib")
            if cpu_peak is not None and cpu_peak > float(frozen["cpu_ceiling_c"]):
                add_failure(telemetry_failures, "cpu_ceiling", f"CPU {cpu_peak} > {frozen['cpu_ceiling_c']}C")
            if gpu_peak is not None and gpu_peak > float(frozen["gpu_ceiling_c"]):
                add_failure(telemetry_failures, "gpu_ceiling", f"GPU {gpu_peak} > {frozen['gpu_ceiling_c']}C")
            if vram_min is not None and vram_min < float(frozen["free_vram_floor_mib"]):
                add_failure(
                    telemetry_failures,
                    "free_vram_floor",
                    f"free VRAM {vram_min} < {frozen['free_vram_floor_mib']} MiB",
                )

            loading_mem = max_metric(loading_samples, "memory_some_us_per_s")
            loading_io = max_metric(loading_samples, "io_some_us_per_s")
            loading_limit = float(frozen["loading_psi_ceiling_pct"]) * 10000.0  # percent -> us/s
            if completed and not loading_samples:
                add_failure(telemetry_failures, "loading_psi_missing", "no loading-phase PSI sample")
            if loading_samples and loading_mem is None:
                add_failure(telemetry_failures, "loading_psi_memory_missing", "loading memory_some missing")
            if loading_samples and loading_io is None:
                add_failure(telemetry_failures, "loading_psi_io_missing", "loading io_some missing")
            if loading_mem is not None and loading_mem > loading_limit:
                add_failure(
                    telemetry_failures,
                    "loading_psi_memory",
                    f"loading memory_some {loading_mem} > {loading_limit}",
                )
            if loading_io is not None and loading_io > loading_limit:
                add_failure(
                    telemetry_failures,
                    "loading_psi_io",
                    f"loading io_some {loading_io} > {loading_limit}",
                )

            request_mem_limit = float(frozen["request_psi_memory_pct"]) * 10000.0
            request_io_limit = float(frozen["request_psi_io_pct"]) * 10000.0
            request_mem = max_metric(request_samples, "memory_some_us_per_s")
            request_io = max_metric(request_samples, "io_some_us_per_s")
            if request_samples:
                if request_mem is None:
                    add_failure(telemetry_failures, "request_psi_memory_missing", "request memory_some missing")
                if request_io is None:
                    add_failure(telemetry_failures, "request_psi_io_missing", "request io_some missing")
                if request_mem is not None and request_mem > request_mem_limit:
                    add_failure(
                        telemetry_failures,
                        "request_psi_memory",
                        f"request memory_some {request_mem} > {request_mem_limit}",
                    )
                if request_io is not None and request_io > request_io_limit:
                    add_failure(
                        telemetry_failures,
                        "request_psi_io",
                        f"request io_some {request_io} > {request_io_limit}",
                    )
            elif completed:
                add_failure(telemetry_failures, "request_psi_missing", "no request-phase PSI sample")

            guard_records = [
                r for r in telemetry
                if any(k in r for k in ("ac_power", "throttle", "competing_pid", "fan"))
            ]
            if not guard_records:
                add_failure(telemetry_failures, "telemetry_guards_missing", "no guard fields in telemetry")
            for index, record in enumerate(guard_records):
                ok, problems = guard_ok(record, str(frozen["expected_fan_policy"]))
                if not ok:
                    add_failure(
                        telemetry_failures,
                        "telemetry_guard",
                        f"sample {index}: {'; '.join(problems)}",
                    )

    if completed:
        failures.extend(telemetry_failures)

    # ------------------------------------------------------------------
    # Per-shard cache residency, after the PSI wait and before spawn.
    # ------------------------------------------------------------------
    cache_state = profile.get("cache_state")
    residency_path = arm_dir / ("eviction.json" if cache_state == "cold" else "warm.json")
    residency = read_json(residency_path, {}) or {}
    residency_info: dict[str, Any] = {
        "cache_state": cache_state,
        "path": residency_path.name,
        "psi_wait_end_t": as_float(residency.get("psi_wait_end_t")),
        "residency_check_t": as_float(residency.get("residency_check_t")),
        "shards": [],
        "partial_cold": False,
        "warm_ineligible": False,
    }
    residency_failures: list[dict[str, Any]] = []
    residency_required = attempted and (
        spawned or abort_reason in {"partial_cold", "warm_ineligible"}
    )
    if attempted and (residency_required or residency):
        if not residency:
            add_failure(residency_failures, "residency_missing", f"missing {residency_path.name}")
        else:
            psi_wait_end_t = as_float(residency.get("psi_wait_end_t"))
            check_t = as_float(residency.get("residency_check_t"))
            if psi_wait_end_t is None:
                add_failure(residency_failures, "psi_wait_end_missing", "missing psi_wait_end_t")
            if check_t is None:
                add_failure(residency_failures, "residency_check_missing", "missing residency_check_t")
            if psi_wait_end_t is not None and check_t is not None and check_t < psi_wait_end_t - 1e-9:
                add_failure(
                    residency_failures,
                    "residency_before_psi_wait",
                    f"residency_check_t {check_t} < psi_wait_end_t {psi_wait_end_t}",
                )
            if check_t is not None and t_spawn is not None:
                if check_t > t_spawn + 1e-9:
                    add_failure(
                        residency_failures,
                        "residency_after_spawn",
                        f"residency_check_t {check_t} > t_spawn {t_spawn}",
                    )
                elif t_spawn - check_t > float(frozen["max_residency_to_spawn_s"]) + 1e-9:
                    add_failure(
                        residency_failures,
                        "residency_not_immediate",
                        f"t_spawn - residency_check_t = {t_spawn - check_t:.3f}s > {frozen['max_residency_to_spawn_s']}s",
                    )
            if (
                t_spawn is None
                and t_abort is not None
                and check_t is not None
                and check_t > t_abort + 1e-9
            ):
                add_failure(
                    residency_failures,
                    "residency_after_abort",
                    f"residency_check_t {check_t} > t_abort {t_abort}",
                )
            psi_window_end = t_spawn if t_spawn is not None else t_abort
            if psi_wait_end_t is not None and psi_window_end is not None:
                wait_samples = [
                    r for r in preflight
                    if (
                        as_float(r.get("t")) is not None
                        and psi_wait_end_t - 1e-9
                        <= as_float(r.get("t"))
                        <= psi_window_end + 1e-9
                    )
                ]
                if not wait_samples:
                    add_failure(
                        residency_failures,
                        "psi_wait_samples_missing",
                        f"no preflight PSI sample in [{psi_wait_end_t}, {psi_window_end}]",
                    )
                else:
                    quiet_times = [
                        as_float(r.get("t"))
                        for r in wait_samples
                        if (
                            as_float(r.get("memory_some_us_per_s")) is not None
                            and as_float(r.get("io_some_us_per_s")) is not None
                            and as_float(r.get("memory_some_us_per_s"))
                            < float(frozen["preflight_psi_memory_us_per_s"])
                            and as_float(r.get("io_some_us_per_s"))
                            < float(frozen["preflight_psi_io_us_per_s"])
                        )
                    ]
                    if not quiet_times:
                        add_failure(
                            residency_failures,
                            "psi_wait_not_quiet",
                            "no quiet preflight PSI sample in wait window",
                        )
                    elif check_t is not None and not any(
                        qt is not None and qt <= check_t + 1e-9 for qt in quiet_times
                    ):
                        add_failure(
                            residency_failures,
                            "psi_wait_after_residency",
                            "no quiet PSI sample at or before residency_check_t",
                        )
            shards = residency.get("shards")
            actual_by_name: dict[str, dict[str, Any]] = {}
            if not isinstance(shards, list) or not shards:
                add_failure(residency_failures, "residency_shards_missing", "no per-shard residency")
            else:
                for shard in shards:
                    if not isinstance(shard, dict):
                        add_failure(
                            residency_failures,
                            "residency_shard_invalid",
                            f"shard entry {shard!r}",
                        )
                        continue
                    name = shard.get("name")
                    if not isinstance(name, str) or not name:
                        add_failure(
                            residency_failures,
                            "residency_shard_invalid",
                            f"shard name {name!r}",
                        )
                        continue
                    if name in actual_by_name:
                        add_failure(
                            residency_failures,
                            "residency_shard_duplicate",
                            f"duplicate shard {name!r}",
                        )
                        continue
                    total = as_float(shard.get("bytes"))
                    resident = as_float(shard.get("resident_bytes"))
                    if (
                        total is None
                        or total <= 0
                        or resident is None
                        or resident < 0
                        or resident > total + 1e-9
                    ):
                        add_failure(
                            residency_failures,
                            "residency_shard_invalid",
                            f"shard {name}: bytes={total}, resident_bytes={resident}",
                        )
                        continue
                    actual_by_name[name] = {"bytes": total}
                    pct = resident / total * 100.0
                    mib = resident / (1024.0 * 1024.0)
                    residency_info["shards"].append(
                        {"name": name, "bytes": total, "resident_bytes": resident, "pct": pct, "mib": mib}
                    )
                    if cache_state == "cold":
                        if pct > float(frozen["cold_shard_max_pct"]) + 1e-9 or mib > float(frozen["cold_shard_max_mib"]) + 1e-9:
                            residency_info["partial_cold"] = True
                    elif cache_state == "warm":
                        if pct < float(frozen["warm_shard_min_pct"]) - 1e-9:
                            residency_info["warm_ineligible"] = True
                    else:
                        add_failure(residency_failures, "cache_state_unknown", f"cache_state={cache_state!r}")
                if cache_state == "cold" and residency_info["partial_cold"]:
                    add_failure(
                        residency_failures,
                        "partial_cold",
                        "one or more shards exceed cold residency threshold",
                    )
                if cache_state == "warm" and residency_info["warm_ineligible"]:
                    add_failure(
                        residency_failures,
                        "warm_ineligible",
                        "one or more shards below warm residency threshold",
                    )
            expected_shards = frozen.get("expected_shards")
            if expected_shards is None:
                add_failure(
                    residency_failures,
                    "expected_shards_missing",
                    "frozen expected_shards is required for residency",
                )
            elif not isinstance(expected_shards, list) or not expected_shards:
                add_failure(
                    residency_failures,
                    "expected_shards_invalid",
                    f"expected_shards must be a non-empty list, got {expected_shards!r}",
                )
            else:
                expected_by_name: dict[str, float] = {}
                expected_valid = True
                for expected in expected_shards:
                    if not isinstance(expected, dict):
                        add_failure(
                            residency_failures,
                            "expected_shards_invalid",
                            f"expected shard {expected!r}",
                        )
                        expected_valid = False
                        continue
                    name = expected.get("name")
                    total = as_float(expected.get("bytes"))
                    if not isinstance(name, str) or not name or total is None or total <= 0:
                        add_failure(
                            residency_failures,
                            "expected_shards_invalid",
                            f"expected shard {expected!r}",
                        )
                        expected_valid = False
                        continue
                    if name in expected_by_name:
                        add_failure(
                            residency_failures,
                            "expected_shards_invalid",
                            f"duplicate expected shard {name!r}",
                        )
                        expected_valid = False
                        continue
                    expected_by_name[name] = total
                if expected_valid:
                    for name, total in expected_by_name.items():
                        actual = actual_by_name.get(name)
                        if actual is None:
                            add_failure(
                                residency_failures,
                                "residency_shard_missing",
                                f"expected shard {name!r} missing from residency",
                            )
                        elif abs(actual["bytes"] - total) > 1e-9:
                            add_failure(
                                residency_failures,
                                "residency_shard_bytes",
                                f"shard {name!r} bytes {actual['bytes']} != expected {total}",
                            )
                    for name in actual_by_name:
                        if name not in expected_by_name:
                            add_failure(
                                residency_failures,
                                "residency_shard_extra",
                                f"unexpected shard {name!r} in residency",
                            )

    if attempted and (spawned or abort_reason in {"partial_cold", "warm_ineligible"}):
        failures.extend(residency_failures)

    # ------------------------------------------------------------------
    # Complete-arm checks: readiness, dispatch, auth, ordering, output.
    # ------------------------------------------------------------------
    dispatch_delta_s: Optional[float] = None
    actual_wait_s: Optional[float] = None
    if t_ready is not None and t_request is not None:
        actual_wait_s = t_request - t_ready
        dispatch_delta_s = t_request - (t_ready + 0.5)
    listener_owner_ok = False
    auth_ok = False
    ready_ok = False
    first_content_ok = False
    output_ok = False

    # Aborted arms are censored, but the abort reason must still be supported
    # by evidence through the abort stage.  Cleanup was checked above.
    abort_evidence_ok = True
    abort_evidence: list[str] = []
    if aborted:
        reason = str(abort_reason)
        supported = True
        evidence_ok = True
        abort_preflight = records_at_or_before(preflight, t_abort)
        abort_telemetry = records_at_or_before(telemetry, t_abort)
        abort_loading_samples = records_at_or_before(loading_samples, t_abort)
        abort_request_samples = records_at_or_before(request_samples, t_abort)
        abort_telemetry_times = sorted(
            t for t in (as_float(r.get("t")) for r in abort_telemetry) if t is not None
        )
        abort_max_gap_ms: Optional[float] = None
        if len(abort_telemetry_times) >= 2:
            abort_max_gap_ms = max(
                (b - a) * 1000.0
                for a, b in zip(abort_telemetry_times, abort_telemetry_times[1:])
            )
        abort_gap_ms = abort_max_gap_ms
        if abort_telemetry_times and t_abort is not None:
            tail_gap_ms = (t_abort - abort_telemetry_times[-1]) * 1000.0
            if abort_gap_ms is None or tail_gap_ms > abort_gap_ms:
                abort_gap_ms = tail_gap_ms
        if reason in {"probe_timeout_350ms", "telemetry_probe_timeout_350ms", "probe_cap"}:
            evidence_ok = any(
                (as_float(r.get("probe_latency_ms")) is not None
                 and as_float(r.get("probe_latency_ms")) > float(frozen["probe_cap_ms"]))
                for r in abort_telemetry
            )
            abort_evidence.append("telemetry probe_latency_ms > probe_cap_ms")
        elif reason in {"watchdog_1s", "telemetry_watchdog_1s", "watchdog"}:
            evidence_ok = (
                abort_gap_ms is not None
                and abort_gap_ms > float(frozen["watchdog_s"]) * 1000.0
            )
            abort_evidence.append("telemetry gap > watchdog_s")
        elif reason == "telemetry_gap":
            evidence_ok = (
                abort_gap_ms is not None
                and abort_gap_ms > float(frozen["telemetry_gap_max_ms"])
            )
            abort_evidence.append("telemetry gap > telemetry_gap_max_ms")
        elif reason in {"guard", "preflight_guard", "telemetry_guard"}:
            evidence_ok = (
                any_guard_violation(abort_preflight, str(frozen["expected_fan_policy"]))
                or any_guard_violation(abort_telemetry, str(frozen["expected_fan_policy"]))
            )
            abort_evidence.append("guard violation recorded")
        elif reason == "preflight_psi_memory":
            value = max_metric(abort_preflight, "memory_some_us_per_s")
            evidence_ok = value is not None and value >= float(frozen["preflight_psi_memory_us_per_s"])
            abort_evidence.append("preflight memory_some >= threshold")
        elif reason == "preflight_psi_io":
            value = max_metric(abort_preflight, "io_some_us_per_s")
            evidence_ok = value is not None and value >= float(frozen["preflight_psi_io_us_per_s"])
            abort_evidence.append("preflight io_some >= threshold")
        elif reason in {"preflight_psi_fail", "preflight_psi"}:
            mem = max_metric(abort_preflight, "memory_some_us_per_s")
            io = max_metric(abort_preflight, "io_some_us_per_s")
            evidence_ok = (
                (mem is not None and mem >= float(frozen["preflight_psi_memory_us_per_s"]))
                or (io is not None and io >= float(frozen["preflight_psi_io_us_per_s"]))
            )
            abort_evidence.append("preflight PSI >= threshold")
        elif reason == "loading_psi_memory":
            value = max_metric(abort_loading_samples, "memory_some_us_per_s")
            limit = float(frozen["loading_psi_ceiling_pct"]) * 10000.0
            evidence_ok = value is not None and value > limit
            abort_evidence.append("loading memory_some > ceiling")
        elif reason == "loading_psi_io":
            value = max_metric(abort_loading_samples, "io_some_us_per_s")
            limit = float(frozen["loading_psi_ceiling_pct"]) * 10000.0
            evidence_ok = value is not None and value > limit
            abort_evidence.append("loading io_some > ceiling")
        elif reason == "loading_psi_fail":
            mem = max_metric(abort_loading_samples, "memory_some_us_per_s")
            io = max_metric(abort_loading_samples, "io_some_us_per_s")
            limit = float(frozen["loading_psi_ceiling_pct"]) * 10000.0
            evidence_ok = (
                (mem is not None and mem > limit)
                or (io is not None and io > limit)
            )
            abort_evidence.append("loading PSI > ceiling")
        elif reason == "request_psi_memory":
            value = max_metric(abort_request_samples, "memory_some_us_per_s")
            limit = float(frozen["request_psi_memory_pct"]) * 10000.0
            evidence_ok = value is not None and value > limit
            abort_evidence.append("request memory_some > ceiling")
        elif reason == "request_psi_io":
            value = max_metric(abort_request_samples, "io_some_us_per_s")
            limit = float(frozen["request_psi_io_pct"]) * 10000.0
            evidence_ok = value is not None and value > limit
            abort_evidence.append("request io_some > ceiling")
        elif reason == "request_psi_fail":
            mem = max_metric(abort_request_samples, "memory_some_us_per_s")
            io = max_metric(abort_request_samples, "io_some_us_per_s")
            mem_limit = float(frozen["request_psi_memory_pct"]) * 10000.0
            io_limit = float(frozen["request_psi_io_pct"]) * 10000.0
            evidence_ok = (
                (mem is not None and mem > mem_limit)
                or (io is not None and io > io_limit)
            )
            abort_evidence.append("request PSI > ceiling")
        elif reason == "ready_timeout":
            ready_deadline = as_float(result.get("t_ready_deadline"))
            if ready_deadline is None:
                ready_deadline = as_float(result.get("ready_deadline_t"))
            if ready_deadline is None and t_attempt_start is not None:
                ready_deadline = t_attempt_start + float(frozen["arm_cap_s"])
            evidence_ok = ready_event is None or (
                t_ready is not None
                and ready_deadline is not None
                and t_ready > ready_deadline + 1e-9
            )
            abort_evidence.append("no /health 200 {status:ok} before deadline")
        elif reason == "cpu_ceiling":
            value = max_metric(abort_telemetry, "cpu_c")
            evidence_ok = value is not None and value > float(frozen["cpu_ceiling_c"])
            abort_evidence.append("CPU > ceiling")
        elif reason == "gpu_ceiling":
            value = max_metric(abort_telemetry, "gpu_c")
            evidence_ok = value is not None and value > float(frozen["gpu_ceiling_c"])
            abort_evidence.append("GPU > ceiling")
        elif reason == "free_vram_floor":
            value = min_metric(abort_telemetry, "free_vram_mib")
            evidence_ok = value is not None and value < float(frozen["free_vram_floor_mib"])
            abort_evidence.append("free VRAM < floor")
        elif reason == "partial_cold":
            evidence_ok = bool(residency_info["partial_cold"])
            abort_evidence.append("per-shard cold residency exceeded")
        elif reason == "warm_ineligible":
            evidence_ok = bool(residency_info["warm_ineligible"])
            abort_evidence.append("per-shard warm residency below threshold")
        elif reason == "dispatch_tolerance":
            evidence_ok = (
                dispatch_delta_s is not None
                and abs(dispatch_delta_s) > float(frozen["dispatch_tolerance_ms"]) / 1000.0
                and (
                    t_abort is None
                    or (t_request is not None and t_request <= t_abort + 1e-9)
                )
            )
            abort_evidence.append("request outside dispatch tolerance")
        elif reason == "cooldown":
            evidence_ok = (
                previous_end_t is not None
                and t_spawn is not None
                and t_spawn - previous_end_t < float(frozen["cooldown_s"])
            )
            abort_evidence.append("cooldown below 45 s")
        elif reason == "setup_over_30s":
            evidence_ok = setup_s is not None and setup_s > 30.0
            abort_evidence.append("setup > 30 s")
        elif reason == "arm_cap":
            evidence_ok = arm_elapsed_s is not None and arm_elapsed_s > float(frozen["arm_cap_s"])
            abort_evidence.append("arm elapsed > cap")
        elif reason == "cleanup":
            evidence_ok = not cleanup_ok
            abort_evidence.append("cleanup incomplete")
        else:
            supported = False
            evidence_ok = False
            warnings.append(f"no abort-evidence rule for reason {reason!r}")
            add_failure(
                failures,
                "abort_evidence_unknown",
                f"no abort-evidence rule for reason {reason!r}",
            )
        abort_evidence_ok = evidence_ok
        if supported and not evidence_ok:
            add_failure(
                failures,
                "abort_evidence",
                f"abort reason {reason!r} not supported by recorded evidence",
            )

    if attempted:
        if "exit_code" not in result:
            add_failure(failures, "exit_code_missing", "result.json has no exit_code")
        elif completed and result.get("exit_code") != 0:
            add_failure(failures, "exit_code", f"complete arm exit_code={result.get('exit_code')!r}")

    if completed:
        if ready_event is None:
            add_failure(failures, "ready_missing", "no /health 200 {\"status\":\"ok\"} response")
        else:
            ready_ok = True
            health_events = find_events(client_events, "health")
            for index, health in enumerate(health_events):
                if health.get("auth_header_sent") is not False:
                    add_failure(
                        failures,
                        "health_credentials_sent",
                        f"health event {index} auth_header_sent={health.get('auth_header_sent')!r}",
                    )
                poll_ms = as_float(health.get("poll_ms"))
                if poll_ms is None or abs(poll_ms - float(frozen["ready_poll_ms"])) > 1e-9:
                    add_failure(
                        failures,
                        "health_poll_interval",
                        f"health event {index} poll_ms={health.get('poll_ms')!r} != {frozen['ready_poll_ms']}",
                    )

        if request_event is None:
            add_failure(failures, "request_missing", "no request event")
        else:
            if request_event.get("auth_header_sent") is not True:
                add_failure(failures, "request_auth_missing", "protected request did not send auth header")
            if request_event.get("listener_owner_verified") is not True:
                add_failure(failures, "listener_owner_unverified", "listener ownership not verified before credentials")
            child_pid = result.get("child_pid")
            if request_event.get("listener_owner_pid") != child_pid:
                add_failure(
                    failures,
                    "listener_owner_pid",
                    f"request owner PID {request_event.get('listener_owner_pid')!r} != child PID {child_pid!r}",
                )
            if not is_none_like(request_event.get("competing_pid")):
                add_failure(
                    failures,
                    "listener_competing_pid",
                    f"competing PID {request_event.get('competing_pid')!r}",
                )
            if request_event.get("port") != result.get("port"):
                add_failure(
                    failures,
                    "listener_port",
                    f"request port {request_event.get('port')!r} != result port {result.get('port')!r}",
                )
            if request_event.get("lease") != result.get("lease"):
                add_failure(
                    failures,
                    "listener_lease",
                    f"request lease {request_event.get('lease')!r} != result lease {result.get('lease')!r}",
                )
            listener_owner_ok = not any(
                f["code"].startswith("listener_") for f in failures
            )

        headers_event = find_event(client_events, "headers")
        if headers_event is None:
            add_failure(failures, "headers_missing", "no response headers event")
        else:
            if headers_event.get("status") != 200:
                add_failure(failures, "request_status", f"response status {headers_event.get('status')!r}")
            if headers_event.get("auth_ok") is not True:
                add_failure(failures, "request_auth", "protected request auth not accepted")
            auth_ok = headers_event.get("status") == 200 and headers_event.get("auth_ok") is True

        if t_ready is not None and t_request is not None:
            if abs(dispatch_delta_s) > float(frozen["dispatch_tolerance_ms"]) / 1000.0 + 1e-9:
                add_failure(
                    failures,
                    "dispatch_tolerance",
                    f"request at t_ready{dispatch_delta_s:+.3f}s outside ±{frozen['dispatch_tolerance_ms']} ms",
                )
        elif t_ready is None:
            add_failure(failures, "dispatch_no_ready", "no t_ready for dispatch check")
        else:
            add_failure(failures, "dispatch_no_request", "no t_request for dispatch check")

        if content_event is None:
            add_failure(failures, "first_content_missing", "no non-empty SSE content")
        else:
            if content_event.get("source") != "sse_delta_content":
                add_failure(
                    failures,
                    "first_content_source",
                    f"first content source {content_event.get('source')!r} != 'sse_delta_content'",
                )
            else:
                first_content_ok = True

        if finish_event is None:
            add_failure(failures, "finish_missing", "no finish event")
        else:
            expected_hash = frozen.get("expected_output_hash")
            if expected_hash is not None and finish_event.get("output_hash") != expected_hash:
                add_failure(
                    failures,
                    "output_hash",
                    f"output hash {finish_event.get('output_hash')!r} != {expected_hash!r}",
                )
            if finish_event.get("stop_reason") != frozen.get("expected_stop_reason"):
                add_failure(
                    failures,
                    "stop_reason",
                    f"stop_reason {finish_event.get('stop_reason')!r} != {frozen.get('expected_stop_reason')!r}",
                )
            if finish_event.get("finish_reason") != frozen.get("expected_finish_reason"):
                add_failure(
                    failures,
                    "finish_reason",
                    f"finish_reason {finish_event.get('finish_reason')!r} != {frozen.get('expected_finish_reason')!r}",
                )
            expected_generated = frozen.get("expected_generated_count")
            if expected_generated is not None and finish_event.get("generated_count") != expected_generated:
                add_failure(
                    failures,
                    "generated_count",
                    f"generated_count {finish_event.get('generated_count')!r} != {expected_generated!r}",
                )
            expected_prompt = frozen.get("expected_prompt_tokens")
            if expected_prompt is not None and finish_event.get("prompt_tokens") != expected_prompt:
                add_failure(
                    failures,
                    "prompt_tokens",
                    f"prompt_tokens {finish_event.get('prompt_tokens')!r} != {expected_prompt!r}",
                )
            if finish_event.get("cached_prompt_count") != 0:
                add_failure(
                    failures,
                    "cache_reuse",
                    f"cached_prompt_count {finish_event.get('cached_prompt_count')!r} != 0",
                )
            if finish_event.get("hint") is not False:
                add_failure(failures, "hint", f"hint={finish_event.get('hint')!r}")
            if finish_event.get("prompt_reuse") is not False:
                add_failure(failures, "prompt_reuse", f"prompt_reuse={finish_event.get('prompt_reuse')!r}")
            if finish_event.get("text_only") is True and finish_event.get("text_only_labeled") is not True:
                add_failure(failures, "text_only_unlabeled", "text-only output without label")
            if finish_event.get("token_ids_available") is False and finish_event.get("text_only") is not True:
                add_failure(failures, "token_ids_missing", "token IDs unavailable and output not labeled text-only")
            output_ok = not any(
                f["code"] in {
                    "output_hash", "stop_reason", "finish_reason", "generated_count",
                    "prompt_tokens", "cache_reuse", "hint", "prompt_reuse", "text_only_unlabeled",
                    "token_ids_missing",
                }
                for f in failures
            )

        # Ordering for complete arms.
        ordering = [
            ("t_spawn", t_spawn),
            ("t_tcp_connect", t_tcp_connect),
            ("t_ready", t_ready),
            ("t_request", t_request),
            ("t_first_content", t_first_content),
            ("t_finish", t_finish),
        ]
        if any(value is None for _, value in ordering):
            missing = [name for name, value in ordering if value is None]
            add_failure(failures, "ordering_missing", f"missing timestamps: {', '.join(missing)}")
        else:
            for (name_a, value_a), (name_b, value_b) in zip(ordering, ordering[1:]):
                if value_b < value_a - 1e-9:
                    add_failure(
                        failures,
                        "ordering",
                        f"{name_b} {value_b} < {name_a} {value_a}",
                    )

    # ------------------------------------------------------------------
    # Cooldown against the previous arm.
    # ------------------------------------------------------------------
    if attempted and spawned and previous_end_t is not None and t_spawn is not None:
        if t_spawn - previous_end_t < float(frozen["cooldown_s"]) - 1e-9:
            add_failure(
                failures,
                "cooldown",
                f"t_spawn - previous_end = {t_spawn - previous_end_t:.3f}s < {frozen['cooldown_s']}s",
            )

    # ------------------------------------------------------------------
    # Metrics.
    # ------------------------------------------------------------------
    def delta(a: Optional[float], b: Optional[float]) -> Optional[float]:
        if a is None or b is None:
            return None
        return a - b

    metrics: dict[str, Any] = {
        "spawn_to_first_content": delta(t_first_content, t_spawn),
        "request_to_first_content": delta(t_first_content, t_request),
        "spawn_to_ready": delta(t_ready, t_spawn),
        "ready_to_first_content": delta(t_first_content, t_ready),
        "spawn_to_tcp_connect": delta(t_tcp_connect, t_spawn),
        "spawn_to_offload": delta(t_offload, t_spawn),
        "actual_wait": actual_wait_s,
        "dispatch_delta": dispatch_delta_s,
        "t_abort": t_abort,
    }

    eligible = completed and not residency_info["partial_cold"] and not residency_info["warm_ineligible"]
    if aborted:
        eligible = False

    pre_spawn_cpu_record = last_record_before(preflight, t_spawn, "cpu_c")
    pre_spawn_gpu_record = last_record_before(preflight, t_spawn, "gpu_c")
    observations = {
        "preflight_psi_memory_us_per_s": max_metric(preflight, "memory_some_us_per_s"),
        "preflight_psi_io_us_per_s": max_metric(preflight, "io_some_us_per_s"),
        "preflight_free_vram_min_mib": min_metric(preflight, "free_vram_mib"),
        "pre_spawn_cpu_c": as_float(pre_spawn_cpu_record.get("cpu_c")) if pre_spawn_cpu_record else None,
        "pre_spawn_gpu_c": as_float(pre_spawn_gpu_record.get("gpu_c")) if pre_spawn_gpu_record else None,
        "loading_psi_memory_us_per_s": max_metric(loading_samples, "memory_some_us_per_s"),
        "loading_psi_io_us_per_s": max_metric(loading_samples, "io_some_us_per_s"),
        "request_psi_memory_us_per_s": max_metric(request_samples, "memory_some_us_per_s"),
        "request_psi_io_us_per_s": max_metric(request_samples, "io_some_us_per_s"),
        "cpu_peak_c": max_metric(telemetry, "cpu_c"),
        "gpu_peak_c": max_metric(telemetry, "gpu_c"),
        "free_vram_min_mib": min_metric(telemetry, "free_vram_mib"),
        "probe_max_ms": max_metric(telemetry, "probe_latency_ms"),
        "max_telemetry_gap_ms": max_gap_ms,
    }

    return {
        "arm_id": arm_id,
        "arm_dir": str(arm_dir),
        "order_index": order_index,
        "expected_mapping": expected_mapping,
        "mapping": profile.get("mapping"),
        "cache_state": cache_state,
        "attempted": attempted,
        "spawned": spawned,
        "completed": completed,
        "aborted": aborted,
        "status": status,
        "abort_stage": abort_stage,
        "abort_reason": abort_reason,
        "abort_after_first_content": abort_after_first_content,
        "abort_evidence_ok": abort_evidence_ok,
        "abort_evidence": abort_evidence,
        "t_spawn": t_spawn,
        "t_tcp_connect": t_tcp_connect,
        "t_ready": t_ready,
        "t_offload": t_offload,
        "t_request": t_request,
        "t_first_content": t_first_content,
        "t_finish": t_finish,
        "t_abort": t_abort,
        "t_end": t_finish if completed else t_abort,
        "t_attempt_start": t_attempt_start,
        "t_cleanup_end": t_cleanup_end,
        "setup_s": setup_s,
        "arm_elapsed_s": arm_elapsed_s,
        "metrics": metrics,
        "residency": residency_info,
        "cleanup_ok": cleanup_ok,
        "eligible": eligible,
        "ready_ok": ready_ok,
        "listener_owner_ok": listener_owner_ok,
        "auth_ok": auth_ok,
        "first_content_ok": first_content_ok,
        "output_ok": output_ok,
        "max_telemetry_gap_ms": max_gap_ms,
        "observations": observations,
        "failures": failures,
        "warnings": warnings,
    }


def score_series(series_dir: Path) -> dict[str, Any]:
    series_path = series_dir / "series.json"
    series = read_json(series_path)
    if not isinstance(series, dict):
        raise ScorerError(f"{series_path}: missing or invalid series.json")
    arms = series.get("arms")
    order = series.get("order")
    if not isinstance(arms, list) or not arms:
        raise ScorerError("series.json: arms must be a non-empty list")
    if not isinstance(order, list) or len(order) != len(arms):
        raise ScorerError("series.json: order must match arms length")
    series_kind = series.get("series_kind", "S1")
    frozen = dict(DEFAULTS)
    ignored_frozen_overrides: list[dict[str, Any]] = []
    if isinstance(series.get("frozen"), dict):
        for key, value in series["frozen"].items():
            if key in IMMUTABLE_LIMITS:
                if value != DEFAULTS[key]:
                    ignored_frozen_overrides.append(
                        {
                            "key": key,
                            "requested": value,
                            "effective": DEFAULTS[key],
                        }
                    )
                continue
            frozen[key] = value

    arm_results: list[dict[str, Any]] = []
    previous_end_t: Optional[float] = None
    for index, arm_name in enumerate(arms):
        arm_dir = series_dir / str(arm_name)
        result = score_arm(
            arm_dir=arm_dir,
            arm_name=str(arm_name),
            series=series,
            frozen=frozen,
            order_index=index,
            expected_mapping=str(order[index]),
            previous_end_t=previous_end_t,
        )
        arm_results.append(result)
        if result.get("t_end") is not None:
            previous_end_t = result["t_end"]

    attempted = [a for a in arm_results if a["attempted"]]
    spawned = [a for a in arm_results if a["spawned"]]
    completed = [a for a in arm_results if a["completed"]]
    aborted = [a for a in arm_results if a["aborted"]]
    pre_spawn_aborts = [a for a in aborted if a["abort_stage"] == "pre_spawn"]
    post_spawn_aborts = [a for a in aborted if a["abort_stage"] == "post_spawn"]
    post_content_aborts = [a for a in aborted if a.get("abort_after_first_content")]
    failed = [a for a in attempted if a["failures"]]
    gate_failed = [
        a for a in attempted
        if any(f["code"] not in {"partial_cold", "warm_ineligible"} for f in a["failures"])
    ]
    partial_cold = [a for a in attempted if a["residency"].get("partial_cold")]
    cleanup_failures = [a for a in attempted if not a["cleanup_ok"]]
    setup_over_30s = [a for a in attempted if any(f["code"] == "setup_over_30s" for f in a["failures"])]
    arm_cap_failures = [a for a in attempted if any(f["code"] == "arm_cap" for f in a["failures"])]
    arm_window_failures = [
        a for a in attempted
        if any(
            f["code"] in {
                "arm_before_series_start", "arm_after_series_end",
                "cleanup_before_arm_end", "cleanup_after_series_end",
                "cleanup_end_missing",
            }
            for f in a["failures"]
        )
    ]

    attempted_count = len(attempted)
    abort_rate = (len(aborted) / attempted_count) if attempted_count else 0.0

    # Series budget: setup, arms, and cooldowns share the same 720 s window.
    series_failures: list[dict[str, Any]] = []
    t_start = as_float(series.get("t_start"))
    t_end = as_float(series.get("t_end"))
    series_elapsed_s: Optional[float] = None
    within_budget: Optional[bool] = None
    if t_start is None or t_end is None:
        add_failure(series_failures, "series_budget_missing", "series.json needs t_start and t_end")
    else:
        series_elapsed_s = t_end - t_start
        if series_elapsed_s < 0:
            add_failure(series_failures, "series_budget_negative", f"series elapsed {series_elapsed_s:.3f}s < 0")
        elif series_elapsed_s > float(frozen["series_budget_s"]) + 1e-9:
            add_failure(
                series_failures,
                "series_budget",
                f"series elapsed {series_elapsed_s:.3f}s > {frozen['series_budget_s']}s",
            )
        within_budget = series_elapsed_s <= float(frozen["series_budget_s"]) + 1e-9

    # Paired contrasts for S1 ABBA/BAAB.
    paired_contrasts: list[dict[str, Any]] = []
    abba_ok = False
    if series_kind == "S1" and len(arm_results) == 4:
        if order == ["stock", "demand", "demand", "stock"]:
            abba_ok = True
            pairs = [(0, 1), (3, 2)]
        elif order == ["demand", "stock", "stock", "demand"]:
            abba_ok = True
            pairs = [(1, 0), (2, 3)]
        else:
            pairs = []
        for stock_idx, demand_idx in pairs:
            stock_arm = arm_results[stock_idx]
            demand_arm = arm_results[demand_idx]
            stock_t = stock_arm["metrics"].get("spawn_to_first_content")
            demand_t = demand_arm["metrics"].get("spawn_to_first_content")
            stock_req = stock_arm["metrics"].get("request_to_first_content")
            demand_req = demand_arm["metrics"].get("request_to_first_content")
            paired_contrasts.append(
                {
                    "stock_arm": stock_arm["arm_id"],
                    "demand_arm": demand_arm["arm_id"],
                    "stock_spawn_to_first_content": stock_t,
                    "demand_spawn_to_first_content": demand_t,
                    "delta_demand_minus_stock": (demand_t - stock_t) if (stock_t is not None and demand_t is not None) else None,
                    "pct_demand_minus_stock": ((demand_t - stock_t) / stock_t * 100.0) if (stock_t not in (None, 0) and demand_t is not None) else None,
                    "stock_request_to_first_content": stock_req,
                    "demand_request_to_first_content": demand_req,
                    "delta_request_demand_minus_stock": (demand_req - stock_req) if (stock_req is not None and demand_req is not None) else None,
                }
            )

    # Verdict.
    if attempted_count == 0:
        verdict = "empty"
        speed_verdict = None
        reason = "no attempted arms"
    elif post_content_aborts:
        verdict = "failed"
        speed_verdict = None
        reason = "abort after first content is a gate failure"
    elif aborted:
        verdict = "censored"
        speed_verdict = None
        reason = "aborted series; no speed verdict"
    elif gate_failed or series_failures:
        verdict = "failed"
        speed_verdict = None
        reason = "one or more arms or the series budget failed gates/correctness"
    elif any(not a["eligible"] for a in attempted):
        verdict = "ineligible"
        speed_verdict = None
        reason = "per-shard residency eligibility failed"
    elif series_kind != "S1":
        verdict = "attribution_only"
        speed_verdict = None
        reason = "S2/S3/S4 attribution series; no S1 speed verdict"
    elif not abba_ok:
        verdict = "unresolved"
        speed_verdict = None
        reason = "S1 order is not ABBA/BAAB"
    else:
        deltas = [p["delta_demand_minus_stock"] for p in paired_contrasts]
        if any(d is None for d in deltas):
            verdict = "unresolved"
            speed_verdict = None
            reason = "paired contrast unavailable"
        elif all(d < 0 for d in deltas):
            verdict = "positive_screen"
            speed_verdict = "favor_demand"
            reason = "both ABBA orders favor demand mapping"
        elif all(d > 0 for d in deltas):
            verdict = "negative"
            speed_verdict = "favor_stock"
            reason = "both ABBA orders favor stock mapping"
        else:
            verdict = "unresolved"
            speed_verdict = None
            reason = "mixed paired orders"

    return {
        "series_id": series.get("series_id"),
        "series_kind": series_kind,
        "order": order,
        "frozen": frozen,
        "ignored_frozen_overrides": ignored_frozen_overrides,
        "arms": arm_results,
        "summary": {
            "planned_arms": len(arms),
            "attempted_arms": attempted_count,
            "spawned_arms": len(spawned),
            "completed_arms": len(completed),
            "aborted_arms": len(aborted),
            "pre_spawn_aborts": len(pre_spawn_aborts),
            "post_spawn_aborts": len(post_spawn_aborts),
            "post_content_aborts": len(post_content_aborts),
            "failed_arms": len(failed),
            "gate_failed_arms": len(gate_failed),
            "partial_cold_arms": len(partial_cold),
            "cleanup_failures": len(cleanup_failures),
            "setup_over_30s_arms": len(setup_over_30s),
            "arm_cap_failures": len(arm_cap_failures),
            "arm_window_failures": len(arm_window_failures),
            "abort_rate": abort_rate,
            "abort_rate_denominator": "attempted_arms",
            "attempted_arm_ids": [a["arm_id"] for a in attempted],
            "spawned_arm_ids": [a["arm_id"] for a in spawned],
            "completed_arm_ids": [a["arm_id"] for a in completed],
            "aborted_arm_ids": [a["arm_id"] for a in aborted],
            "pre_spawn_abort_ids": [a["arm_id"] for a in pre_spawn_aborts],
            "post_spawn_abort_ids": [a["arm_id"] for a in post_spawn_aborts],
            "post_content_abort_ids": [a["arm_id"] for a in post_content_aborts],
            "arm_window_failure_ids": [a["arm_id"] for a in arm_window_failures],
            "series_failures": series_failures,
            "series_elapsed_s": series_elapsed_s,
            "series_budget_s": frozen["series_budget_s"],
            "within_budget": within_budget,
        },
        "paired_contrasts": paired_contrasts,
        "verdict": verdict,
        "speed_verdict": speed_verdict,
        "verdict_reason": reason,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Offline scorer for R119 cold-start design")
    parser.add_argument("--series-dir", required=True, type=Path, help="series directory")
    parser.add_argument("--json", action="store_true", help="emit JSON (default)")
    args = parser.parse_args(argv)
    try:
        result = score_series(args.series_dir)
    except ScorerError as exc:
        print(f"scorer error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
