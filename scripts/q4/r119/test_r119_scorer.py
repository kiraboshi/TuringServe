#!/usr/bin/env python3
"""Synthetic failure tests for the R119 offline scorer.

Run from this directory:
    python3 -m unittest -v test_r119_scorer.py

No model, GPU, cache eviction, or server launch is used.  Every test builds a
small series directory under a temporary path and mutates recorded evidence.
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r119_scorer as scorer


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def find_event(events: list[dict], name: str) -> dict:
    for event in events:
        if event.get("event") == name:
            return event
    raise AssertionError(f"event {name!r} not found")


def guard_fields() -> dict:
    return {
        "ac_power": True,
        "gpu_lock": True,
        "port_clear": True,
        "lease_clear": True,
        "throttle": "none",
        "clock_mhz": 1800.0,
        "competing_pid": None,
        "fan": "auto",
    }


def make_series(
    root: Path,
    order: tuple[str, ...] = ("stock", "demand", "demand", "stock"),
    demand_faster: bool = True,
    cache_state: str = "cold",
    series_kind: str = "S1",
) -> dict:
    """Create a valid synthetic series and return its metadata."""
    arms = [f"arm-{i}" for i in range(len(order))]
    t_end = (len(order) - 1) * 100.0 + 14.0
    frozen = {
        "expected_model": "Qwen4-35B-A3B-UD-Q2_K_XL",
        "expected_build_commit": "3e2819f",
        "expected_prompt_hash": "prompt-sha",
        "expected_max_tokens": 2048,
        "expected_project": 2,
        "expected_hint": False,
        "expected_cache": False,
        "expected_fan_policy": "auto",
        "expected_output_hash": "out-sha",
        "expected_stop_reason": "stop",
        "expected_finish_reason": "stop",
        "expected_generated_count": 10,
        "expected_prompt_tokens": 100,
        "expected_mapping_env": "TURINGSERVE_Q4_DEMAND_MAP",
        "expected_shards": [{"name": "shard-0", "bytes": 1_000_000_000}],
    }
    series = {
        "series_id": "s1-synthetic",
        "series_kind": series_kind,
        "order": list(order),
        "arms": arms,
        "t_start": 0.0,
        "t_end": t_end,
        "frozen": frozen,
    }
    write_json(root / "series.json", series)

    for index, mapping in enumerate(order):
        arm_dir = root / arms[index]
        arm_dir.mkdir(parents=True, exist_ok=True)
        base_t = index * 100.0
        t_attempt_start = base_t
        t_spawn = base_t + 10.0
        ready_offset = 1.5 if (mapping == "demand" and demand_faster) else 2.0
        t_ready = t_spawn + ready_offset
        t_request = t_ready + 0.5
        t_first_content = t_request + 0.5
        t_finish = t_first_content + 0.5
        t_tcp_connect = t_spawn + 0.1
        t_offload = t_spawn + 1.0
        child_pid = 1000 + index
        port = 8080
        lease = f"lease-{index}"

        profile = {
            "arm_id": arms[index],
            "mapping": mapping,
            "cache_state": cache_state,
            "order_index": index,
            "model": frozen["expected_model"],
            "build_commit": frozen["expected_build_commit"],
            "prompt_hash": frozen["expected_prompt_hash"],
            "max_tokens": frozen["expected_max_tokens"],
            "project": frozen["expected_project"],
            "hint": frozen["expected_hint"],
            "cache": frozen["expected_cache"],
            "fan_policy": frozen["expected_fan_policy"],
            "env": {
                frozen["expected_mapping_env"]: "1" if mapping == "demand" else "0",
            },
        }
        write_json(arm_dir / "profile.json", profile)

        preflight = []
        for sample in range(11):
            preflight.append(
                {
                    "t": base_t + 0.5 * sample,
                    "phase": "cpu_ready",
                    "cpu_c": 50.0,
                    "gpu_c": 50.0,
                    "free_vram_mib": 8000.0,
                    "memory_some_us_per_s": 1000.0,
                    "io_some_us_per_s": 2000.0,
                    **guard_fields(),
                }
            )
        preflight.append(
            {
                "t": base_t + 9.5,
                "phase": "pre_spawn",
                "cpu_c": 50.0,
                "gpu_c": 50.0,
                "free_vram_mib": 8000.0,
                "memory_some_us_per_s": 1000.0,
                "io_some_us_per_s": 2000.0,
                **guard_fields(),
            }
        )
        write_jsonl(arm_dir / "preflight.jsonl", preflight)

        telemetry = []
        sample_t = t_spawn
        while sample_t <= t_finish + 1e-9:
            if sample_t < t_ready:
                phase = "loading"
                memory_some = 100000.0
                io_some = 100000.0
            elif sample_t < t_first_content:
                phase = "request"
                memory_some = 1000.0
                io_some = 2000.0
            else:
                phase = "post"
                memory_some = 1000.0
                io_some = 2000.0
            telemetry.append(
                {
                    "t": sample_t,
                    "phase": phase,
                    "cpu_c": 60.0,
                    "gpu_c": 55.0,
                    "free_vram_mib": 8000.0,
                    "probe_latency_ms": 10.0,
                    "memory_some_us_per_s": memory_some,
                    "io_some_us_per_s": io_some,
                    **guard_fields(),
                }
            )
            sample_t += 0.25
        write_jsonl(arm_dir / "telemetry.jsonl", telemetry)

        write_jsonl(
            arm_dir / "server.log",
            [
                {"t": t_spawn, "event": "spawn"},
                {"t": t_ready, "event": "ready"},
                {"t": t_offload, "event": "offload"},
            ],
        )

        client = [
            {
                "event": "health",
                "t": t_ready - 0.5,
                "status": 503,
                "body": {"status": "loading"},
                "auth_header_sent": False,
                "poll_ms": 50.0,
            },
            {
                "event": "health",
                "t": t_ready,
                "status": 200,
                "body": {"status": "ok"},
                "auth_header_sent": False,
                "poll_ms": 50.0,
            },
            {"event": "tcp_connect", "t": t_tcp_connect},
            {
                "event": "request",
                "t": t_request,
                "auth_header_sent": True,
                "listener_owner_verified": True,
                "listener_owner_pid": child_pid,
                "competing_pid": None,
                "port": port,
                "lease": lease,
            },
            {
                "event": "headers",
                "t": t_request + 0.05,
                "status": 200,
                "auth_ok": True,
            },
            {
                "event": "first_content",
                "t": t_first_content,
                "content": "hello",
                "source": "sse_delta_content",
            },
            {
                "event": "finish",
                "t": t_finish,
                "output_hash": frozen["expected_output_hash"],
                "stop_reason": frozen["expected_stop_reason"],
                "finish_reason": frozen["expected_finish_reason"],
                "generated_count": frozen["expected_generated_count"],
                "prompt_tokens": frozen["expected_prompt_tokens"],
                "cached_prompt_count": 0,
                "hint": False,
                "prompt_reuse": False,
                "text_only": False,
                "token_ids_available": True,
            },
        ]
        write_jsonl(arm_dir / "client.jsonl", client)

        result = {
            "attempted": True,
            "spawned": True,
            "completed": True,
            "exit_code": 0,
            "abort_reason": None,
            "abort_stage": None,
            "t_attempt_start": t_attempt_start,
            "t_spawn": t_spawn,
            "t_abort": None,
            "t_cleanup_end": t_finish + 0.5,
            "child_pid": child_pid,
            "port": port,
            "lease": lease,
            "cleanup": {
                "process_exit": True,
                "port_clear": True,
                "lease_clear": True,
                "keys_clear": True,
                "fan_restored": True,
                "no_leftover_model": True,
            },
        }
        write_json(arm_dir / "result.json", result)

        if cache_state == "cold":
            residency = {
                "cache_state": "cold",
                "psi_wait_end_t": base_t + 9.0,
                "residency_check_t": base_t + 9.6,
                "shards": [
                    {
                        "name": "shard-0",
                        "bytes": 1_000_000_000,
                        "resident_bytes": 10_000_000,
                    }
                ],
                "command": "synthetic",
                "cached": "synthetic",
                "mem_available": "synthetic",
                "psi": {"memory_some_us_per_s": 1000.0, "io_some_us_per_s": 2000.0},
            }
            write_json(arm_dir / "eviction.json", residency)
        else:
            residency = {
                "cache_state": "warm",
                "psi_wait_end_t": base_t + 9.0,
                "residency_check_t": base_t + 9.6,
                "shards": [
                    {
                        "name": "shard-0",
                        "bytes": 1_000_000_000,
                        "resident_bytes": 960_000_000,
                    }
                ],
                "command": "synthetic",
                "cached": "synthetic",
                "mem_available": "synthetic",
                "psi": {"memory_some_us_per_s": 1000.0, "io_some_us_per_s": 2000.0},
            }
            write_json(arm_dir / "warm.json", residency)

    return series


def update_result(root: Path, arm: int, **changes) -> None:
    path = root / f"arm-{arm}" / "result.json"
    result = read_json(path)
    result.update(changes)
    write_json(path, result)


def update_client_event(root: Path, arm: int, name: str, **changes) -> None:
    path = root / f"arm-{arm}" / "client.jsonl"
    events = read_jsonl(path)
    event = find_event(events, name)
    event.update(changes)
    write_jsonl(path, events)


def update_client_events(root: Path, arm: int, name: str, changes: dict) -> None:
    path = root / f"arm-{arm}" / "client.jsonl"
    events = read_jsonl(path)
    for event in events:
        if event.get("event") == name:
            event.update(changes)
    write_jsonl(path, events)


def remove_client_event(root: Path, arm: int, name: str) -> None:
    path = root / f"arm-{arm}" / "client.jsonl"
    events = [e for e in read_jsonl(path) if e.get("event") != name]
    write_jsonl(path, events)


def update_telemetry(root: Path, arm: int, predicate, **changes) -> None:
    path = root / f"arm-{arm}" / "telemetry.jsonl"
    records = read_jsonl(path)
    for record in records:
        if predicate(record):
            record.update(changes)
    write_jsonl(path, records)


def update_preflight(root: Path, arm: int, predicate, **changes) -> None:
    path = root / f"arm-{arm}" / "preflight.jsonl"
    records = read_jsonl(path)
    for record in records:
        if predicate(record):
            record.update(changes)
    write_jsonl(path, records)


def make_pre_spawn_abort(root: Path, arm: int = 0) -> None:
    arm_dir = root / f"arm-{arm}"
    result = read_json(arm_dir / "result.json")
    t_attempt_start = result["t_attempt_start"]
    t_abort = t_attempt_start + 5.0
    result.update(
        {
            "attempted": True,
            "spawned": False,
            "completed": False,
            "exit_code": None,
            "abort_reason": "preflight_psi_memory",
            "abort_stage": "pre_spawn",
            "t_spawn": None,
            "t_abort": t_abort,
            "t_cleanup_end": t_abort + 0.5,
        }
    )
    write_json(arm_dir / "result.json", result)
    write_jsonl(arm_dir / "server.log", [])
    update_preflight(root, arm, lambda r: True, memory_some_us_per_s=20000.0)


def make_post_spawn_abort(root: Path, arm: int = 1) -> None:
    arm_dir = root / f"arm-{arm}"
    result = read_json(arm_dir / "result.json")
    t_spawn = result["t_spawn"]
    result.update(
        {
            "attempted": True,
            "spawned": True,
            "completed": False,
            "exit_code": None,
            "abort_reason": "probe_timeout_350ms",
            "abort_stage": "post_spawn",
            "t_abort": t_spawn + 2.0,
            "t_cleanup_end": t_spawn + 2.5,
        }
    )
    write_json(arm_dir / "result.json", result)
    update_telemetry(root, arm, lambda r: r.get("phase") == "loading", probe_latency_ms=400.0)


class R119ScorerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def score(self) -> dict:
        return scorer.score_series(self.root)

    def test_clean_abba_positive_screen(self) -> None:
        make_series(self.root)
        result = self.score()
        self.assertEqual(result["verdict"], "positive_screen")
        self.assertEqual(result["speed_verdict"], "favor_demand")
        self.assertEqual(result["summary"]["attempted_arms"], 4)
        self.assertEqual(result["summary"]["spawned_arms"], 4)
        self.assertEqual(result["summary"]["completed_arms"], 4)
        self.assertEqual(result["summary"]["abort_rate"], 0.0)
        self.assertEqual(result["summary"]["failed_arms"], 0)
        self.assertEqual(result["summary"]["within_budget"], True)
        self.assertEqual(len(result["paired_contrasts"]), 2)
        for pair in result["paired_contrasts"]:
            self.assertAlmostEqual(pair["delta_demand_minus_stock"], -0.5, places=6)
        arm0 = result["arms"][0]
        arm1 = result["arms"][1]
        self.assertAlmostEqual(arm0["metrics"]["spawn_to_first_content"], 3.0, places=6)
        self.assertAlmostEqual(arm1["metrics"]["spawn_to_first_content"], 2.5, places=6)
        self.assertAlmostEqual(arm0["metrics"]["actual_wait"], 0.5, places=6)
        self.assertEqual(arm0["failures"], [])

    def test_clean_baab_positive_screen(self) -> None:
        make_series(self.root, order=("demand", "stock", "stock", "demand"))
        result = self.score()
        self.assertEqual(result["verdict"], "positive_screen")
        self.assertEqual(result["speed_verdict"], "favor_demand")
        self.assertEqual(len(result["paired_contrasts"]), 2)

    def test_wrong_order_is_unresolved(self) -> None:
        make_series(self.root, order=("stock", "stock", "demand", "demand"))
        result = self.score()
        self.assertEqual(result["verdict"], "unresolved")
        self.assertIsNone(result["speed_verdict"])

    def test_mixed_pairs_is_unresolved(self) -> None:
        make_series(self.root)
        # Make the second demand arm slower than its stock pair.
        arm_dir = self.root / "arm-2"
        events = read_jsonl(arm_dir / "client.jsonl")
        content = find_event(events, "first_content")
        finish = find_event(events, "finish")
        content["t"] += 1.0
        finish["t"] += 1.0
        write_jsonl(arm_dir / "client.jsonl", events)
        update_result(self.root, 2, t_cleanup_end=215.0)
        result = self.score()
        self.assertEqual(result["verdict"], "unresolved")
        self.assertIsNone(result["speed_verdict"])
        deltas = [p["delta_demand_minus_stock"] for p in result["paired_contrasts"]]
        self.assertTrue(any(d < 0 for d in deltas))
        self.assertTrue(any(d > 0 for d in deltas))

    def test_pre_spawn_abort_counts_attempted_and_has_no_spawn_metric(self) -> None:
        make_series(self.root)
        make_pre_spawn_abort(self.root, 0)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertEqual(arm0["status"], "pre_spawn_abort")
        self.assertIsNone(arm0["t_spawn"])
        self.assertIsNone(arm0["metrics"]["spawn_to_first_content"])
        self.assertEqual(result["summary"]["attempted_arms"], 4)
        self.assertEqual(result["summary"]["spawned_arms"], 3)
        self.assertEqual(result["summary"]["completed_arms"], 3)
        self.assertEqual(result["summary"]["aborted_arms"], 1)
        self.assertEqual(result["summary"]["pre_spawn_aborts"], 1)
        self.assertAlmostEqual(result["summary"]["abort_rate"], 0.25, places=6)
        self.assertEqual(result["verdict"], "censored")
        self.assertIsNone(result["speed_verdict"])

    def test_pre_spawn_abort_cleanup_still_checked(self) -> None:
        make_series(self.root)
        make_pre_spawn_abort(self.root, 0)
        update_result(self.root, 0, cleanup={"process_exit": True, "port_clear": False})
        result = self.score()
        arm0 = result["arms"][0]
        self.assertFalse(arm0["cleanup_ok"])
        self.assertIn("cleanup", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["summary"]["cleanup_failures"], 1)
        self.assertEqual(result["verdict"], "censored")

    def test_post_spawn_abort_is_censored(self) -> None:
        make_series(self.root)
        make_post_spawn_abort(self.root, 1)
        result = self.score()
        arm1 = result["arms"][1]
        self.assertEqual(arm1["status"], "post_spawn_abort")
        self.assertEqual(arm1["abort_stage"], "post_spawn")
        self.assertEqual(result["summary"]["post_spawn_aborts"], 1)
        self.assertEqual(result["summary"]["attempted_arms"], 4)
        self.assertAlmostEqual(result["summary"]["abort_rate"], 0.25, places=6)
        self.assertEqual(result["verdict"], "censored")
        self.assertIsNone(result["speed_verdict"])

    def test_partial_cold_by_percent_is_ineligible(self) -> None:
        make_series(self.root)
        path = self.root / "arm-0" / "eviction.json"
        residency = read_json(path)
        residency["shards"][0]["resident_bytes"] = 60_000_000  # 6%
        write_json(path, residency)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertTrue(arm0["residency"]["partial_cold"])
        self.assertFalse(arm0["eligible"])
        self.assertIn("partial_cold", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["summary"]["partial_cold_arms"], 1)
        self.assertEqual(result["verdict"], "ineligible")
        self.assertIsNone(result["speed_verdict"])

    def test_partial_cold_by_mib_is_ineligible(self) -> None:
        make_series(self.root)
        series_path = self.root / "series.json"
        series = read_json(series_path)
        series["frozen"]["expected_shards"] = [{"name": "shard-0", "bytes": 10_000_000_000}]
        write_json(series_path, series)
        for arm in range(4):
            path = self.root / f"arm-{arm}" / "eviction.json"
            residency = read_json(path)
            residency["shards"][0]["bytes"] = 10_000_000_000
            if arm == 0:
                residency["shards"][0]["resident_bytes"] = 300 * 1024 * 1024  # 3%, but >256 MiB
            write_json(path, residency)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertTrue(arm0["residency"]["partial_cold"])
        self.assertIn("partial_cold", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["verdict"], "ineligible")

    def test_dispatch_outside_tolerance_fails(self) -> None:
        make_series(self.root)
        arm_dir = self.root / "arm-0"
        events = read_jsonl(arm_dir / "client.jsonl")
        request = find_event(events, "request")
        headers = find_event(events, "headers")
        request["t"] += 0.11
        headers["t"] += 0.11
        write_jsonl(arm_dir / "client.jsonl", events)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertAlmostEqual(arm0["metrics"]["actual_wait"], 0.61, places=6)
        self.assertIn("dispatch_tolerance", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["verdict"], "failed")

    def test_dispatch_at_tolerance_retains_actual_wait(self) -> None:
        make_series(self.root)
        arm_dir = self.root / "arm-0"
        events = read_jsonl(arm_dir / "client.jsonl")
        request = find_event(events, "request")
        headers = find_event(events, "headers")
        request["t"] += 0.10
        headers["t"] += 0.10
        write_jsonl(arm_dir / "client.jsonl", events)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertAlmostEqual(arm0["metrics"]["actual_wait"], 0.6, places=6)
        self.assertAlmostEqual(arm0["metrics"]["dispatch_delta"], 0.1, places=6)
        self.assertNotIn("dispatch_tolerance", [f["code"] for f in arm0["failures"]])

    def test_request_psi_failure(self) -> None:
        make_series(self.root)
        update_telemetry(
            self.root,
            0,
            lambda r: r.get("phase") == "request",
            memory_some_us_per_s=20000.0,
        )
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("request_psi_memory", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["verdict"], "failed")

    def test_loading_psi_failure(self) -> None:
        make_series(self.root)
        update_telemetry(
            self.root,
            0,
            lambda r: r.get("phase") == "loading",
            memory_some_us_per_s=700000.0,
        )
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("loading_psi_memory", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["verdict"], "failed")

    def test_output_hash_mismatch(self) -> None:
        make_series(self.root)
        update_client_event(self.root, 0, "finish", output_hash="bad-hash")
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("output_hash", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["verdict"], "failed")

    def test_cache_reuse_fails(self) -> None:
        make_series(self.root)
        update_client_event(self.root, 0, "finish", cached_prompt_count=1)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("cache_reuse", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["verdict"], "failed")

    def test_token_id_fallback_fails(self) -> None:
        make_series(self.root)
        update_client_event(self.root, 0, "first_content", source="token_id")
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("first_content_source", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["verdict"], "failed")

    def test_telemetry_gap_fails(self) -> None:
        make_series(self.root)
        path = self.root / "arm-0" / "telemetry.jsonl"
        records = read_jsonl(path)
        # Remove two consecutive samples to create a 0.75 s gap (>0.55 s).
        del records[2:4]
        write_jsonl(path, records)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("telemetry_gap", [f["code"] for f in arm0["failures"]])
        self.assertNotIn("watchdog", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["verdict"], "failed")

    def test_watchdog_gap_fails(self) -> None:
        make_series(self.root)
        path = self.root / "arm-0" / "telemetry.jsonl"
        records = read_jsonl(path)
        del records[2:6]  # 1.25 s gap
        write_jsonl(path, records)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("watchdog", [f["code"] for f in arm0["failures"]])
        self.assertIn("telemetry_gap", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["verdict"], "failed")

    def test_probe_cap_fails(self) -> None:
        make_series(self.root)
        update_telemetry(self.root, 0, lambda r: r.get("phase") == "loading", probe_latency_ms=400.0)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("probe_cap", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["verdict"], "failed")

    def test_readiness_503_then_200_uses_200(self) -> None:
        make_series(self.root)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertTrue(arm0["ready_ok"])
        self.assertAlmostEqual(arm0["t_ready"], 12.0, places=6)
        self.assertAlmostEqual(arm0["metrics"]["spawn_to_ready"], 2.0, places=6)

    def test_readiness_401_is_not_ready(self) -> None:
        make_series(self.root)
        path = self.root / "arm-0" / "client.jsonl"
        events = read_jsonl(path)
        for event in events:
            if event.get("event") == "health" and event.get("status") == 200:
                event["status"] = 401
        write_jsonl(path, events)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("ready_missing", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["verdict"], "failed")

    def test_readiness_wrong_body_is_not_ready(self) -> None:
        make_series(self.root)
        path = self.root / "arm-0" / "client.jsonl"
        events = read_jsonl(path)
        for event in events:
            if event.get("event") == "health" and event.get("status") == 200:
                event["body"] = {"status": "starting"}
        write_jsonl(path, events)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("ready_missing", [f["code"] for f in arm0["failures"]])

    def test_health_credentials_fail(self) -> None:
        make_series(self.root)
        update_client_events(self.root, 0, "health", {"auth_header_sent": True})
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("health_credentials_sent", [f["code"] for f in arm0["failures"]])

    def test_listener_owner_mismatch_fails(self) -> None:
        make_series(self.root)
        update_client_event(self.root, 0, "request", listener_owner_pid=9999)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("listener_owner_pid", [f["code"] for f in arm0["failures"]])

    def test_listener_owner_unverified_fails(self) -> None:
        make_series(self.root)
        update_client_event(self.root, 0, "request", listener_owner_verified=False)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("listener_owner_unverified", [f["code"] for f in arm0["failures"]])

    def test_protected_auth_401_fails(self) -> None:
        make_series(self.root)
        update_client_event(self.root, 0, "headers", status=401, auth_ok=False)
        result = self.score()
        arm0 = result["arms"][0]
        codes = [f["code"] for f in arm0["failures"]]
        self.assertIn("request_status", codes)
        self.assertIn("request_auth", codes)

    def test_pre_spawn_cpu_threshold_fails(self) -> None:
        make_series(self.root)
        update_preflight(self.root, 0, lambda r: r.get("phase") == "pre_spawn", cpu_c=80.0)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("pre_spawn_cpu", [f["code"] for f in arm0["failures"]])

    def test_preflight_guard_fails(self) -> None:
        make_series(self.root)
        update_preflight(self.root, 0, lambda r: r.get("phase") == "cpu_ready", ac_power=False)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("preflight_guard", [f["code"] for f in arm0["failures"]])

    def test_readiness_cpu_samples_and_gap_fail(self) -> None:
        make_series(self.root)
        path = self.root / "arm-0" / "preflight.jsonl"
        records = read_jsonl(path)
        cpu_ready = [r for r in records if r.get("phase") == "cpu_ready"]
        # Drop one sample: 10 samples and a 1.0 s gap.
        records.remove(cpu_ready[5])
        write_jsonl(path, records)
        result = self.score()
        arm0 = result["arms"][0]
        codes = [f["code"] for f in arm0["failures"]]
        self.assertIn("cpu_readiness_samples", codes)
        self.assertIn("cpu_readiness_gap", codes)

    def test_preflight_free_vram_fails(self) -> None:
        make_series(self.root)
        update_preflight(self.root, 0, lambda r: True, free_vram_mib=7000.0)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("preflight_free_vram", [f["code"] for f in arm0["failures"]])

    def test_cooldown_fails(self) -> None:
        make_series(self.root)
        # Move arm 0's finish close to arm 1's spawn.
        arm_dir = self.root / "arm-0"
        events = read_jsonl(arm_dir / "client.jsonl")
        find_event(events, "finish")["t"] = 100.0
        write_jsonl(arm_dir / "client.jsonl", events)
        result = self.score()
        arm1 = result["arms"][1]
        self.assertIn("cooldown", [f["code"] for f in arm1["failures"]])

    def test_cleanup_missing_on_complete_fails(self) -> None:
        make_series(self.root)
        update_result(self.root, 0, cleanup={"process_exit": True})
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("cleanup", [f["code"] for f in arm0["failures"]])

    def test_missing_output_hash_fails(self) -> None:
        make_series(self.root)
        path = self.root / "arm-0" / "client.jsonl"
        events = read_jsonl(path)
        del find_event(events, "finish")["output_hash"]
        write_jsonl(path, events)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("output_hash", [f["code"] for f in arm0["failures"]])

    def test_series_budget_fails(self) -> None:
        make_series(self.root)
        series = read_json(self.root / "series.json")
        series["t_end"] = 800.0
        write_json(self.root / "series.json", series)
        result = self.score()
        self.assertEqual(result["verdict"], "failed")
        self.assertIn("series_budget", [f["code"] for f in result["summary"]["series_failures"]])

    def test_arm_window_outside_series_end_fails(self) -> None:
        make_series(self.root)
        series = read_json(self.root / "series.json")
        series["t_end"] = 1.0
        write_json(self.root / "series.json", series)
        result = self.score()
        self.assertEqual(result["verdict"], "failed")
        codes = [f["code"] for f in result["arms"][0]["failures"]]
        self.assertIn("arm_after_series_end", codes)
        self.assertIn("cleanup_after_series_end", codes)

    def test_arm_window_before_series_start_fails(self) -> None:
        make_series(self.root)
        series = read_json(self.root / "series.json")
        series["t_start"] = 300.0
        write_json(self.root / "series.json", series)
        result = self.score()
        self.assertEqual(result["verdict"], "failed")
        codes = [f["code"] for f in result["arms"][0]["failures"]]
        self.assertIn("arm_before_series_start", codes)

    def test_immutable_series_budget_override(self) -> None:
        make_series(self.root)
        series = read_json(self.root / "series.json")
        series["t_end"] = 800.0
        series["frozen"]["series_budget_s"] = 900.0
        write_json(self.root / "series.json", series)
        result = self.score()
        self.assertEqual(result["frozen"]["series_budget_s"], 720.0)
        self.assertIn(
            "series_budget_s",
            [item["key"] for item in result["ignored_frozen_overrides"]],
        )
        self.assertEqual(result["verdict"], "failed")
        self.assertIn("series_budget", [f["code"] for f in result["summary"]["series_failures"]])

    def test_immutable_arm_cap_override(self) -> None:
        make_series(self.root)
        series = read_json(self.root / "series.json")
        series["t_start"] = -200.0
        series["frozen"]["arm_cap_s"] = 999.0
        write_json(self.root / "series.json", series)
        update_result(self.root, 0, t_attempt_start=-170.0)
        result = self.score()
        self.assertEqual(result["frozen"]["arm_cap_s"], 180.0)
        arm0 = result["arms"][0]
        self.assertIn("arm_cap", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["summary"]["arm_cap_failures"], 1)

    def test_arm_window_boundaries_pass(self) -> None:
        make_series(self.root)
        series = read_json(self.root / "series.json")
        series["t_start"] = 0.0
        series["t_end"] = 314.0
        write_json(self.root / "series.json", series)
        result = self.score()
        self.assertEqual(result["verdict"], "positive_screen")
        self.assertEqual(result["summary"]["arm_window_failures"], 0)

    def test_series_budget_boundary(self) -> None:
        make_series(self.root)
        series = read_json(self.root / "series.json")
        series["t_end"] = 720.0
        write_json(self.root / "series.json", series)
        result = self.score()
        self.assertEqual(result["verdict"], "positive_screen")
        series["t_end"] = 720.001
        write_json(self.root / "series.json", series)
        result = self.score()
        self.assertEqual(result["verdict"], "failed")
        self.assertIn("series_budget", [f["code"] for f in result["summary"]["series_failures"]])

    def test_cleanup_end_missing_fails(self) -> None:
        make_series(self.root)
        update_result(self.root, 0, t_cleanup_end=None)
        result = self.score()
        self.assertEqual(result["verdict"], "failed")
        self.assertIn("cleanup_end_missing", [f["code"] for f in result["arms"][0]["failures"]])

    def test_cleanup_before_arm_end_fails(self) -> None:
        make_series(self.root)
        update_result(self.root, 0, t_cleanup_end=13.0)
        result = self.score()
        self.assertEqual(result["verdict"], "failed")
        self.assertIn("cleanup_before_arm_end", [f["code"] for f in result["arms"][0]["failures"]])

    def test_cleanup_after_series_end_fails(self) -> None:
        make_series(self.root)
        update_result(self.root, 0, t_cleanup_end=400.0)
        result = self.score()
        self.assertEqual(result["verdict"], "failed")
        self.assertIn("cleanup_after_series_end", [f["code"] for f in result["arms"][0]["failures"]])

    def test_setup_over_30s_fails(self) -> None:
        make_series(self.root)
        update_result(self.root, 0, t_attempt_start=-25.0)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("setup_over_30s", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["summary"]["setup_over_30s_arms"], 1)

    def test_warm_attribution_series(self) -> None:
        make_series(
            self.root,
            order=("stock", "demand"),
            cache_state="warm",
            series_kind="S2",
        )
        result = self.score()
        self.assertEqual(result["verdict"], "attribution_only")
        self.assertIsNone(result["speed_verdict"])
        self.assertEqual(result["summary"]["attempted_arms"], 2)
        self.assertEqual(result["summary"]["completed_arms"], 2)
        for arm in result["arms"]:
            self.assertTrue(arm["eligible"])
            self.assertEqual(arm["failures"], [])

    def test_warm_ineligible_fails(self) -> None:
        make_series(
            self.root,
            order=("stock", "demand"),
            cache_state="warm",
            series_kind="S2",
        )
        path = self.root / "arm-0" / "warm.json"
        residency = read_json(path)
        residency["shards"][0]["resident_bytes"] = 940_000_000  # 94%
        write_json(path, residency)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertTrue(arm0["residency"]["warm_ineligible"])
        self.assertIn("warm_ineligible", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["verdict"], "ineligible")

    def test_s1_requires_cold_cache_state(self) -> None:
        make_series(
            self.root,
            order=("stock", "demand", "demand", "stock"),
            cache_state="warm",
            series_kind="S1",
        )
        result = self.score()
        self.assertEqual(result["verdict"], "failed")
        for arm in result["arms"]:
            self.assertIn("s1_cache_state", [f["code"] for f in arm["failures"]])

    def test_abort_evidence_mismatch_fails(self) -> None:
        make_series(self.root)
        make_post_spawn_abort(self.root, 1)
        update_telemetry(self.root, 1, lambda r: True, probe_latency_ms=10.0)
        result = self.score()
        arm1 = result["arms"][1]
        self.assertFalse(arm1["abort_evidence_ok"])
        self.assertIn("abort_evidence", [f["code"] for f in arm1["failures"]])
        self.assertEqual(result["verdict"], "censored")

    def test_pre_spawn_partial_cold_abort_evidence(self) -> None:
        make_series(self.root)
        make_pre_spawn_abort(self.root, 0)
        update_result(self.root, 0, abort_reason="partial_cold")
        path = self.root / "arm-0" / "eviction.json"
        residency = read_json(path)
        residency["psi_wait_end_t"] = 4.0
        residency["residency_check_t"] = 4.6
        residency["shards"][0]["resident_bytes"] = 300_000_000
        write_json(path, residency)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertTrue(arm0["abort_evidence_ok"])
        self.assertIn("partial_cold", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["verdict"], "censored")

    def test_preflight_psi_fail_alias_accepts_io(self) -> None:
        make_series(self.root)
        make_pre_spawn_abort(self.root, 0)
        update_result(self.root, 0, abort_reason="preflight_psi_fail")
        update_preflight(
            self.root,
            0,
            lambda r: True,
            memory_some_us_per_s=1000.0,
            io_some_us_per_s=30000.0,
        )
        result = self.score()
        arm0 = result["arms"][0]
        self.assertTrue(arm0["abort_evidence_ok"])
        self.assertEqual(result["verdict"], "censored")

    def test_pre_spawn_abort_spawned_fails(self) -> None:
        make_series(self.root)
        make_pre_spawn_abort(self.root, 0)
        update_result(self.root, 0, spawned=True)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("pre_spawn_abort_spawned", [f["code"] for f in arm0["failures"]])

    def test_ready_timeout_after_deadline_evidence(self) -> None:
        make_series(self.root)
        make_post_spawn_abort(self.root, 1)
        update_result(
            self.root,
            1,
            abort_reason="ready_timeout",
            abort_stage="post_spawn",
            t_abort=111.0,
            t_cleanup_end=111.5,
            t_ready_deadline=110.0,
        )
        result = self.score()
        arm1 = result["arms"][1]
        self.assertTrue(arm1["abort_evidence_ok"])
        self.assertEqual(result["verdict"], "censored")

    def test_request_psi_missing_field_fails(self) -> None:
        make_series(self.root)
        path = self.root / "arm-0" / "telemetry.jsonl"
        records = read_jsonl(path)
        for record in records:
            if record.get("phase") == "request":
                record.pop("memory_some_us_per_s", None)
        write_jsonl(path, records)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("request_psi_memory_missing", [f["code"] for f in arm0["failures"]])

    def test_loading_psi_missing_field_fails(self) -> None:
        make_series(self.root)
        path = self.root / "arm-0" / "telemetry.jsonl"
        records = read_jsonl(path)
        for record in records:
            if record.get("phase") == "loading":
                record.pop("io_some_us_per_s", None)
        write_jsonl(path, records)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("loading_psi_io_missing", [f["code"] for f in arm0["failures"]])

    def test_thermal_ceilings_and_vram_floor_fail(self) -> None:
        make_series(self.root)
        update_telemetry(self.root, 0, lambda r: True, cpu_c=86.0, gpu_c=81.0, free_vram_mib=600.0)
        result = self.score()
        codes = [f["code"] for f in result["arms"][0]["failures"]]
        self.assertIn("cpu_ceiling", codes)
        self.assertIn("gpu_ceiling", codes)
        self.assertIn("free_vram_floor", codes)

    def test_pre_spawn_gpu_threshold_fails(self) -> None:
        make_series(self.root)
        update_preflight(self.root, 0, lambda r: r.get("phase") == "pre_spawn", gpu_c=66.0)
        result = self.score()
        self.assertIn("pre_spawn_gpu", [f["code"] for f in result["arms"][0]["failures"]])

    def test_readiness_cpu_temperature_fails(self) -> None:
        make_series(self.root)
        update_preflight(self.root, 0, lambda r: r.get("phase") == "cpu_ready", cpu_c=73.0)
        result = self.score()
        self.assertIn("cpu_readiness_temp", [f["code"] for f in result["arms"][0]["failures"]])

    def test_preflight_psi_fails(self) -> None:
        make_series(self.root)
        update_preflight(self.root, 0, lambda r: True, memory_some_us_per_s=10000.0)
        result = self.score()
        self.assertIn("preflight_psi_memory", [f["code"] for f in result["arms"][0]["failures"]])

    def test_listener_competing_pid_port_lease_fail(self) -> None:
        make_series(self.root)
        update_client_event(
            self.root,
            0,
            "request",
            competing_pid=123,
            port=9999,
            lease="other-lease",
        )
        result = self.score()
        codes = [f["code"] for f in result["arms"][0]["failures"]]
        self.assertIn("listener_competing_pid", codes)
        self.assertIn("listener_port", codes)
        self.assertIn("listener_lease", codes)

    def test_request_auth_header_missing_fails(self) -> None:
        make_series(self.root)
        update_client_event(self.root, 0, "request", auth_header_sent=False)
        result = self.score()
        self.assertIn("request_auth_missing", [f["code"] for f in result["arms"][0]["failures"]])

    def test_ordering_fails(self) -> None:
        make_series(self.root)
        arm_dir = self.root / "arm-0"
        events = read_jsonl(arm_dir / "client.jsonl")
        request = find_event(events, "request")
        content = find_event(events, "first_content")
        content["t"] = request["t"] - 0.1
        write_jsonl(arm_dir / "client.jsonl", events)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("ordering", [f["code"] for f in arm0["failures"]])
        self.assertLess(arm0["metrics"]["request_to_first_content"], 0.0)

    def test_prompt_tokens_generated_count_and_reasons_fail(self) -> None:
        make_series(self.root)
        update_client_event(
            self.root,
            0,
            "finish",
            prompt_tokens=101,
            generated_count=9,
            stop_reason="length",
            finish_reason="length",
        )
        result = self.score()
        codes = [f["code"] for f in result["arms"][0]["failures"]]
        self.assertIn("prompt_tokens", codes)
        self.assertIn("generated_count", codes)
        self.assertIn("stop_reason", codes)
        self.assertIn("finish_reason", codes)

    def test_hint_and_prompt_reuse_fail(self) -> None:
        make_series(self.root)
        update_client_event(self.root, 0, "finish", hint=True, prompt_reuse=True)
        result = self.score()
        codes = [f["code"] for f in result["arms"][0]["failures"]]
        self.assertIn("hint", codes)
        self.assertIn("prompt_reuse", codes)

    def test_text_only_unlabeled_fails(self) -> None:
        make_series(self.root)
        update_client_event(self.root, 0, "finish", text_only=True)
        result = self.score()
        self.assertIn("text_only_unlabeled", [f["code"] for f in result["arms"][0]["failures"]])

    def test_token_ids_missing_without_text_label_fails(self) -> None:
        make_series(self.root)
        update_client_event(self.root, 0, "finish", token_ids_available=False)
        result = self.score()
        self.assertIn("token_ids_missing", [f["code"] for f in result["arms"][0]["failures"]])

    def test_telemetry_missing_field_fails(self) -> None:
        make_series(self.root)
        path = self.root / "arm-0" / "telemetry.jsonl"
        records = read_jsonl(path)
        for record in records:
            record.pop("cpu_c", None)
        write_jsonl(path, records)
        result = self.score()
        self.assertIn("telemetry_cpu_missing", [f["code"] for f in result["arms"][0]["failures"]])

    def test_arm_cap_fails(self) -> None:
        make_series(self.root)
        update_result(self.root, 0, t_attempt_start=-170.0)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("arm_cap", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["summary"]["arm_cap_failures"], 1)

    def test_series_budget_missing_fails(self) -> None:
        make_series(self.root)
        series = read_json(self.root / "series.json")
        series.pop("t_start")
        series.pop("t_end")
        write_json(self.root / "series.json", series)
        result = self.score()
        self.assertEqual(result["verdict"], "failed")
        self.assertIn("series_budget_missing", [f["code"] for f in result["summary"]["series_failures"]])

    def test_residency_after_spawn_fails(self) -> None:
        make_series(self.root)
        path = self.root / "arm-0" / "eviction.json"
        residency = read_json(path)
        residency["residency_check_t"] = 10.5
        write_json(path, residency)
        result = self.score()
        self.assertIn("residency_after_spawn", [f["code"] for f in result["arms"][0]["failures"]])

    def test_residency_missing_fails(self) -> None:
        make_series(self.root)
        (self.root / "arm-0" / "eviction.json").unlink()
        result = self.score()
        self.assertIn("residency_missing", [f["code"] for f in result["arms"][0]["failures"]])

    def test_resident_exceeds_bytes_fails(self) -> None:
        make_series(self.root)
        path = self.root / "arm-0" / "eviction.json"
        residency = read_json(path)
        residency["shards"][0]["resident_bytes"] = 1_100_000_000
        write_json(path, residency)
        result = self.score()
        self.assertIn("residency_shard_invalid", [f["code"] for f in result["arms"][0]["failures"]])

    def test_planned_not_attempted_excluded_from_attempted_denominator(self) -> None:
        make_series(self.root)
        update_result(
            self.root,
            0,
            attempted=False,
            spawned=False,
            completed=False,
            abort_reason=None,
            abort_stage=None,
            t_spawn=None,
            t_abort=None,
        )
        write_jsonl(self.root / "arm-0" / "server.log", [])
        result = self.score()
        arm0 = result["arms"][0]
        self.assertEqual(arm0["status"], "planned_not_attempted")
        self.assertEqual(result["summary"]["attempted_arms"], 3)
        self.assertEqual(result["summary"]["abort_rate"], 0.0)

    def test_abort_without_abort_time_fails(self) -> None:
        make_series(self.root)
        make_pre_spawn_abort(self.root, 0)
        update_result(self.root, 0, t_abort=None)
        result = self.score()
        self.assertIn("abort_time_missing", [f["code"] for f in result["arms"][0]["failures"]])

    def test_pre_spawn_abort_with_spawn_fails(self) -> None:
        make_series(self.root)
        make_pre_spawn_abort(self.root, 0)
        result = read_json(self.root / "arm-0" / "result.json")
        write_jsonl(
            self.root / "arm-0" / "server.log",
            [{"t": result["t_attempt_start"] + 10.0, "event": "spawn"}],
        )
        scored = self.score()
        self.assertIn("pre_spawn_abort_has_spawn", [f["code"] for f in scored["arms"][0]["failures"]])

    def test_post_spawn_abort_missing_spawn_fails(self) -> None:
        make_series(self.root)
        make_post_spawn_abort(self.root, 1)
        update_result(self.root, 1, t_spawn=None)
        write_jsonl(self.root / "arm-1" / "server.log", [])
        result = self.score()
        self.assertIn("post_spawn_abort_missing_spawn", [f["code"] for f in result["arms"][1]["failures"]])

    def test_mapping_env_mismatch_fails(self) -> None:
        make_series(self.root)
        path = self.root / "arm-1" / "profile.json"
        profile = read_json(path)
        profile["env"]["TURINGSERVE_Q4_DEMAND_MAP"] = "0"
        write_json(path, profile)
        result = self.score()
        self.assertIn("profile_mapping_env", [f["code"] for f in result["arms"][1]["failures"]])

    def test_profile_model_mismatch_fails(self) -> None:
        make_series(self.root)
        path = self.root / "arm-0" / "profile.json"
        profile = read_json(path)
        profile["model"] = "other-model"
        write_json(path, profile)
        result = self.score()
        self.assertIn("profile_model", [f["code"] for f in result["arms"][0]["failures"]])

    def test_health_poll_interval_fails(self) -> None:
        make_series(self.root)
        update_client_events(self.root, 0, "health", {"poll_ms": 100.0})
        result = self.score()
        self.assertIn("health_poll_interval", [f["code"] for f in result["arms"][0]["failures"]])

    def test_request_missing_fails(self) -> None:
        make_series(self.root)
        remove_client_event(self.root, 0, "request")
        result = self.score()
        codes = [f["code"] for f in result["arms"][0]["failures"]]
        self.assertIn("request_missing", codes)
        self.assertIn("dispatch_no_request", codes)

    def test_headers_missing_fails(self) -> None:
        make_series(self.root)
        remove_client_event(self.root, 0, "headers")
        result = self.score()
        self.assertIn("headers_missing", [f["code"] for f in result["arms"][0]["failures"]])

    def test_first_content_missing_fails(self) -> None:
        make_series(self.root)
        remove_client_event(self.root, 0, "first_content")
        result = self.score()
        codes = [f["code"] for f in result["arms"][0]["failures"]]
        self.assertIn("first_content_missing", codes)
        self.assertIn("ordering_missing", codes)

    def test_finish_missing_fails(self) -> None:
        make_series(self.root)
        remove_client_event(self.root, 0, "finish")
        result = self.score()
        codes = [f["code"] for f in result["arms"][0]["failures"]]
        self.assertIn("finish_missing", codes)
        self.assertIn("ordering_missing", codes)

    def test_telemetry_probe_timeout_abort(self) -> None:
        make_series(self.root)
        make_post_spawn_abort(self.root, 1)
        update_result(self.root, 1, abort_reason="telemetry_probe_timeout_350ms")
        result = self.score()
        arm1 = result["arms"][1]
        self.assertEqual(arm1["status"], "post_spawn_abort")
        self.assertTrue(arm1["abort_evidence_ok"])
        self.assertEqual(result["verdict"], "censored")
        self.assertIsNone(result["speed_verdict"])

    def test_telemetry_watchdog_abort(self) -> None:
        make_series(self.root)
        make_post_spawn_abort(self.root, 1)
        update_result(self.root, 1, abort_reason="telemetry_watchdog_1s")
        path = self.root / "arm-1" / "telemetry.jsonl"
        records = [r for r in read_jsonl(path) if not (110.5 < r["t"] < 111.75)]
        write_jsonl(path, records)
        result = self.score()
        arm1 = result["arms"][1]
        self.assertTrue(arm1["abort_evidence_ok"])
        self.assertGreater(arm1["max_telemetry_gap_ms"], 1000.0)
        self.assertEqual(result["verdict"], "censored")

    def test_telemetry_gap_abort(self) -> None:
        make_series(self.root)
        make_post_spawn_abort(self.root, 1)
        update_result(self.root, 1, abort_reason="telemetry_gap")
        path = self.root / "arm-1" / "telemetry.jsonl"
        records = [r for r in read_jsonl(path) if not (110.5 < r["t"] < 111.25)]
        write_jsonl(path, records)
        result = self.score()
        arm1 = result["arms"][1]
        self.assertTrue(arm1["abort_evidence_ok"])
        self.assertGreater(arm1["max_telemetry_gap_ms"], 550.0)
        self.assertEqual(result["verdict"], "censored")

    def test_abort_after_first_content_fails(self) -> None:
        make_series(self.root)
        make_post_spawn_abort(self.root, 1)
        update_result(
            self.root,
            1,
            abort_reason="cpu_ceiling",
            abort_stage="post_spawn",
            t_abort=112.7,
            t_cleanup_end=113.0,
        )
        update_telemetry(self.root, 1, lambda r: True, cpu_c=86.0)
        result = self.score()
        arm1 = result["arms"][1]
        self.assertEqual(arm1["status"], "post_content_abort")
        self.assertTrue(arm1["abort_after_first_content"])
        self.assertTrue(arm1["abort_evidence_ok"])
        self.assertIn("abort_after_first_content", [f["code"] for f in arm1["failures"]])
        self.assertEqual(arm1["t_first_content"], 112.5)
        self.assertEqual(result["verdict"], "failed")
        self.assertIsNone(result["speed_verdict"])
        self.assertEqual(result["summary"]["post_content_aborts"], 1)

    def test_gpu_lock_guard_fails(self) -> None:
        make_series(self.root)
        update_preflight(self.root, 0, lambda r: True, gpu_lock=False)
        result = self.score()
        self.assertIn("preflight_guard", [f["code"] for f in result["arms"][0]["failures"]])

    def test_exit_code_nonzero_fails(self) -> None:
        make_series(self.root)
        update_result(self.root, 0, exit_code=1)
        result = self.score()
        self.assertIn("exit_code", [f["code"] for f in result["arms"][0]["failures"]])

    def test_exit_code_missing_fails(self) -> None:
        make_series(self.root)
        path = self.root / "arm-0" / "result.json"
        payload = read_json(path)
        payload.pop("exit_code")
        write_json(path, payload)
        result = self.score()
        self.assertIn("exit_code_missing", [f["code"] for f in result["arms"][0]["failures"]])

    def test_no_leftover_model_cleanup_fails(self) -> None:
        make_series(self.root)
        path = self.root / "arm-0" / "result.json"
        payload = read_json(path)
        payload["cleanup"]["no_leftover_model"] = False
        write_json(path, payload)
        result = self.score()
        self.assertIn("cleanup", [f["code"] for f in result["arms"][0]["failures"]])

    def test_observations_present(self) -> None:
        make_series(self.root)
        result = self.score()
        obs = result["arms"][0]["observations"]
        self.assertEqual(obs["preflight_psi_memory_us_per_s"], 1000.0)
        self.assertEqual(obs["loading_psi_memory_us_per_s"], 100000.0)
        self.assertEqual(obs["request_psi_memory_us_per_s"], 1000.0)
        self.assertEqual(obs["cpu_peak_c"], 60.0)
        self.assertEqual(obs["free_vram_min_mib"], 8000.0)
        self.assertEqual(obs["probe_max_ms"], 10.0)

    def test_abort_reason_missing_fails(self) -> None:
        make_series(self.root)
        make_pre_spawn_abort(self.root, 0)
        update_result(self.root, 0, abort_reason=None)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("abort_reason_missing", [f["code"] for f in arm0["failures"]])
        self.assertFalse(arm0["abort_evidence_ok"])

    def test_unknown_abort_reason_fails(self) -> None:
        make_series(self.root)
        make_post_spawn_abort(self.root, 1)
        update_result(self.root, 1, abort_reason="mystery_abort")
        result = self.score()
        arm1 = result["arms"][1]
        self.assertIn("abort_evidence_unknown", [f["code"] for f in arm1["failures"]])
        self.assertFalse(arm1["abort_evidence_ok"])

    def test_telemetry_too_few_samples_fails(self) -> None:
        make_series(self.root)
        path = self.root / "arm-0" / "telemetry.jsonl"
        records = read_jsonl(path)
        write_jsonl(path, records[:1])
        result = self.score()
        self.assertIn("telemetry_samples", [f["code"] for f in result["arms"][0]["failures"]])

    def test_abort_evidence_ignores_post_abort_probe(self) -> None:
        make_series(self.root)
        make_post_spawn_abort(self.root, 1)
        update_telemetry(self.root, 1, lambda r: True, probe_latency_ms=10.0)
        update_telemetry(
            self.root,
            1,
            lambda r: r["t"] >= 112.75,
            probe_latency_ms=500.0,
        )
        result = self.score()
        arm1 = result["arms"][1]
        self.assertFalse(arm1["abort_evidence_ok"])
        self.assertIn("abort_evidence", [f["code"] for f in arm1["failures"]])
        self.assertEqual(result["verdict"], "censored")

    def test_abort_evidence_ignores_post_abort_cpu_ceiling(self) -> None:
        make_series(self.root)
        make_post_spawn_abort(self.root, 1)
        update_result(
            self.root,
            1,
            abort_reason="cpu_ceiling",
            abort_stage="post_spawn",
            t_abort=111.0,
            t_cleanup_end=111.5,
        )
        update_telemetry(self.root, 1, lambda r: True, cpu_c=60.0)
        update_telemetry(
            self.root,
            1,
            lambda r: r["t"] >= 112.75,
            cpu_c=90.0,
        )
        result = self.score()
        arm1 = result["arms"][1]
        self.assertFalse(arm1["abort_evidence_ok"])
        self.assertIn("abort_evidence", [f["code"] for f in arm1["failures"]])
        self.assertEqual(result["verdict"], "censored")

    def test_abort_evidence_ignores_request_after_abort(self) -> None:
        make_series(self.root)
        make_post_spawn_abort(self.root, 1)
        update_result(
            self.root,
            1,
            abort_reason="dispatch_tolerance",
            abort_stage="post_spawn",
            t_abort=112.0,
            t_cleanup_end=112.5,
        )
        result = self.score()
        arm1 = result["arms"][1]
        self.assertFalse(arm1["abort_evidence_ok"])
        self.assertIn("abort_evidence", [f["code"] for f in arm1["failures"]])
        self.assertEqual(result["verdict"], "censored")

    def test_expected_shards_missing_fails(self) -> None:
        make_series(self.root)
        path = self.root / "series.json"
        series = read_json(path)
        series["frozen"].pop("expected_shards")
        write_json(path, series)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("expected_shards_missing", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["verdict"], "failed")

    def test_shard_roster_omission_fails(self) -> None:
        make_series(self.root)
        for arm in range(4):
            path = self.root / f"arm-{arm}" / "eviction.json"
            residency = read_json(path)
            residency["shards"] = [{"name": "dummy", "bytes": 1, "resident_bytes": 0}]
            write_json(path, residency)
        result = self.score()
        arm0 = result["arms"][0]
        codes = [f["code"] for f in arm0["failures"]]
        self.assertIn("residency_shard_missing", codes)
        self.assertIn("residency_shard_extra", codes)
        self.assertEqual(result["verdict"], "failed")

    def test_extra_shard_fails(self) -> None:
        make_series(self.root)
        path = self.root / "arm-0" / "eviction.json"
        residency = read_json(path)
        residency["shards"].append({"name": "extra", "bytes": 1, "resident_bytes": 0})
        write_json(path, residency)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("residency_shard_extra", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["verdict"], "failed")

    def test_shard_bytes_mismatch_fails(self) -> None:
        make_series(self.root)
        path = self.root / "arm-0" / "eviction.json"
        residency = read_json(path)
        residency["shards"][0]["bytes"] = 2_000_000_000
        write_json(path, residency)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("residency_shard_bytes", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["verdict"], "failed")

    def test_duplicate_shard_fails(self) -> None:
        make_series(self.root)
        path = self.root / "arm-0" / "eviction.json"
        residency = read_json(path)
        residency["shards"].append(dict(residency["shards"][0]))
        write_json(path, residency)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("residency_shard_duplicate", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["verdict"], "failed")

    def test_expected_shards_invalid_fails(self) -> None:
        make_series(self.root)
        path = self.root / "series.json"
        series = read_json(path)
        series["frozen"]["expected_shards"] = [{"name": "shard-0"}]
        write_json(path, series)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("expected_shards_invalid", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["verdict"], "failed")

    def test_psi_wait_samples_missing_fails(self) -> None:
        make_series(self.root)
        for arm in range(4):
            eviction_path = self.root / f"arm-{arm}" / "eviction.json"
            residency = read_json(eviction_path)
            preflight_path = self.root / f"arm-{arm}" / "preflight.jsonl"
            records = read_jsonl(preflight_path)
            records = [r for r in records if r["t"] <= residency["psi_wait_end_t"]]
            write_jsonl(preflight_path, records)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("psi_wait_samples_missing", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["verdict"], "failed")

    def test_psi_wait_not_quiet_fails(self) -> None:
        make_series(self.root)
        update_preflight(
            self.root,
            0,
            lambda r: r.get("phase") == "pre_spawn",
            memory_some_us_per_s=20000.0,
        )
        result = self.score()
        arm0 = result["arms"][0]
        codes = [f["code"] for f in arm0["failures"]]
        self.assertIn("psi_wait_not_quiet", codes)
        self.assertEqual(result["verdict"], "failed")

    def test_psi_wait_after_residency_fails(self) -> None:
        make_series(self.root)
        path = self.root / "arm-0" / "eviction.json"
        residency = read_json(path)
        residency["residency_check_t"] = 9.4
        write_json(path, residency)
        result = self.score()
        arm0 = result["arms"][0]
        self.assertIn("psi_wait_after_residency", [f["code"] for f in arm0["failures"]])
        self.assertEqual(result["verdict"], "failed")

    def test_token_ids_first_content_does_not_censor(self) -> None:
        make_series(self.root)
        make_post_spawn_abort(self.root, 1)
        update_result(
            self.root,
            1,
            abort_reason="cpu_ceiling",
            abort_stage="post_spawn",
            t_abort=112.7,
            t_cleanup_end=113.0,
        )
        update_telemetry(self.root, 1, lambda r: True, cpu_c=86.0)
        update_client_event(self.root, 1, "first_content", source="token_ids")
        result = self.score()
        arm1 = result["arms"][1]
        self.assertEqual(arm1["status"], "post_spawn_abort")
        self.assertFalse(arm1["abort_after_first_content"])
        self.assertNotIn(
            "abort_after_first_content",
            [f["code"] for f in arm1["failures"]],
        )
        self.assertTrue(arm1["abort_evidence_ok"])
        self.assertEqual(result["verdict"], "censored")


if __name__ == "__main__":
    unittest.main()
