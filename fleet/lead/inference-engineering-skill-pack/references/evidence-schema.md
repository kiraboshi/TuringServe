# Evidence Schema

Use this schema for a run packet. It is deliberately close to the fleet's current
run-packet practice: identity first, then preflight, in-run pressure, exactness,
performance, claims, and rollback. Add fields when the local harness requires
them; do not drop the fields that make the comparison interpretable.

## Run packet fields

| Field | Required | Notes |
|---|---|---|
| `run_id` | yes | Unique and stable; do not reuse for a changed config. |
| `timestamp_utc` | yes | Start and end. |
| `operator` | yes | Agent or human who ran it. |
| `purpose` | yes | Baseline, A/B, smoke, recovery, review. |
| `status` | yes | planned, running, pass, fail, incomplete, rolled_back. |
| `model` | yes | Name, path, shards, SHA-256, tokenizer, quantization. |
| `runtime` | yes | Binary, shared libraries, commit, build flags. |
| `hardware` | yes | CPU, GPU, VRAM, RAM, NVMe/PCIe link, driver/CUDA. |
| `config` | yes | Env, flags, context, batch/concurrency, cache, precision. |
| `workload` | yes | Prompt, seed, max tokens, warmup, repeats, quality cases. |
| `window` | yes | Lock owner, preflight floor, services off, stop conditions. |
| `preflight` | yes | Free VRAM, compute apps, PSI, mem/swap, disk, temps. |
| `in_run` | yes | Time series or min/median/max for PSI, mem, swap, process, GPU, disk. |
| `exactness` | when applicable | Token IDs, first divergence, NLL max/mean delta. |
| `parity` | when claiming candidate/control parity | Per-case comparison: each arm's `hash` and `hash_input_kind`, `stop_reason`, `generated_count`, `cached_prompt_count`, `reset_policy`, and the case `verdict`. |
| `quality` | when applicable | Task metric, sample, held-out status, tolerance. |
| `verdicts` | yes for acceptance | Correctness, measurement completeness, and speed comparability recorded separately. |
| `trace` | when tracing | Expected/actual consumed positions and records, route digest, trace arm, missing/truncated. |
| `performance` | when applicable | Wall, first token, decode tok/s, MB/token, throughput. |
| `claims` | yes | Each claim labeled measured/projected/self-reported/independent. |
| `artifacts` | yes | Paths and hashes of raw outputs, logs, telemetry. |
| `rollback` | when changing state | Previous config, command, health check. |
| `blockers` | yes | Missing identity, pressure, quality, or authority. |

## Minimal JSON shape

```json
{
  "run_id": "2026-12-28-ds-baseline-01",
  "timestamp_utc": {
    "start": "2026-12-28T07:41:13Z",
    "end": "2026-12-28T07:45:50Z"
  },
  "operator": "lead",
  "purpose": "baseline",
  "status": "pass",
  "model": {
    "name": "DeepSeek-V4.1-Flash-1214",
    "quantization": "UD-IQ1_S",
    "path": "...",
    "shards": 5,
    "sha256": "..."
  },
  "runtime": {
    "binary": "...",
    "binary_sha256": "...",
    "libraries": [],
    "commit": "..."
  },
  "hardware": {
    "cpu": "i7-10750H",
    "gpu": "RTX 2070 Super Max-Q",
    "vram_mib": 8192,
    "ram_gib": 31.02,
    "nvme": "...",
    "driver": "...",
    "cuda": "..."
  },
  "config": {
    "env": {},
    "flags": {},
    "context": 16384,
    "batch": 1,
    "concurrency": 1,
    "precision": "..."
  },
  "workload": {
    "prompt": "...",
    "seed": 0,
    "max_tokens": 96,
    "warmup": true,
    "repeats": 2
  },
  "window": {
    "lock_owner": "codex-coordinator",
    "preflight_floor_mib": 7300,
    "services_off": ["qwen", "qwen-xmpp-bridge"],
    "stop_conditions": []
  },
  "preflight": {
    "free_vram_mib": 7794,
    "compute_apps": [],
    "psi_memory_full_avg10": 0.41,
    "psi_io_full_avg10": 1.03,
    "mem_free_gib": 0.5,
    "swap_used_gib": 9.4
  },
  "in_run": {
    "psi_memory_full_avg10": {"min": 0.41, "median": 26.35, "max": 64.69},
    "psi_io_full_avg10": {"min": 1.03, "median": 37.65, "max": 71.04},
    "swap_used_gib": {"min": 7.4, "max": 9.4},
    "rss_file_gib": {"min": 17.4, "max": 24.2},
    "rss_anon_gib": {"min": 0.01, "max": 0.15},
    "gpu_temp_c": {"min": null, "max": 71.91},
    "diskstats": "path/to/diskstats.jsonl"
  },
  "exactness": {
    "token_ids": "96/96 exact",
    "first_divergence": null,
    "nll_max_delta": 0.0,
    "nll_mean_delta": 0.0
  },
  "quality": {
    "metric": "forced top-choice agreement",
    "result": "54/54",
    "held_out": false,
    "tolerance": "exact at recorded precision"
  },
  "verdicts": {
    "correctness": "pass",
    "measurement_completeness": "pass",
    "speed_comparability": "not_established"
  },
  "trace": {
    "enabled": false,
    "expected_positions": null,
    "expected_records": null,
    "actual_positions": null,
    "actual_records": null,
    "route_digest": null,
    "missing_or_truncated": null
  },
  "performance": {
    "wall_s": 177.04,
    "first_token_s": 35.93,
    "decode_tokens_per_s": 0.7034,
    "mb_per_token": 407.49,
    "throughput_tokens_per_s": 0.54
  },
  "claims": [
    {
      "claim": "exact token IDs vs archive",
      "label": "measured",
      "evidence": "artifacts/token-ids.json"
    }
  ],
  "artifacts": {
    "raw_stdout": "artifacts/run.out",
    "raw_stderr": "artifacts/run.err",
    "token_ids": "artifacts/token-ids.json",
    "telemetry": "artifacts/telemetry.jsonl",
    "sha256": {}
  },
  "rollback": {
    "required": false,
    "previous_config": null,
    "command": null,
    "health_check": null
  },
  "blockers": []
}
```

## Parity comparison shape

Illustrative shape only; replace every value with the measured value. A
baseline packet may omit `parity`; a packet that claims candidate/control
parity must include it.

```json
{
  "run_id": "2026-12-28-candidate-01",
  "parity": {
    "comparison": "exact_token_parity",
    "cases": [
      {
        "case_id": "frozen-code-01",
        "control": {
          "hash": "sha256:<matching-token-ids>",
          "hash_input_kind": "token_ids",
          "stop_reason": "eos",
          "generated_count": 128,
          "cached_prompt_count": 0,
          "reset_policy": "fresh_state_per_case"
        },
        "candidate": {
          "hash": "sha256:<matching-token-ids>",
          "hash_input_kind": "token_ids",
          "stop_reason": "eos",
          "generated_count": 128,
          "cached_prompt_count": 0,
          "reset_policy": "fresh_state_per_case"
        },
        "verdict": "exact_token_parity"
      }
    ]
  }
}
```

## Rules

- Use `null` or `"unknown"` rather than inventing a value.
- Do not put credentials, tokens, or private prompts in a shared packet.
- A field that was not collected is a blocker for the claim it supports.
- Keep raw artifacts; the JSON summary is not a substitute.
- `identity.json['sha256']` maps **absolute path → hash**. Compare by path key, record the executable and every resolved shared library, and note any library loaded at runtime outside the pinned set.
- Keep correctness, measurement completeness, and speed comparability as three separate verdicts. Raw output without the required exit status or summary fails completeness even if token IDs matched.
- For a trace, derive the expected record count independently (for the paired 29-position fixture: 29 consumed inputs × 40 layers = 1,160 route rows; 58 engram calls are separate). Check the route digest, both arms, and truncation; a missing trace arm blocks route parity, not the score verdict.
- Optional counters (`/proc/PID/io`, RSS) may be marked missing when the child exits. Stale safety telemetry (temperature, power) must be retried within a bounded interval and then stop the run with a reason; always preserve a partial summary.

### Parity rules

- Every hash carries `hash_input_kind`: `raw_bytes` for the exact output byte
  stream, `normalized_text` for normalized visible text, or `token_ids` for
  the token-ID sequence. A bare hash is not a parity claim.
- Per generation case, record both arms' `stop_reason` (`eos`, `length`,
  `stop_sequence`, `client_stop`, `error`, `not_applicable`, or `unknown`),
  `generated_count` (emitted output token IDs, including EOS if emitted),
  `cached_prompt_count` (prompt tokens served from cache), and `reset_policy`
  (`fresh_state_per_case`, `reused_prefix`, `shared_context`, or `unknown`).
- Use `exact_token_parity` only when token-ID hashes and all four parity fields
  match. Same visible text with a changed EOS/length stop or cache reuse must
  not pass token parity or matched timing. Use `token_ids_unmatched_cache` when
  IDs/stop/count match but cache/reset state differs, `text_only_agreement`
  when only raw-byte or normalized-text agreement is available, and
  `parity_failure` when IDs, stop reason, or generated count differ.
- Label `text_only_agreement` explicitly. It is not token parity and cannot
  support matched timing; it can support a task-level claim only if that limit
  is stated.
- For multi-case packets, report every case. The overall `comparison` is no
  stronger than the weakest case; use `mixed` when labels differ.
- Missing, null, or `"unknown"` required fields block the claim. Do not infer
  them from aggregate scores or visible text.
