# R119 offline scorer

`r119_scorer.py` scores recorded R119 evidence against revision 6 of
`docs/evaluation/q4-hybrid/r119.md`. It reads only JSON/JSONL/log files. It
does not read model weights, evict page cache, start a server, or use a GPU.
This is the sanitized portable copy; no internal filesystem paths are
included.

## Files

- `r119_scorer.py` — offline scorer and CLI.
- `test_r119_scorer.py` — synthetic failure tests (107 cases).
- `r119_review.py` — independent offline review probes.
- `README.md` — this schema and rule summary.

## Usage

From this directory:

```bash
python3 r119_scorer.py --series-dir /path/to/series
python3 -m unittest -v test_r119_scorer.py
python3 r119_review.py
```

The CLI prints a JSON report and exits 0 after scoring. Invalid JSON or a
missing `series.json` exits 2. A negative or censored result is still a
successful scoring run.

## Input layout

```text
series/
  series.json
  arm-0/
    profile.json
    preflight.jsonl
    telemetry.jsonl
    server.log
    client.jsonl
    result.json
    eviction.json        # cold arms
    warm.json            # warm arms
  arm-1/...
```

### `series.json`

Required:

- `series_id`, `series_kind` (`S1`, `S2`, `S3`, or `S4`)
- `order`: mapping labels (`stock` or `demand`) in arm order
- `arms`: arm directory names in the same order
- `t_start`, `t_end`: absolute series window; setup, arms, and cooldowns
  share the 720 s budget
- `frozen`: identity and expected-output fields. The scorer defaults the
  revision-6 thresholds, but the series should freeze at least:
  `expected_model`, `expected_build_commit`, `expected_prompt_hash`,
  `expected_max_tokens`, `expected_project`, `expected_hint`,
  `expected_cache`, `expected_fan_policy`, `expected_mapping_env`,
  `expected_output_hash`, `expected_stop_reason`,
  `expected_finish_reason`, `expected_generated_count`,
  `expected_prompt_tokens`, and `expected_shards` (the exact shard roster:
  `[{"name": ..., "bytes": ...}, ...]`).

Only `expected_*` identity/output/roster fields may be overridden under
`frozen`.
Revision-6 limits are immutable: attempts to override `series_budget_s`,
`arm_cap_s`, `cooldown_s`, probe/watchdog/dispatch limits, residency
thresholds, PSI/thermal/VRAM ceilings, or readiness limits are ignored and
reported in `ignored_frozen_overrides`. The effective values are echoed in
the report.

### `profile.json`

Arm identity: `arm_id`, `mapping`, `cache_state` (`cold` or `warm`),
`order_index`, model/build/prompt fields, `hint`, `cache`, `fan_policy`, and
`env` containing the mapping environment variable (`0` for stock, `1` for
demand).

### `preflight.jsonl`

One JSON object per sample. CPU-readiness samples use `phase: "cpu_ready"`;
the immediately pre-spawn sample uses `phase: "pre_spawn"`. Fields:

- `t`, `cpu_c`, `gpu_c`, `free_vram_mib`
- `memory_some_us_per_s`, `io_some_us_per_s`
- `ac_power`, `gpu_lock`, `port_clear`, `lease_clear`, `throttle`,
  `clock_mhz`, `competing_pid`, `fan`

The scorer requires 11+ CPU-readiness samples spanning 5 s, no gap over
0.55 s, all CPU < 72 °C, pre-spawn CPU < 79 °C, pre-spawn GPU < 65 °C, free
VRAM > 7000 MiB, preflight PSI below 10000/20000 µs/s, and all guards clean:
AC power, exclusive GPU lock, port/lease clear, no throttle, positive GPU
clock, no competing PID, and the declared fan policy.

### `telemetry.jsonl`

One JSON object per sample. Fields:

- `t`, `phase` (`loading`, `request`, or `post`)
- `cpu_c`, `gpu_c`, `free_vram_mib`, `probe_latency_ms`
- `memory_some_us_per_s`, `io_some_us_per_s`
- `ac_power`, `gpu_lock`, `port_clear`, `lease_clear`, `throttle`,
  `clock_mhz`, `competing_pid`, `fan`

The scorer requires probe latency <= 350 ms, no telemetry gap > 0.55 s, no
watchdog gap > 1 s, loading PSI <= 60% some, request PSI <= 1% memory / 2%
I/O, CPU <= 85 °C, GPU <= 80 °C, free VRAM >= 700 MiB, and clean guards.

### `server.log`

JSONL markers, or `key=value` lines. The scorer reads `spawn`, `ready`, and
`offload` events. `t_spawn` is taken from `result.json` first, then the spawn
marker.

### `client.jsonl`

Events:

- `health`: `t`, `status`, `body`, `auth_header_sent`, `poll_ms`. Readiness
  is the first HTTP 200 with JSON `{"status":"ok"}`. Health probes must not
  send credentials and must poll every 50 ms.
- `tcp_connect`: raw TCP connect time.
- `request`: `t`, `auth_header_sent`, `listener_owner_verified`,
  `listener_owner_pid`, `competing_pid`, `port`, `lease`.
- `headers`: response `status` and `auth_ok`.
- `first_content`: `t`, non-empty `content`, and `source:
  "sse_delta_content"`. Token-ID fallback is not accepted for S1.
- `finish`: `t`, `output_hash`, `stop_reason`, `finish_reason`,
  `generated_count`, `prompt_tokens`, `cached_prompt_count`, `hint`,
  `prompt_reuse`, `text_only`, `text_only_labeled`, `token_ids_available`.

### `result.json`

Fields: `attempted`, `spawned`, `completed`, `exit_code`, `abort_reason`,
`abort_stage` (`pre_spawn` or `post_spawn`), `t_attempt_start`, `t_spawn`,
`t_abort`, `t_cleanup_end`, optional `t_ready_deadline`, `child_pid`, `port`,
`lease`, and `cleanup` with
`process_exit`, `port_clear`, `lease_clear`, `keys_clear`, `fan_restored`,
`no_leftover_model`.

`cleanup` is checked for every attempted arm, including aborted arms. A
complete arm must have `exit_code == 0`; aborted arms may have `exit_code:
null` but must record the key. Every attempted arm must record
`t_cleanup_end` (or `cleanup_end_t`), no earlier than the arm end.

### Residency file

`eviction.json` for cold arms, `warm.json` for warm arms:

- `psi_wait_end_t`, `residency_check_t`
- `shards`: list of `{name, bytes, resident_bytes}`

Cold S1 requires every shard <= 5% and <= 256 MiB resident, checked after
the PSI wait and immediately before spawn. Warm S2/S3 requires every shard
>= 95% resident. The shard roster is bound to `frozen.expected_shards`: every
expected shard must be present with matching `bytes`, and no extra or
duplicate shards are allowed. At least one quiet preflight PSI sample must
fall in `[psi_wait_end_t, t_spawn]` (or `[psi_wait_end_t, t_abort]` for a
pre-spawn abort) and at or before `residency_check_t`.

## Scoring rules

- Attempted arms are the denominator for abort rate. Planned-but-not-attempted
  arms are excluded.
- Abort branch runs before complete timestamp/output checks. Pre-spawn aborts
  have no `t_spawn` and no spawn-relative time. Abort reasons must be supported
  by recorded evidence through the abort stage; telemetry and preflight
  evidence is restricted to samples at or before `t_abort`. A startup abort
  before `t_first_content` is censored. An abort at or after
  `t_first_content` is a gate failure: the first-content time is reported,
  `status` is `post_content_abort`, and no speed verdict is allowed. The
  censoring decision requires a non-empty `sse_delta_content` first-content
  event; a token-ID fallback does not count as first content for censoring.
- Spawned arms validate residency even when aborted. Pre-spawn
  `partial_cold`/`warm_ineligible` aborts also require the residency file so
  their abort reason is evidenced.
- Supported abort reasons include `telemetry_probe_timeout_350ms` (alias
  `probe_timeout_350ms`), `telemetry_watchdog_1s` (alias `watchdog_1s`),
  `telemetry_gap`, `guard`, `preflight_psi_memory`/`preflight_psi_io`,
  `preflight_psi_fail`/`preflight_psi` (either preflight PSI threshold),
  `loading_psi_memory`/`loading_psi_io`/`loading_psi_fail`,
  `request_psi_memory`/`request_psi_io`/`request_psi_fail`, `ready_timeout`,
  `cpu_ceiling`, `gpu_ceiling`, `free_vram_floor`, `partial_cold`,
  `warm_ineligible`, `dispatch_tolerance`, `cooldown`, `setup_over_30s`,
  `arm_cap`, and `cleanup`. Unknown reasons fail `abort_evidence_ok`; a missing
  abort reason fails.
- `spawn_to_first_content = t_first_content - t_spawn`; the actual request
  wait is retained and reported.
- Request dispatch must be `t_ready + 0.5 s` within ±100 ms.
- S1 requires cold cache state, ABBA or BAAB order, per-shard cold residency,
  non-empty SSE first content, exact output/stop/count/cache fields, zero
  cache reuse, no hint, no prompt reuse, and clean guards.
- Per-arm cap is 180 s; setup over 30 s is reported; the series window is
  720 s. Every attempted arm window, from `t_attempt_start` through
  `t_cleanup_end`, must sit inside `[t_start, t_end]`; setup and cleanup
  cannot fall outside the series.
- Each arm reports `observations` for preflight/loading/request PSI, pre-spawn
  CPU/GPU, thermal peaks, minimum free VRAM, maximum probe latency, and maximum
  telemetry gap.
- S1 positive screen requires both paired orders to favor demand mapping.
  Mixed or one-order results are unresolved. Any abort censors the series and
  removes the speed verdict. Any gate/correctness failure fails the arm.

## Verdicts

- `positive_screen` — both ABBA orders favor demand mapping; speed verdict
  `favor_demand`.
- `negative` — both orders favor stock mapping; speed verdict `favor_stock`.
- `unresolved` — mixed pairs, wrong order, or unavailable contrast.
- `censored` — at least one startup abort before first content; no speed
  verdict.
- `failed` — gate, correctness, cleanup, budget, or abort-evidence failure.
- `ineligible` — per-shard cold/warm residency eligibility failed.
- `attribution_only` — S2/S3/S4 series scored without an S1 speed verdict.
- `empty` — no attempted arms.

## Synthetic tests

`test_r119_scorer.py` builds a valid ABBA/BAAB series in a temporary
directory and mutates recorded evidence. It covers clean positive screens,
wrong/mixed orders, pre- and post-spawn aborts, abort after first content,
attempted denominator, cleanup on aborted arms, partial cold by percent and
by MiB, dispatch tolerance, request/loading PSI, output/cache/hint/reuse
failures, token-ID fallback and missing token IDs, telemetry gaps, watchdog,
probe cap, readiness 503/401/body, health credentials, listener ownership/auth,
  pre-spawn CPU/GPU, readiness CPU window, GPU-lock guards, exit code, cleanup,
  cooldown, budget, arm cap, residency timing, warm eligibility, S1 cold
  enforcement, missing fields, telemetry sample count, arm-window boundaries,
  immutable-limit overrides, cleanup timing, pre-spawn partial-cold abort
  evidence, preflight PSI aliases, pre-spawn spawned flag, observations, and
  abort evidence, including pre-abort cutoff, exact frozen shard roster,
  request-after-abort cutoff, post-wait quiet PSI samples, and SSE-only
  censoring.
