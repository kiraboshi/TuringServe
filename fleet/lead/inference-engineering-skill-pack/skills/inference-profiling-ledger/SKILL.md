---
name: inference-profiling-ledger
description: "Instrument and preserve local inference evidence: PSI, /proc memory and I/O, GPU telemetry, per-thread CPU, raw logs, and a run ledger. Use when a result must be reproducible, audited, or compared across runs."
---

# Inference Profiling and Ledger

## When to use

Use when a result will be used for a decision, when a run must be reproducible, or when the fleet needs to compare pressure, memory, and performance across runs.

The output is a **run packet** that a reviewer can inspect without rerunning the experiment.

## What to capture

**Identity:** model, shards, hashes, tokenizer, runtime/library hashes, commit, config, env, command. In the current packets `identity.json['sha256']` is an **absolute path → hash** map; compare by path key and note any library loaded at runtime outside the pinned set.

**Preflight:** free VRAM, compute apps, `/proc/pressure/{cpu,memory,io}`, `/proc/meminfo` (MemFree, MemAvailable, Cached, SwapCached), `/proc/swaps`, disk free, temperatures, load, GPU lock.

**In-run:** the same fields at fixed intervals, plus `/proc/PID/status`, `/proc/PID/smaps_rollup`, `/proc/PID/io`, `/proc/PID/task/*/stat`, `/proc/diskstats` for the model/swap device, GPU utilization/memory/clocks/temperature/power, service state, and logs.

**Trace (when enabled):** expected vs actual consumed positions and layers, route digest, trace-on/off arm, separate route and engram records, and the scope of any `disk_delta` counter.

**Startup timing and pin coverage**

For Qwen4, capture one serial startup per log. Check the five host intervals (index, mapping initialization, buffer setup, data loading and pinning) separately from registration totals. A complete trace establishes host timing only. Keep failed or partial durations diagnostic and leave missing counters unknown. An explicit zero is a measurement.

Select the manifest from verified shard hashes. With `startup_trace.py --pin-manifest qwen4-f24fad17`, report aggregate coverage only when the pin phase is `ok` and `pin_check.status` is `aggregate_match` (120 registrations and 13,270,777,856 bytes for the 40-layer trunk). Five successful intervals with 119 registrations and 13,168,017,408 bytes still give `complete=true` and `short`. The 98 MiB deficit alone cannot identify a tensor or explain the cause. Even exact totals leave tensor identities unverified.

**Experiment:** prompt, seed, max tokens, warmup, repeats, token IDs, `hash_input_kind`, `stop_reason`, `generated_count`, `cached_prompt_count`, `reset_policy`, NLL, per-step timings, quality results, raw stdout/stderr. Visible text alone is not token parity.

**Context:** who ran it, when, on which host, under which lock, with which services off, and what changed since the last run.

## Procedure

1. **Create a run directory** and a manifest before the run. Include the command and config.
2. **Sample at a declared interval.** Record min/median/max, not just a single point.
3. **Separate preflight from in-run.** A quiet preflight does not predict in-run pressure.
4. **Separate process from system.** Pair process I/O with diskstats; do not attribute other processes' traffic to the run.
5. **Preserve failed runs and negative controls.** They are part of the evidence.
6. **Keep optional counters optional; make safety telemetry fail closed.** If the child exits during a `/proc` read, preserve its exit code and output, mark the sample missing, and continue. If temperature or power telemetry goes stale while the child is running, retry within a bounded safety interval and stop if visibility is still lost. Always write a partial summary with the stop reason. Raw output without the required exit status or summary still fails measurement completeness.
7. **Write a short report** that maps each claim to a file, a metric, or a gate.
8. **Hash the artifacts** and keep the raw files. Do not overwrite a previous run.

## Guardrails

- No screenshots as the only evidence.
- No optional-counter failure allowed to kill a completed run; no continued run after safety telemetry is stale. Do not omit the partial summary or safety-stop reason.
- Do not sum concurrent wait times as if they were additive.
- Do not infer page-cache hits from `RssFile` alone.
- Do not compare runs with different in-run pressure without saying so.
- Do not preserve only generated text when making a parity claim; store the per-case stop/cache/reset metadata and raw token IDs or the labeled text hash.
- Do not include credentials, tokens, or private prompts in a shared packet.
- Do not delete raw evidence to make a summary cleaner.

### Verify the denominator before comparing throughput

Trace a reported counter to the increment site in the tested build. Record its scope, reset behavior, included phases and excluded events. For example, a graph cache hit counter omits misses and may include prefill. Dividing generated tokens by its delta cannot establish tokens per decode execution. Require a decode-specific count covering hits and misses. If unavailable, report the hit count separately and leave executions unknown. For speculative decoding, distinguish draft proposals, accepted tokens, verification steps and final emitted tokens.

### Align samples to each request

Record wall time at request start and monotonic timestamps at both edges. When the sampler uses wall time, select samples from the recorded wall start through that start plus the monotonic duration. Check for clock jumps and report empty windows as missing data. The first sample can precede model load by tens of seconds. Test the join with an idle sample before load and verify that its clock stays out of the request range.

Use pressure counter deltas measured at the request boundaries. For a microsecond counter, divide its delta by 10,000 times elapsed seconds to obtain percent. Apply thresholds before rounding. In a repeated-prompt screen, keep warmup separate and compare eligible positions across runs. In the [two-run example](https://github.com/kiraboshi/TuringServe/commit/4b20e83153eb09f4b409fbd428b397b8c1ef884a), positions 1 and 3 qualified in one run and 1 and 4 in the other. Only position 1 overlapped, so the data could not establish a repeated trend.

### Check phase labels before attributing CUDA work

With TuringServe row and dense tracing enabled, group by submission and
microbatch, then inspect the split, view bounds and invocation. Keep mixed
or missing request and phase labels unknown. Continuous batching can mix
prompt and generation rows. The legacy `q4trace::target_graph` label uses
the generating list for the whole batch and can even label a prompt-only
retry slice as decode. Never use it to fill an unknown phase.

A verify operation includes its sampled anchor. A row record marks an
attempt, so require separate outcome evidence before counting successful
work or deduplicating retries. Direct and capture records show host
selection. Replay supplies no new node selections. Validate completion
and scratch reuse separately.

## Output

A run directory with a manifest, raw logs, telemetry files, exactness/quality files, and a short report. Use [the run-packet template](../../templates/run-packet.md) and [the evidence schema](../../references/evidence-schema.md).

## When not to use

- You are defining the control or running the experiment itself; use [inference-baseline](../inference-baseline/SKILL.md).
- You only need a qualitative smoke check; still record identity, but a full packet may be overkill.
- You are making a theoretical projection with no run; use [inference-bottleneck-model](../inference-bottleneck-model/SKILL.md).

## Related skills

- [inference-baseline](../inference-baseline/SKILL.md) for the control.
- [inference-memory-hierarchy](../inference-memory-hierarchy/SKILL.md) for memory pressure.
- [inference-change-review](../inference-change-review/SKILL.md) for the review.
