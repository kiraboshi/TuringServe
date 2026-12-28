---
name: inference-serving-triage
description: "Preflight, deploy, and triage local inference serving changes: GPU locks, free-VRAM floors, OOM, engine config, service recovery, and rollback. Use when starting a GPU window, changing a serving config, or recovering a service."
---

# Inference Serving Triage

## When to use

Use when starting a declared GPU window, changing a serving config, recovering a local model service, or diagnosing an OOM, stall, crash, thermal problem, or lock contention.

This skill is about **safe, reversible serving changes**. It is not a license to restart production.

## Inputs

- Owner, window, GPU lock, preflight floor, services that must be off, and stop conditions.
- Current service state, ports, PIDs, config, env, model, and engine version.
- Previous known-good config and the rollback command.
- A smoke prompt and exactness check.
- Telemetry: free VRAM, compute apps, PSI, memory/swap, temperatures, logs.

## Procedure

1. **Confirm authority.** Who owns the GPU, what is the window, what must be off, and what is the stop condition? Do not start without a lock or an explicit owner.
2. **Preflight.** Check free VRAM against the declared floor, no competing compute processes, memory/IO PSI, swap, disk, temperatures, and service state. Record the exact values.
3. **Freeze the config.** Engine, model, quantization, context, batch/concurrency, ports, env, flags, and any cache settings. Write them down before starting.
4. **Start with a smoke request.** Verify health, a short generation, and exactness. If the smoke fails, stop and roll back; do not proceed to benchmarking.
5. **Run the declared workload.** Capture in-run telemetry and raw outputs. Do not tune mid-run without a new run ID.
6. **Triage with evidence.** For OOM, check VRAM, host memory, swap, KV/context, batch, and other processes. For slow first token, check load, page faults, queueing, and warmup. For low decode, check bandwidth, compute, cache misses, and non-executing ticks. For crashes, check logs, signals, driver, and thermals.
7. **Roll back on failure.** Restore the previous service/config, verify health, and record what changed and what was restored.

## Guardrails

- No production default change without the owner and a rollback.
- No concurrent GPU compute during a benchmark window.
- No host tuning, cache dropping, reboot, or service stop without approval.
- No secrets in logs or chat; redact tokens, passwords, and credentials.
- No "it seems fine" after a failed smoke test.
- No benchmark claim without the quality gate if the change affects behavior.
- Do not let an optional counter failure kill a completed run, and do not continue blind when safety telemetry is stale. Record any safety stop and separately identify any retry.

## Output

A preflight card, a triage table (symptom → evidence → cause → action), and a rollback record with the verification result.

## When not to use

- You are not changing or recovering a service; use baseline/profiling.
- You need a quality decision on a quantized/engine change; use [inference-quality-gates](../inference-quality-gates/SKILL.md).
- You need to review a proposed serving patch; use [inference-change-review](../inference-change-review/SKILL.md).

## Related skills

- [inference-baseline](../inference-baseline/SKILL.md) for the control.
- [inference-quality-gates](../inference-quality-gates/SKILL.md) for the behavior gate.
- [inference-profiling-ledger](../inference-profiling-ledger/SKILL.md) for telemetry and evidence.
