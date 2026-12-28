---
name: inference-change-review
description: "Review an inference patch, benchmark claim, or acceptance packet for identity, exactness, matched controls, in-run pressure, safety, rollback, and claim quality. Use before merging, activating, or reporting a local inference result."
---

# Inference Change Review

## When to use

Use before accepting a patch, activating a serving change, merging an optimization, or reporting a speed/quality claim to the fleet or owner.

The reviewer's job is to separate **measured**, **projected**, **self-reported**, and **unproven** claims, and to block unsafe or unmatched changes.

## Review checklist

### Identity

- Model, shards, tokenizer, quantization, binary, shared libraries, commit, build flags.
- Config, env, precision, context, batch/concurrency, cache settings.
- Hardware, driver/CUDA, clocks, temperatures, and host state.

### Baseline and controls

- Is there a valid control? Is it matched on identity, workload, hardware, and pressure?
- Is the archive used only for exactness when its speed conditions are unrecorded?
- Warmup, repeats, variance, and raw outputs.
- Collector failures: optional counters may be marked missing without killing a finished run; stale safety telemetry must be retried and then stopped with a recorded reason. A partial summary is required.

### Change and mechanism

- What is the one variable changed? What is the expected effect and why?
- Is the measured effect consistent with the mechanism?
- Are there interactions with other changes or services?

### Quality

- Exact token IDs, first divergence, teacher-forced NLL, task quality.
- Declared tolerance; any approximate replacement.
- Held-out set; no tuning on the reporting set.
- Separate the three verdicts: correctness, measurement completeness, and speed comparability. A missing trace arm blocks route parity only; it does not erase a score verdict.

### Completeness and trace

- Exit status, summary, required samples, and required artifacts. Intact output with a missing exit status or summary fails completeness.
- Expected vs actual trace positions, layers, and records, derived independently. Check route digest, the trace-on/off arm, and separate engram rows; a truncated-but-consistent trace is not a pass.

### Performance

- Workload, concurrency, token counts, hardware, clocks, thermals.
- Preflight **and** in-run PSI/swap/load.
- Bytes/token, hit/miss, read amplification, non-executing ticks.
- Is the speed claim compared at matched pressure?

### Safety and operations

- No unapproved host tuning, swap/readahead changes, cache drops, reboots, or service changes.
- GPU lock, window, services off, and stop conditions.
- No secrets in logs or chat.
- Rollback command and post-rollback health check.

### Claims

- Is each number labeled measured, projected, vendor-reported, self-reported, or independent?
- Is a ceiling presented as a guarantee?
- Is a single run presented as general?

## Verdict

Return one of:

- **Accept** — evidence is sufficient for the stated claim.
- **Accept with caveats** — usable, but the listed limits must be carried forward.
- **Need more evidence** — the claim is not yet decidable.
- **Reject** — a gate failed, the comparison is unmatched, or the change is unsafe.

Include blocking and non-blocking findings, with file/line or artifact references.

## Common reject reasons

- Preflight-only comparison; in-run pressure missing or different.
- Unmatched binary, library, model, precision, or workload.
- Single run, no warmup, or variance unreported.
- Quality gate missing or failed.
- Intact output with missing exit status/summary treated as a pass.
- A truncated-but-internally-consistent trace accepted without an independently derived expected count.
- Approximate replacement not declared.
- No rollback or no post-change health check.
- Production default changed without approval.
- A ceiling or vendor card presented as a measured result.

## Output

A review note with: scope, verdict, blocking findings, non-blocking findings, missing evidence, and the next action.

## When not to use

- You are establishing the baseline itself; use [inference-baseline](../inference-baseline/SKILL.md).
- You are running the experiment; use the relevant execution skill.
- You are only checking a documentation link; a lightweight check is enough.

## Related skills

- [inference-baseline](../inference-baseline/SKILL.md)
- [inference-quality-gates](../inference-quality-gates/SKILL.md)
- [inference-profiling-ledger](../inference-profiling-ledger/SKILL.md)
- [inference-serving-triage](../inference-serving-triage/SKILL.md)
