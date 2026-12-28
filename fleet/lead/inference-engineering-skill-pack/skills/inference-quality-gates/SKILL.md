---
name: inference-quality-gates
description: "Prove that a quantization, kernel, cache, draft-model, or engine change preserves model behavior. Use when precision, layouts, kernels, draft models, or serving configs change, or when a speedup is claimed and exact token IDs and teacher-forced NLL must be checked."
---

# Inference Quality Gates

## When to use

Use before accepting a speedup or behavior-changing change: quantization, kernel/layout changes, cache/replacement policies, draft models, speculative decoding, engine upgrades, or serving-config changes.

The gate is **exactness and quality first, performance second**. A faster candidate that fails the gate is not an optimization.

## Define the reference

Record:

- Model, tokenizer, quantization, and shard hashes.
- Runtime, binary, library hashes, commit, build flags.
- Precision, rounding, accumulation order, and any nondeterminism.
- Prompt set, seed, temperature, top-k/top-p, max tokens, context length.
- Reference token IDs and, where supported, teacher-forced NLL.
- Task-level quality set (held out from the tuning set, if possible).
- The declared tolerance and whether any approximate replacement is permitted.

## Procedure

1. **Run the reference** under the frozen identity and workload. Save raw outputs.
2. **Run the candidate** under matched hardware, config, and pressure. Save raw outputs.
3. **Compare exact token IDs.** Report match count, first divergence position, and the divergence distribution. Do not report only "looks the same."
4. **Compare teacher-forced NLL** at the recorded precision. Report max and mean delta, and any outlier positions.
5. **Run task-level quality** if the change is meant to affect capability. Report the metric, the sample, and the held-out status. Report gold-answer agreement separately from reference reproduction: disagreeing with a supplied answer is not an exactness failure when the archived model gives the same output.
6. **Apply the gate with three separate verdicts.** Report **correctness** (IDs/NLL/task quality), **measurement completeness** (exit status, summary, required samples, and required trace rows), and **speed comparability** (matched identity, workload, and in-run pressure). A run can pass correctness and fail completeness; it can pass both and still not support a speed claim. A missing trace arm blocks route parity but does not erase a score verdict.
7. **If the gate fails**, stop the performance claim. Either fix the change, declare the approximation, or roll back.

## Gates

- **Exactness:** token IDs match, or the first divergence and tolerance are explicitly accepted.
- **NLL:** teacher-forced NLL matches at the recorded precision, or the delta is bounded and explained.
- **Task quality:** no material regression on the held-out set; no cherry-picked examples.
- **Approximation:** any approximate replacement has an explicit owner decision and a quality/risk note.
- **Reproducibility:** raw outputs and the command are preserved.
- **Completeness:** exit status, summary, and required artifacts exist. Missing exit status or a required trace arm fails completeness even with intact token output.
- **Trace completeness:** derive the expected route-record count independently. For the paired forced JSON fixture, 29 consumed inputs × 40 layers = **1,160 route rows**; 58 engram calls are tracked separately. Truncated-but-consistent traces are not accepted on digest agreement alone.
- **Separate verdicts:** correctness, measurement completeness, and speed comparability are never collapsed into one pass/fail. Missing trace-off records block route parity only; unmatched pressure blocks only the speed claim.
- **Safety:** no production activation without a rollback and a health check.

## Common failure modes

- A few screens or a single prompt are treated as quality evidence.
- Tuning on the same cases used to claim generalization.
- Comparing NLL at different precision or with a different tokenizer.
- Hiding the first divergence behind an aggregate score.
- Treating disagreement with a supplied gold answer as a model-exactness failure when the archived model also disagrees; report the two agreements separately.
- Counting a trace that is truncated but internally consistent in both arms. Require an independently derived expected row count.
- Calling a 96-token run a pass from intact output alone when its exit status or summary is missing.
- Claiming "no quality loss" without a declared tolerance.
- Treating a vendor or self-reported card as an independent quality result.
- Accepting an approximate replacement because it is faster.
- A regression test that skips silently when its fixture cannot be found (for
  example a path relative to the working directory). Resolve fixtures from the
  script's own location and make a missing or wrong-length fixture a failure;
  a test that passes by not running is not evidence.
- Quoting a replay/approximation count without saying which policy variant
  produced it (for example, with or without a request-lifetime guard). Label
  the variant next to the number.

## Output

A quality card with: reference, candidate, exactness, NLL, task quality, tolerance, the three separate verdicts (correctness, measurement completeness, speed comparability), and the speed-claim status.

## When not to use

- No behavior-changing change; still record identity, but a full gate may be unnecessary.
- You need a performance ceiling; use [inference-bottleneck-model](../inference-bottleneck-model/SKILL.md).
- You are reviewing someone else's packet; use [inference-change-review](../inference-change-review/SKILL.md).

## Related skills

- [inference-baseline](../inference-baseline/SKILL.md) for the reference run.
- [inference-serving-triage](../inference-serving-triage/SKILL.md) for the activation/rollback.
- [inference-change-review](../inference-change-review/SKILL.md) for the acceptance review.
