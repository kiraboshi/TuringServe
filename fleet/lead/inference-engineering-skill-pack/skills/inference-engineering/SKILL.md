---
name: inference-engineering
description: "Route local LLM inference-engineering work to the right discipline: baseline, bottleneck model, memory hierarchy, quality gates, serving triage, profiling ledger, or change review. Use when planning, running, or reviewing local inference experiments, especially SSD/RAM/VRAM tiering, expert or KV caches, quantization, or serving changes."
---

# Inference Engineering

## When to use

Use this as the entry point for local inference work on constrained hardware: a model that is too large for VRAM, an expert/KV-cache tiering design, a quantization or kernel change, a serving incident, or a disputed speed/quality claim.

This pack is a **process skill pack**, not a runner. It tells the agent which evidence to collect, which gates to apply, and which specialist procedure to load. It does not authorize a GPU run, a service change, a host tuning change, or a production default change.

## First decide the lane

Choose **one** primary lane. Do not load every skill in the pack.

| The question is... | Load | Primary output |
|---|---|---|
| "What is the control, and is it exact?" | [inference-baseline](../inference-baseline/SKILL.md) | Baseline card + run packet |
| "What is the theoretical ceiling, and what is binding?" | [inference-bottleneck-model](../inference-bottleneck-model/SKILL.md) | Conditional ceiling table + experiments |
| "What should live in VRAM, RAM, or SSD?" | [inference-memory-hierarchy](../inference-memory-hierarchy/SKILL.md) | Tier ledger + hit/miss + pressure |
| "Did this quantization/kernel/engine change preserve behavior?" | [inference-quality-gates](../inference-quality-gates/SKILL.md) | Quality card + pass/fail |
| "Start, recover, or roll back a serving change?" | [inference-serving-triage](../inference-serving-triage/SKILL.md) | Preflight/triage/rollback record |
| "Collect evidence that survives review." | [inference-profiling-ledger](../inference-profiling-ledger/SKILL.md) | Manifest + raw evidence + ledger |
| "Review a patch, claim, or acceptance packet." | [inference-change-review](../inference-change-review/SKILL.md) | Review verdict with blockers |

If two lanes seem to apply, start with **baseline** unless the question is explicitly a ceiling, memory, or quality question. Baseline evidence is the input to every other lane.

## Non-negotiable rules

1. **Exactness before speed.** A faster number with different token IDs or NLL is not an optimization until the quality gate says it is acceptable.
2. **Matched controls.** Compare the same model, binary, libraries, workload, precision, hardware, and pressure state. If the archive or a prior run does not record the relevant state, it is an exactness reference, not a matched speed control.
3. **Preflight is not in-run pressure.** A quiet preflight can turn into high memory/IO pressure inside the run. Record both. A model that mmaps far more than RAM creates its own memory/IO pressure: a quiet preflight is the **expected** state even for a contended run, so a preflight gate alone never certifies a speed measurement. Treat an in-run rise as *contended, not comparable*.
4. **Raw evidence, not screens.** Preserve token IDs, NLL, raw logs, timings, and telemetry files. A screenshot is a pointer, not a measurement.
5. **No unapproved changes.** Do not change host settings, swap/readahead, services, model files, serving defaults, or production config without an explicit owner, a window, and a rollback.
6. **No approximate replacement by default.** A quantized, pruned, speculative, or otherwise approximate change needs an explicit decision and a quality gate.
7. **One variable at a time.** If two things changed, the claim is about the pair, not either one.
8. **Label the evidence.** Say whether a number is measured, projected, vendor-reported, self-reported, or independent.
9. **Text is not tokens.** Record the hash input kind (`raw_bytes`, `normalized_text`, or `token_ids`) and label text-only agreement explicitly. Token parity requires token-ID hashes plus matching stop reason, generated count, cached prompt count, and reset policy; a changed EOS/length stop or cache reuse cannot pass token parity or matched timing.

## Required context

Before running or reviewing anything, establish:

- **Model:** name, path, shard count, hashes, tokenizer, quantization.
- **Runtime:** executable and shared-library hashes, commit, build flags.
- **Hardware:** CPU, GPU, VRAM, RAM, NVMe/PCIe link, driver/CUDA, thermals.
- **Config:** env vars, flags, context length, batch/concurrency, cache settings, precision.
- **Workload:** prompt, seed, max tokens, warmup, repeats, quality cases, and per-case stop and cache state.
- **Window:** GPU lock owner, preflight floor, services that must be off, stop conditions.
- **Rollback:** previous config/service state and the health check that proves recovery.

The current local snapshot is in [local-context-2026-12-28.md](../../references/local-context-2026-12-28.md). It is a dated observation, not a rule; re-verify it before using it in an acceptance decision.

## Output

Return a short note with four parts:

1. **Decision:** what you recommend, and at what confidence.
2. **Evidence:** the exact files, commands, hashes, and gates behind the decision.
3. **Blockers:** what is missing, what is unproven, and what could change the answer.
4. **Next lane:** the single next skill to load.

Use [the run-packet template](../../templates/run-packet.md) when a result needs to survive review.

Keep three verdicts separate: **correctness**, **measurement completeness**, and **speed comparability**. A run can pass correctness and fail completeness; it can pass both and still not support a speed claim.

## When not to use

- Model training, fine-tuning, or dataset work unrelated to inference behavior.
- Prompt-only experiments with no inference performance or quality claim.
- A quick qualitative smoke test where the result will not be used for a decision; label it as such and do not dress it as an acceptance result.
- Any request to change production serving or host settings without the owner and rollback in place.

## Related skills

All specialist skills are in the pack README: [inference-engineering-skill-pack](../../README.md).
