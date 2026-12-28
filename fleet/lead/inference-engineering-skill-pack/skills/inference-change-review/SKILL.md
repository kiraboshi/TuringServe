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
- For each generation case: `hash_input_kind` (`raw_bytes`, `normalized_text`, or `token_ids`), `stop_reason`, `generated_count`, `cached_prompt_count`, and `reset_policy`.
- Read the parity label: `exact_token_parity` requires matching token-ID hashes and matching stop/count/cache/reset fields. `token_ids_unmatched_cache`, `text_only_agreement`, `task_only_agreement`, `parity_failure`, and `not_established` do not pass token parity. Same visible text with a changed EOS/length stop or cache reuse must not pass token parity or matched timing.
- Separate the three verdicts: correctness, measurement completeness, and speed comparability. A missing trace arm blocks route parity only; it does not erase a score verdict.

### Completeness and trace

- Exit status, summary, required samples, and required artifacts. Intact output with a missing exit status or summary fails completeness.
- Expected vs actual trace positions, layers, and records, derived independently. Check route digest, the trace-on/off arm, and separate engram rows; a truncated-but-consistent trace is not a pass.

### Performance

- Workload, concurrency, token counts, hardware, clocks, thermals.
- Preflight **and** in-run PSI/swap/load.
- Cache state, `cached_prompt_count`, and reset policy. A cache reuse difference blocks a matched-timing claim; label a cache treatment as its own treatment, not a matched control.
- Bytes/token, hit/miss, read amplification, non-executing ticks.
- Is the speed claim compared at matched pressure?

### Timing and CPU cost

- Bind each request to its launch with paired monotonic and wall-clock readings. Reject replayed rows, overlapping launches and server decode durations longer than the enclosing client interval beyond documented clock precision.
- Record the actual send time after connection and guard checks. For CPU cost, bracket the measured requests with readings from the same process and start time. State whether the bracket includes prefill, streaming and gaps. Reject missing, decreasing or unexpectedly unchanged counters.
- For Linux process ticks, divide the sum of user and system tick deltas by the measured clock rate and generated token count. At 100 Hz over 1152 tokens, one tick is 0.00868 ms/token. With truncated endpoints, two fields and equal token counts, a paired difference below four ticks can be rounding alone. Scheduling and sampling add separate uncertainty.
- Keep the original launch pairs. State how mixed directions, ties and failed warmups affect the verdict before collecting results. Report a stricter retrospective filter separately.

### First content in streamed chat

- Define the event before benchmarking. For the Qwen4 chat reader, start a monotonic clock immediately before the POST and stop on the first nonempty `delta.content` string, including whitespace. Record reasoning separately. A role, progress update or empty string alone leaves the clock running. Reject a response with no content.
- Separate handler entry, task enqueue and dequeue, slot start, first sample, first content enqueue, HTTP write and client parsing. Queue wait needs timestamps at both ends of the queue. Client time to first content minus server `prompt_ms` is an unattributed residual. Neither the HTTP write nor client parsing measures when a glyph appeared.
- In the [offline regression](https://github.com/kiraboshi/TuringServe/blob/921e59d66576c6342a3ad4906bb2c5724596bc8b/scripts/q4/test_parse_stream_first_content.py), advance the clock once per stream event. Send role, progress, reasoning, empty content, a space and the letter a at 1 through 6 ms. Expect 5 ms and a hash of `" a"` including the leading space. Verify that timing the first event or the last content fails the test.

### Safety and operations

- No unapproved host tuning, swap/readahead changes, cache drops, reboots, or service changes.
- GPU lock, window, services off, and stop conditions.
- No secrets in logs or chat.
- Rollback command and post-rollback health check.

### Rehearse shutdown before a live comparison

- Use a disposable local process to test a blocked response, stalled sensor, rejected guard and delayed dispatch. Check actual sends at the receiving end. A rejected guard must prevent the request.
- Arm an independent watchdog before warmup. Record each sensor’s acquisition time through cleanup. A later successful poll cannot restore missing coverage.
- Signal the owned process before waiting for workers. Verify exit, listener closure, GPU release and removal of temporary credentials even when telemetry has expired. Keep the resource reserved if release is uncertain. Confirmed release can free the resource while missing telemetry still invalidates the run.
- Record what the rehearsal could establish. A CPU fixture cannot demonstrate loaded GPU polling cadence or actual VRAM recovery.

For a worked example, use the [Qwen4 benchmark review checklist](https://github.com/kiraboshi/TuringServe/blob/8bfe183/docs/evaluation/q4-hybrid/benchmark-review.md). Its offline tests cover collection, loopback transport and scoring. Choose pressure and timing limits for the target workload before running a new comparison.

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
- Hash equality without a `hash_input_kind`, or "N/N identical texts" presented as token parity.
- Same visible text with a changed EOS/length stop or cache reuse presented as token parity or matched timing.
- Per-case stop reason, generated count, cached prompt count, or reset policy missing; only an aggregate reported.
- A cache reuse difference hidden inside a "matched" timing claim.

## Output

A review note with: scope, verdict, parity label (including `text_only_agreement` when applicable), blocking findings, non-blocking findings, missing evidence, and the next action.

## When not to use

- You are establishing the baseline itself; use [inference-baseline](../inference-baseline/SKILL.md).
- You are running the experiment; use the relevant execution skill.
- You are only checking a documentation link; a lightweight check is enough.

## Related skills

- [inference-baseline](../inference-baseline/SKILL.md)
- [inference-quality-gates](../inference-quality-gates/SKILL.md)
- [inference-profiling-ledger](../inference-profiling-ledger/SKILL.md)
- [inference-serving-triage](../inference-serving-triage/SKILL.md)
