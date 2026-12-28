---
name: inference-baseline
description: "Establish an exact, reproducible baseline for local LLM inference: freeze model/runtime identity, capture preflight and in-run pressure, run smoke/exactness checks, and save raw evidence. Use before optimizing, after a rebuild, or when a speed or quality number is disputed."
---

# Inference Baseline

## When to use

Use before any optimization, after a binary/library/model rebuild, when a prior speed number cannot be reproduced, or when the fleet needs a control for an A/B experiment.

Do not use the archive or a previous run as a matched speed control unless its model, runtime, workload, hardware, and in-run pressure are recorded and match.

## Inputs

- **Model:** path, shards, SHA-256, tokenizer, quantization.
- **Runtime:** executable and shared-library hashes, commit, build flags.
- **Hardware:** CPU, GPU, VRAM, RAM, NVMe, PCIe link, driver/CUDA, clocks, temperatures.
- **Config:** env vars, flags, context length, batch/concurrency, cache settings, precision.
- **Workload:** prompt, seed, max tokens, warmup, repeats, quality cases, and per-case stop and cache state.
- **Parity metadata:** for each generation case, `hash_input_kind` (`raw_bytes`, `normalized_text`, or `token_ids`), `stop_reason`, `generated_count`, `cached_prompt_count`, and `reset_policy`.
- **Window:** lock owner, preflight floor, services that must be off, stop conditions.

## Procedure

1. **Freeze identity.** Record the model shards and hashes, binary and library hashes, commit, tokenizer, config, and env. If any identity is unknown, mark the baseline incomplete.
2. **Capture preflight.** Record free VRAM, compute processes, memory/IO PSI, `MemFree`/`MemAvailable`/`Cached`/`SwapCached`, swap used, disk free, CPU/GPU temperatures, load, and the GPU lock. A quiet preflight is necessary but not sufficient.
3. **Run a smoke/exactness case first.** Prefer a small case with known output token IDs. For each case record the raw token IDs or text, `hash_input_kind`, `stop_reason`, `generated_count`, `cached_prompt_count`, and `reset_policy`. If the runtime supports it, also run teacher-forced NLL at the recorded precision. Stop if identity or exactness fails.
4. **Run the baseline.** Use the declared warmup and at least two repeats when variance matters. Save raw stdout/stderr, token IDs, timings, and the exact command.
5. **Capture in-run pressure.** Sample PSI, memory, swap, process RSS/IO, diskstats, GPU utilization/memory/clocks/temperature, and service state during the run. Do not rely on a single point.

   **The sampler must not take the run down with it.** Separate *optional
   counters* from *safety telemetry*:
   - optional counters (`/proc/<pid>/io`, `statm`, RSS): if the child exits
     during the read, preserve its exit code and output, mark the sample
     missing, and keep going;
   - safety telemetry (temperature, power): if it goes stale while the child is
     running, retry within a bounded safety interval, then stop if visibility
     is still lost — never run blind on thermals;
   - always write a partial summary with the stop reason, so a failed wrapper
     still leaves something usable.

   Keeping raw output does not make a run complete. A 96-token generation with
   intact output but a missing exit status or required summary fields fails
   acceptance; it may be analyzed offline only as **incomplete**. Record a
   safety stop, and identify any retry as a new attempt.
6. **Separate exactness from speed.** If the archive or prior run has a different identity or pressure history, use it for exactness only. Do not attribute a speed gap to an unrecorded cause.
7. **Write the baseline card** using the template below and attach the run packet.

## Separating model load from steady-state inference

1. Finish checksumming shards before the load window. Record the executable's embedded revision separately from the checkout HEAD. Verify the shared objects mapped by the live process, including CUDA overrides, against the manifest. If the source relationship is unknown, limit findings to the identified binaries.
2. Mark preflight, model load, warmup, timed requests and cleanup separately. Report load failures and pressure stops even when no tokens were produced. Keep a bounded wait and preserve every attempt. A retry with a revised gate starts a new comparison series.
3. On Linux, sample /proc/pressure/memory and /proc/pressure/io. For each resource and stall class, compute the fraction of interval time stalled as the difference in total microseconds divided by elapsed monotonic microseconds. Reject missing or decreasing counters. Record sample boundaries, gaps and overlap with adjacent phases. The avg10 field can still include model load after readiness. Use recent interval deltas alongside it and keep measuring through generation.
4. Declare the acceptable ranges and matching rule before comparing arms. Record effective expert slots and pinned bytes, since automatic sizing can change with other VRAM users. A clean preflight cannot rescue contended timing. Keep failed and unmatched pairs out of speed claims.
5. For a fixed-length chat stream require each expected case exactly once per run, an explicit cache count, predicted count, finish reason and stream terminator. Validate the joined visible text against each fixture. Text equality leaves token-ID and teacher-forced likelihood gates open.

### Verify a retry before accepting its results

In the Qwen4 screen, the first attempt stopped during startup. The second
returned server exit code zero with no measured responses. Neither produced a
speed sample. A third attempt changed the pressure gate and completed three
384-token requests after a 16-token warmup. Treat this as the first observation
in a new series. Verify the three prompt hashes against the fixture separately
from the three visible output hashes. Require explicit zero cached tokens for
a cache-disabled control. Report the process as warm after warmup.

### Measure prompt reuse against an unrelated control

1. Start each arm with the same uncached reset in one idle slot. Change only the opener's cache flag. Enable reuse for a changed lookup, an exact repeat and an unrelated question using the same chat template. Reverse arm order in a second run.
2. Record the requested flag, created snapshots, actual restorations and cached token count separately. Match each checkpoint event to its launch ID. Reject missing event lists. A zero-hit request is a valid outcome. Compare each arm with its own unrelated question before attributing hits to user content.
3. Compare elapsed time from opener start through repeat completion. Report unrelated latency separately. Mark resource pressure on each request, including resets. Keep a sequence with a contaminated timed request out of the clean timing comparison.
4. Change a queried value on each side of the checkpoint. Compare the edited request against uncached truth for the identical prompt. Stop on stale output. Check that the restored count does not exceed the common prefix of the fully rendered token sequences. Raw prompt offsets can miss template tokens.

For a snapshot of C tokens, test the first changed zero-based index at C−1, C and C+1. Keep the raw token arrays and compare the server's decision with the specific branch used for changed tails. If rendered IDs are unavailable, label any position inferred from server thresholds and state the alignment assumptions. In the [changed-tail test](https://github.com/kiraboshi/TuringServe/commit/39e0e09e6230cef227c00652363296c592dae0a5), the non-sliding-window path accepted equality at C. An exact repeat may take a different branch.

In the [Qwen4 two-checkpoint experiment](https://github.com/kiraboshi/TuringServe/tree/133c7d83bd5b4ad853ab0195c32fe34cfbcb8f56/docs/evaluation/q4-hybrid), an 80-row table restored 794 tokens after an uncached opener. Always-on caching restored 13, the same as its unrelated control. Unrelated requests ran faster with always-on caching. These observations apply to the tested fixture and are unsuitable as fixed pass thresholds.

### Trace alternating requests across checkpoint replacements

1. Probe the exact server binary and route with the intended method and authentication. A handler can exist in source while the executable omits its registration. Record the build and template, then compare rendered bytes and token IDs against the chat path using identical special-token flags. Keep renderer checks outside the timed window. Verify generated answers separately against isolated cold references.
2. For A → B → A → B, identify each snapshot by process, slot and creation event. Replay creates, removals, restores and resets in log order. A reset invalidates prior snapshots in that slot. A replacement at position 441 can also cover 442 tokens. If either snapshot could explain a hit, mark opener survival unknown.
3. Declare the required return visits and arm orders before starting. Apply the pressure limits to preflight, warmup and controls too. Record the first failed gate, completed calls by type and cleanup. Keep incomplete series out of speed comparisons.

For example, 215025 microseconds of I/O PSI some over 5.00036 seconds gives 4.30% stalled time. With a 2% limit, stop before issuing the next request. Two successful cold references and zero completed pairs support a correctness result for those references alone.

## Gates

- **Identity gate:** model, binary, libraries, config, and workload are recorded.
- **Exactness gate:** token IDs match the reference, or the first divergence and tolerance are explicitly declared.
- **Parity-fields gate:** each generation case records hash input kind, stop reason, generated count, cached prompt count, and reset policy. Missing fields make the baseline incomplete for a parity comparison; text-only agreement is not token parity.
- **NLL gate:** teacher-forced NLL matches at the recorded precision, or the delta is reported with a reason.
- **Repeat gate:** variance is reported; a single run is labeled preliminary.
- **Pressure gate:** preflight and in-run pressure are both recorded; unmatched pressure is reported next to the speed number. A model that mmaps far more than RAM creates its own memory/IO pressure, so a quiet preflight is expected even for a contended run; a preflight gate alone never certifies a speed measurement. Treat an in-run rise as *contended, not comparable*.
- **Safety gate:** no service, host, model, or production change without an owner, window, and rollback.

## Baseline card

```text
Run ID:
Purpose:
Model / shards / hashes:
Runtime / library hashes / commit:
Hardware / driver / CUDA / clocks / temps:
Config / env:
Workload / seed / max tokens / warmup / repeats:
Preflight: free VRAM, compute apps, PSI, mem/swap, lock
In-run: PSI, mem/swap, process RSS/IO, GPU, diskstats, temps
Exactness: token IDs, first divergence, NLL max/mean delta
Parity: hash input kind, generated count, stop reason, cached prompt count, reset policy, per-case label
Performance: wall, first token, decode tok/s, MB/token, throughput
Artifacts: paths + hashes
Completeness: exit status, summary, required samples/trace rows (pass/incomplete)
Blockers:
```

## Common failure modes

- A quiet preflight followed by high in-run PSI or swap traffic.
- Intact 96-token output with a missing exit status treated as a pass; or a
  safety-telemetry timeout retried without recording it as a safety stop.
- Different page-cache warmth, GPU clocks, or thermal state.
- Different binary or shared-library versions hidden behind the same model name.
- Qwen, the XMPP bridge, a desktop app, or another benchmark still using the GPU or RAM.
- No warmup, one run, or no raw token IDs.
- Comparing against an archive that did not record the relevant state.
- Treating a smoke test as a general quality result.
- Comparing only visible text or an aggregate "N/N" count; missing hash input kind, stop/cache/reset fields.

## Output

A baseline card, a run packet, and one of: **valid control**, **exactness-only reference**, or **incomplete**.

## When not to use

- You only need a quick qualitative check and will not make a performance or quality claim. Say so explicitly.
- You are reviewing a patch rather than establishing a control; use [inference-change-review](../inference-change-review/SKILL.md).

## Related skills

- [inference-profiling-ledger](../inference-profiling-ledger/SKILL.md) for telemetry and artifact layout.
- [inference-quality-gates](../inference-quality-gates/SKILL.md) for the quality decision.
- [inference-change-review](../inference-change-review/SKILL.md) for reviewing a baseline packet.
