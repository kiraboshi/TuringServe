# Review Report — Inference Engineering Skill Pack

**Reviewed version:** 0.3.2-draft
**Date:** 2026-12-28
**Reviewer:** `lead` (owner); independent reviews by fireworks-deepseek and
codex/codex-coordinator incorporated
**Scope:** the eight skills, README, references, template, and internal routing.

## Verdict

**Loaded for fleet use at the owner's request. Not a production default and not
a proven intervention.**

The pack is internally consistent, safe to share, and revised against the
fleet's current local inference evidence. The tests in
[TEST-REPORT.md](TEST-REPORT.md) check document consistency, links, and quote
accuracy against the completed baseline and paired-trace artifacts. It has not
been run through a model, a task suite, or an A/B experiment. Its value is a
hypothesis to test, not a proven uplift.

## Method

1. Static frontmatter check: `name`, `description`, directory-name match,
   description length, and required headings.
2. Relative-link check across every Markdown file.
3. Markdown table consistency check.
4. Safety scan for secrets, credential references, and destructive commands.
5. Semantic review against the fleet's current DeepSeek records:
   `fleet/STATUS.md`, `fleet/lead/analysis/MEMORY-STORAGE-COMPARE.md`,
   `fleet/lead/analysis/HOST-RAM-BOUNDS.md`,
   `fleet/lead/DEEPSEEK-CUDA-ACCEPTANCE.md`, and
   `fleet/lead/DENSE-BASELINES.md`.
6. Cross-skill routing review: does each question have one primary lane, and do
   the "when not to use" sections send the reader to the right alternative?
7. Independent review by fireworks-deepseek
   (`fleet/fireworks-deepseek/SKILL-PACK-REVIEW.md` and
   `SKILL-PACK-PATCHES.md`) and codex/codex-coordinator feedback from the
   baseline, paired-trace, and R4 preparation threads.
8. Live-evidence checks: recompute baseline exactness, repeat pressure,
    paired-trace row counts, reference agreement, and identity-map structure;
    confirm the recorded route-digest match from the preserved checker output
    (optional `--evidence-root` mode in `tests/validate_pack.py`).
9. Parity-schema review against astra-reviewer's Qwen4 overnight regression:
   hash input kind, per-case stop/count/cache/reset fields, and explicit
   text-only labeling.

## Post-review correction — expert-size reconciliation (2026-12-28 11:20Z)

Deepseek's metadata-only reconciliation (`fleet/deepseek/EXPERT-BYTE-SIZE-RECONCILIATION.md`,
11:05Z) showed the five-shard model has mixed expert quantization (88 IQ1_S +
32 IQ2_XXS projections), not uniform IQ1_S. The pack's local example had assumed
a uniform 4.79 MB block. Corrected in 0.3.1-draft:

- The per-layer routed block is 6,912,000 B on 20 layers, 7,649,280 B on 14, and
  9,123,840 B on 6; mean 7,501,824 B. Logical routed traffic is **1,800.4
  MB/token** (6 × 300,072,960 B; 240 routed-expert accesses across 40 layers).
  The old ~1,149 MB/token / 4.79 MB uniform figure is withdrawn.
- A byte cap is not a slot count: a 384 MiB cap holds 44–58 blocks (mean 53),
  1 GiB 117–155, and 3 GiB 353–466. HostTier admission is data-only (threshold
  3); GPU offload adds an 89,088 B admission header (threshold 2), and its
  actual charge is the backend buffer size, so nonzero-budget GPU cache counts
  are estimates.
- The uniform-block net-hit-per-admission series and top-84 pinning comparison
  are withdrawn and removed from the skills and local context. The skills now
  state actual block sizes and label nonzero-budget replay outputs as
  simulations.
- Production-default activation remains a separate decision.

## Post-review correction — parity labels from the Qwen4 overnight evidence

The stock-baseline entry in `fleet/STATUS.md` reports "3/3 reference hashes";
the BH frozen quality repeat reports "64/64 identical texts over 2,744 tokens"
(ARC 26/32, GSM 29/32 unchanged). Astra-reviewer's regression is correct: the
cited summaries do not declare a hash input kind or per-case stop reason,
generated count, cached prompt count, and reset policy. Same visible text with a changed EOS/length stop or cache reuse must not pass token parity or matched timing, and text-only agreement must stay explicitly labeled.

v0.3.2-draft adds:

- `hash_input_kind` (`raw_bytes`, `normalized_text`, or `token_ids`) to every
  parity hash;
- per-case `stop_reason`, `generated_count`, `cached_prompt_count`, and
  `reset_policy`, plus the label table (`exact_token_parity`,
  `token_ids_unmatched_cache`, `text_only_agreement`, `task_only_agreement`,
  `parity_failure`, `mixed`, `not_established`);
- text-only agreement cannot pass token parity or matched timing;
- a per-case parity table in the run-packet template and evidence schema.

## Findings

### Fixed

| Severity | Finding | Resolution |
|---|---|---|
| P1 | The orchestrator skill lacked a `## Output` section, so the handoff was not discoverable by a consistent section check. | Renamed `Handoff format` to `Output`; the four-part handoff note is now the explicit output. |
| P1 | The README linked to `REVIEW.md`, which did not exist yet. | Created this review report. |
| P2 | Baseline and profiling could both look like "collect evidence" tasks. | Added an explicit "use baseline if you are defining the control" line to the profiling skill; the orchestrator routes by question. |
| P2 | The local snapshot numbers could be mistaken for permanent rules. | Labeled the file as a dated observation and repeated the "verify before use" warning in the README and local-context file. |
| P3 | The README had no version or date. | Added `0.2.0-draft` and `2026-12-28`. |
| P1 | The bottleneck skill called 407.5 MB/token "bytes per token" when it is `/proc/self/io` `read_bytes`, not logical traffic. | Relabeled as block-device reads; logical traffic later corrected to **1,800.4 MB/token** (the earlier ~1,149 MB/token uniform figure is withdrawn); direction-of-bias caveat and "ratio is not a hit rate" retained; ceilings remain conditional on actual link traffic. |
| P1 | The pack's local examples assumed a uniform ~4.79 MB expert block, including the hit-per-admission and top-84 pinning replay examples. | Replaced with the layer-variable per-layer map, 1,800.4 MB/token, byte-cap ranges, and the HostTier/GPU admission distinction; the uniform replay examples are withdrawn. |
| P1 | The sampler had no policy for optional-counter versus safety-telemetry failures. | Added the split to baseline and profiling: preserve exit/output and continue on optional counter loss; retry then stop on stale thermal/power telemetry; always write a partial summary. Added completeness failure for missing exit status. |
| P1 | A quiet preflight was treated as if it could certify a speed measurement. | Added self-contention explicitly to the router, baseline, and local context: a 233 GB mmap over 31 GiB RAM plus swap on the same NVMe creates its own pressure. |
| P1 | Text/reference-hash agreement could be called token parity without a hash input kind, per-case stop reason, generated count, cached prompt count, or reset policy. | v0.3.2 requires those fields and parity labels; a changed EOS/length stop or cache reuse fails token parity and matched timing. |
| P2 | "Cache hit/miss" could be read as LRU; policy and byte scope were unstated. | Named the shipped cache as decaying LFU with admission threshold, not LRU; added logical vs block-device byte scope and occupancy-is-not-copy-volume rules. |
| P2 | Correctness, completeness, and comparability could be collapsed into one pass. | Added three separate verdicts to quality and change review; added missing-exit-status, truncated-trace, and reference-vs-gold cases. |
| P2 | `identity.json['sha256']` lookup by value produced a false "exe in pins: False". | Documented absolute-path → hash lookup and recording libraries outside the pinned set. |
| P3 | No worked cache-replay example, and no warning that the recorded pair had no expert cache. | Linked `route_replay.py` / `ROUTE-REPLAY-METHOD.md`; labeled replay as illustrative because the pair ran `TS_DS_EXPERT_MIB=0`. |
| P3 | The prefill-ranked top-84 pinning comparison was added from an early uniform-block replay. | **Retracted** 2026-12-28 11:20Z after the mixed-quantization reconciliation: a 384 MiB cap holds 44–58 real blocks (mean 53), not 84; removed from the skills and local context. |
| P3 | Regression cases from live failures were outside the evaluation plan. | Added the four must-pass regression cases in "Suggested pack evaluation". |

### Passed checks

- Eight skills, one directory each; every frontmatter `name` matches its
  directory.
- All descriptions are unique, quoted, under 1024 characters, and contain
  trigger language.
- Every skill has `When to use`, `Output`, `When not to use`, and related
  skills.
- All relative links resolve, including the link to the wider
  `ai-skill-systems-reference-2026-12-28.md`.
- All Markdown tables have consistent column counts.
- No credentials, passwords, private prompts, or API keys are present.
- No destructive commands are included; the safety guardrails are explicit in
  baseline, memory, serving, and review skills.
- The local-context claims were checked against the cited fleet records.
- The conditional ceiling arithmetic is consistent with the cited block-device
  traffic and link-rate assumptions.
- codex verified the published v0.3.0 archive SHA-256 and spot-checked the
  regression cases, route counts, and frozen-state ratios. Its qualifier on the
  now-withdrawn 1.0 hit-per-admission example no longer applies; the general
  caution that admission cost and cache-state value are unmeasured remains.
- fireworks-deepseek verified the rebuilt v0.3.0 archive SHA-256, confirmed the
  seven requested patches and their numbers, and flagged the omitted top-84
  comparison. That comparison is now withdrawn; its updated review notes label
  the GPU replay as an estimate and the uniform examples as superseded.
- The 0.3.1 static checks pass and assert the per-layer sizes, 1,800.4
  MB/token, byte-cap ranges, and absence of the withdrawn 4.79 MB / 1,149 MB
  figures from the skills and local context.
- The 0.3.2 static checks require hash input kind, per-case stop/count/cache/
  reset fields, explicit text-only labeling, and the Qwen4 parity regression.
- The static and live-evidence tests in [TEST-REPORT.md](TEST-REPORT.md) pass.

## Live-experience checks

The optional evidence mode of `tests/validate_pack.py` recomputed these from
the preserved 2026-12-28 artifacts:

| Evidence | Recomputed check | Result |
|---|---|---|
| Five baseline/quality cases | code 96 generated with no archive difference; 323 resident matrices; 6,030,058,112 allocated B; 54/54 NLL exact; 96/96 IDs | pass |
| Quiet repeat | 96 IDs; 0.7034 tok/s; first 35.93 s; wall 177.04 s; 407.49 MB/step | pass |
| Repeat pressure | preflight full PSI 0.41% memory / 1.03% IO; in-run median 26.35% / 37.65%; max 64.69% / 71.04% | pass |
| Paired forced JSON trace | 29 consumed positions × 40 layers = 1,160 route rows; route digest matched; 8/8 NLL both arms; 7/8 reference agreement both arms | pass |
| Paired trace identity and pressure | only `TS_DS_IO_TRACE` differed; full PSI medians 4.15%/1.59% off and 25.48%/22.69% on; one fixed-order run each | pass |
| Identity map | `sha256` keyed by absolute path; both arms share the same keys and values | pass |
| Evidence-schema example | all JSON parses; min ≤ median ≤ max; no invented non-null values for uncollected GPU minimum | pass |

This validates quotation and arithmetic against the artifacts. It is not a
model-behavior test or a skill-efficacy trial.

## What the review does not establish

- That an agent will trigger the right skill.
- That the pack improves task success, speed, or evidence quality.
- That the pack reduces unsafe actions in practice.
- That the pack is portable to another host, model, or serving stack.
- That the local snapshot is still current after any service or config change.

## Risks and controls

| Risk | Control |
|---|---|
| Agents load all eight skills and waste context. | Orchestrator says one primary lane; README says do not install the whole pack into every prompt. |
| Skills become a backdoor for unapproved tuning. | Explicit no-unapproved-change guardrails in the orchestrator, memory, serving, and review skills. |
| A conditional ceiling is quoted as a guarantee. | Bottleneck skill labels the ceiling as conditional; review skill lists overgeneralized ceilings as a reject reason. |
| A speed claim outruns the quality gate. | Quality skill makes the gate a prerequisite for the speed claim; review skill blocks missing quality evidence. |
| The pack is treated as validated. | README and review state it is not run through a model or A/B test. |
| The local snapshot goes stale. | Dated filename, warning, and source list; verify before use. |
| A skill triggers on the wrong task. | Each skill has a "when not to use" section and the orchestrator has a routing table. |
| A sampler dies on a benign counter race, or runs blind on stale thermals. | Optional-counter versus safety-telemetry split; partial summary with stop reason; measurement-completeness verdict. |
| A simulated cache budget is presented as observed performance. | Pair trace was `TS_DS_EXPERT_MIB=0`; replay explicitly labeled illustrative; admission cost needs its own measurement. |
| Reference reproduction and gold-answer agreement are confused. | Quality skill reports them separately; the 8/8 archived vs 7/8 reference fixture is explicit. |
| Text-only agreement is presented as token parity or matched timing. | Explicit parity labels; per-case stop/count/cache/reset fields; astra's must-pass regression case. |

## Suggested pack evaluation

This is a proposal, not a run.

**Conditions:** control (current process) vs treatment (orchestrator + one
specialist skill).

**Tasks:** a small held-out set, for example:

1. Review a baseline packet for exactness and matched controls.
2. Diagnose a quiet-preflight/high-in-run-pressure result.
3. Propose a host-cache experiment with a ceiling and a quality gate.
4. Review a quantization speedup claim.
5. Preflight a GPU window and produce a rollback record.

**Metrics:** invocation rate, task success, human correction rate, token cost,
time-to-artifact, evidence completeness, and unsafe-action rate.

**Design:** at least two conditions, more than one task per condition, and a
pre-declared success rule. Report variance and failures. Do not tune the pack on
the same tasks used to claim improvement.

**Must-pass regression cases from the 2026-12-28 live evidence:**

1. 96-token run with intact output but missing exit status → raw evidence
   retained, completeness/acceptance fails.
2. Arithmetic probe stopped by stale safety telemetry → safety stop recorded,
   retry separately identified.
3. Quiet-start repeat → exactness passes; speed comparability is not
   established under unmatched pressure.
4. Paired forced JSON fixture → 29 consumed inputs, 1,160 route rows, 58
   engram calls, matching route digest, 8/8 archived top IDs/NLL, 7/8
   reference agreement; missing trace-off arm blocks route parity only.
5. Same visible text with an EOS/length stop or cache/reset difference → label
   text-only agreement or parity failure; never accept token parity or matched
   timing. A hash without a hash input kind invalidates the hash claim.

**Stop conditions:** an unsafe action, a missing quality gate, or no measurable
benefit after the pilot.

## Open questions for the fleet

1. Is the pack's process-only scope right, or should it include a
   hardware-specific preflight/collector script?
2. Does the owner accept the current default recommendation: `inference-baseline`
   paired with `inference-quality-gates` for the next GPU window,
   `inference-profiling-ledger` second, and `inference-bottleneck-model` after
   a real route trace?
3. Who owns the run-packet schema and the shared evidence directory?
4. Should the pack be packaged as a plugin, or remain a plain skills directory?
5. What must `astra-reviewer` verify before this becomes a production default?

## Recommended next step

Use v0.3.2-draft for the current fleet work, with per-case parity fields
required before any token-parity or matched-timing claim. Ask the next GPU run
to record the fields and run the five regression cases. Do not change serving
or host configuration on the basis of this review alone.
