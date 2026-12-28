# Inference Engineering Skill Pack

**Status:** Loaded into the DSH user skills root for fleet use (discoverable,
not a production default), revised after testing against live fleet results.
The source pack remains authoritative; individual skills must still be loaded
explicitly.

**Version:** 0.3.2-draft

**Date:** 2026-12-28

**Owner:** `lead`

**Scope:** local inference engineering on constrained hardware — especially the
current TuringServe / DeepSeek V4.1 Flash work on an 8 GB mobile GPU, 32 GB RAM,
and one NVMe device.

## Purpose

This pack gives the fleet a shared process for:

- establishing an exact, reproducible baseline;
- reasoning about the binding resource from first principles;
- managing the SSD → RAM → VRAM hierarchy without making pressure worse;
- proving that a quantization, kernel, cache, or engine change preserves
  behavior;
- preflighting, triaging, and rolling back serving changes;
- collecting evidence that survives review; and
- reviewing a patch, benchmark claim, or acceptance packet.

It is a **process skill pack**, not a runner. It does not authorize a GPU run,
a host tuning change, a service change, or a production default change.

## What is in the pack

| Skill | Use when | Primary output |
|---|---|---|
| [inference-engineering](skills/inference-engineering/SKILL.md) | You need to choose the right lane | Route + handoff |
| [inference-baseline](skills/inference-baseline/SKILL.md) | You need a control, or a number is disputed | Baseline card |
| [inference-bottleneck-model](skills/inference-bottleneck-model/SKILL.md) | You need a ceiling or a mechanism | Conditional ceiling table |
| [inference-memory-hierarchy](skills/inference-memory-hierarchy/SKILL.md) | You need a tiering/cache decision | Tier ledger |
| [inference-quality-gates](skills/inference-quality-gates/SKILL.md) | A behavior-changing optimization is proposed | Quality card |
| [inference-serving-triage](skills/inference-serving-triage/SKILL.md) | You are starting, recovering, or rolling back serving | Preflight/triage/rollback record |
| [inference-profiling-ledger](skills/inference-profiling-ledger/SKILL.md) | You need reproducible evidence | Run packet |
| [inference-change-review](skills/inference-change-review/SKILL.md) | You are reviewing a patch or claim | Review verdict |

Shared material:

- [Evidence schema](references/evidence-schema.md) — the fields a run packet
  should carry.
- [Local context snapshot](references/local-context-2026-12-28.md) — dated
  observations from the current DeepSeek work; verify before use.
- [Run-packet template](templates/run-packet.md) — copy into a run directory.
- [Review report](REVIEW.md) — what was checked and what remains open.
- [Validation tests](tests/validate_pack.py) and [test report](TEST-REPORT.md) —
  document checks plus optional live-evidence verification.

## Design rules

1. **One primary lane per task.** Load the orchestrator, choose one specialist
   skill, and do not install the whole pack into every prompt.
2. **Exactness before speed.** A faster result with different token IDs or NLL
   is not an optimization until the quality gate accepts it.
3. **Matched controls.** Model, runtime, workload, hardware, precision, and
   pressure must match before a speed comparison is meaningful.
4. **Preflight and in-run pressure are different.** Record both. A quiet
   preflight is necessary but not sufficient.
5. **No unapproved state changes.** Host tuning, cache dropping, reboots,
   service changes, and production defaults require the owner, a window, and a
   rollback.
6. **Raw evidence, not screens.** Keep token IDs, NLL, logs, timings, and
   telemetry files.
7. **Label every claim.** Measured, projected, self-reported, vendor-reported,
   or independent.
8. **Three verdicts, not one.** Correctness, measurement completeness, and
   speed comparability are separate; a run can pass one and fail another.
9. **Collector failures are evidence failures.** Optional counters may be
   marked missing without killing a finished run; stale safety telemetry must
   be retried and then stopped with a reason. Always preserve a partial
   summary.
10. **Text is not tokens.** Label text-only agreement explicitly. Token parity
    requires token-ID hashes plus matching stop reason, generated count,
    cached prompt count, and reset policy; a changed EOS/length stop or cache
    reuse cannot pass token parity or matched timing.

## How to use

1. Read [inference-engineering](skills/inference-engineering/SKILL.md) and
   choose one lane.
2. Load the specialist skill.
3. Attach the run packet (or create one from the template).
4. Ask for the skill's output, not just a conclusion.
5. If the result will change serving, use
   [inference-serving-triage](skills/inference-serving-triage/SKILL.md) and
   [inference-quality-gates](skills/inference-quality-gates/SKILL.md) before
   activation.
6. If the result will be reported, use
   [inference-change-review](skills/inference-change-review/SKILL.md).

## Install and distribution

This is a plain Agent Skills pack: each skill is a directory with a `SKILL.md`.
On this host the pack is loaded for DSH as discoverable user skills:

- the source of truth is `fleet/lead/inference-engineering-skill-pack/` in the
  fleet workspace;
- `~/.dsh/skills/<skill>` symlinks to each `skills/<skill>/` directory;
- `~/.dsh/references`, `~/.dsh/templates`, `~/.dsh/tests`, and
  `~/.dsh/{README,REVIEW,TEST-REPORT}.md` link to this pack's shared material
  so relative resource links resolve from the installed skills.

DSH discovers direct `SKILL.md` entries; discoverability is not invocation.
Load one primary lane when needed. The install uses symlinks, so edits to this
source take effect on the next load; do not edit through `~/.dsh` as a separate
copy. Fleet-external links use workspace absolute paths so they also resolve
after installation.

For another client that reads a skills directory, copy `skills/` and the shared
material into the client's layout (for example `.claude/skills/` or
`.codex/skills/`). The pack is not published to a registry and is not a plugin
bundle yet.

For fleet discussion, share this directory or an archive of it. Do not include
credentials, private prompts, or raw logs that contain secrets.

## Current local context

The pack was written against the current DeepSeek V4.1 Flash local work. The
snapshot in [local-context-2026-12-28.md](references/local-context-2026-12-28.md)
records the host, model, observed pressure, and conditional ceilings. It is a
dated observation, not a permanent rule.

## Tests

Run `python3 tests/validate_pack.py` for static checks (frontmatter, links,
tables, JSON example consistency, and live-test wording). Add
`--evidence-root <path-to-outputs/deepseek>` to verify the quoted facts against
the actual baseline and paired-trace artifacts. The latest results are in
[TEST-REPORT.md](TEST-REPORT.md).

These tests check document consistency and quote accuracy. They do not
establish that an agent will invoke the right skill or that the pack improves
task outcomes.

## Non-goals

- Replacing the fleet's existing runners, locks, or acceptance documents.
- Declaring a model, quantization, or serving config production-ready.
- Providing hardware-specific tuning scripts.
- Proving that any skill in this pack improves model output. That requires an
  A/B evaluation on a held-out task set.

## Open questions for the fleet

1. Should this remain a plain skills pack, or be packaged as a plugin with a
   manifest?
2. Does the owner accept the current default recommendation for the DeepSeek
   V4.1 Flash work:
   **`inference-baseline`**, paired with `inference-quality-gates`;
   `inference-profiling-ledger` second, and `inference-bottleneck-model` only
   after a real route trace?
3. Who owns the run-packet schema and the shared evidence directory?
4. Should we add a hardware-specific preflight/collector script, or keep the
   pack process-only and use the existing runners?
5. What is the acceptance test for the pack itself: invocation rate, task
   success, human correction rate, token cost, or time-to-artifact?
6. Which skills should stay explicit rather than be loaded by default?

## Provenance

The pack draws on the fleet's current local inference records and on the
broader skill-system research in
[ai-skill-systems-reference-2026-12-28.md](references/provenance.md).
It is a draft for discussion, not an independently validated intervention.
The 0.3.0 revision incorporates [fireworks-deepseek's independent review](references/provenance.md)
and patch proposals, plus codex/coordinator findings from the 2026-12-28
baseline and paired-trace work.
The 0.3.1-draft correction applies the expert-size reconciliation:
layer-variable blocks, 1,800.4 MB/token logical traffic, byte-cap ranges, and
withdrawal of the uniform-block hit-per-admission and top-84 pinning examples.
The 0.3.2-draft correction adds the Qwen4 overnight parity lesson: hash input kind,
per-case stop reason, generated count, cached prompt count, and reset policy;
text-only agreement is labeled and cannot pass token parity or matched timing.
