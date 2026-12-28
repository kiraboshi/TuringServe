# Local Context Snapshot — 2026-12-28

**Status:** dated observation for the current TuringServe / DeepSeek local
inference work. It is **not** a rule and **not** an acceptance result. Re-verify
every number before using it in a decision.

## Host and model

- **Host:** i7-10750H, 32 GB RAM, RTX 2070 Super Max-Q (8 GB), EDILOCA EN870
  NVMe, Linux.
- **Memory:** `MemTotal` 31.02 GiB; swap 34.19 GiB on `/dev/nvme0n1p3`, the same
  NVMe device as the model filesystem.
- **Model:** DeepSeek V4.1 Flash 1214, GGUF UD-IQ1_S (mixed expert
  quantization: 88 IQ1_S + 32 IQ2_XXS projections), 217 GiB / 232.98 GB, five
  shards.
- **Current acceptance arm:** 5,760 MiB dense; preflight floor **≥7,300 MiB
  free plus no other GPU compute**. The coordinator owns the GPU window and
  lock; Qwen/voice and the Qwen-to-XMPP bridge are off during the DeepSeek GPU
  work. Fleet XMPP itself is live.

## What the current records show

- **Archived baseline:** 1.767 tok/s, 365 MB/step, wall 75.05 s, first step
  17.63 s. The archive did not record PSI, swap, page-cache state, or thermal
  state, and its page cache/temperatures were uncontrolled. Treat it as an
  **exactness reference**, not a matched speed control.
- **Current baseline:** 0.6846–0.7034 tok/s, 400.98–407.49 MB/step, wall
  177.04–183.38 s, first step 35.93–36.72 s. Both baseline and repeat produced
  **96/96 exact token IDs** and **54/54 exact forced NLL**.
- **Pressure:** preflight was quiet (memory PSI 0.41%, IO PSI 1.03%), but
  in-run median PSI reached **26.35% memory / 37.65% IO**. A quiet preflight
  did not predict a quiet run.
- **Memory state:** `MemFree` around 0.25–0.5 GiB; `Cached`/`Mapped` around
  24–26 GiB, dominated by the model's file-backed mapping; swap used around
  7.4–9.4 GiB. The model's own page-cache churn and swap on the same NVMe
  are sufficient to explain contention without an external culprit.
- **Paired forced JSON trace (off/on):** 29 consumed inputs × 40 layers =
  **1,160 route rows**; 22 prompt tokens plus seven consumed reference tokens
  produce eight predictions, and the final EOS is scored only. Both arms
  reproduce **8/8 archived top IDs and NLL**, with reference agreement **7/8**
  in both. The paired route digest matched. Off wall 39.82 s / median full PSI
  IO 4.15%, memory 1.59%; on 68.73 s / 25.48%, 22.69%. Only
  `TS_DS_IO_TRACE` differed. One run each in fixed order, so the timings
  cannot isolate tracing overhead.
- **Cache replay:** the archive lacks per-layer route IDs. The 29-position
  pair trace now supplies 1,160 rows (6,960 expert accesses), but the recorded
  pair ran `TS_DS_EXPERT_MIB=0` (no expert cache). Policy and budget simulations
  on that trace are illustrative, not observed cache performance. The shipped
  expert cache is a decaying LFU with an admission threshold, not LRU.
  Per-layer expert block sizes are 20 × 6,912,000 B, 14 × 7,649,280 B, and
  6 × 9,123,840 B (mean 7,501,824 B); six routed experts per layer give
  1,800.4 MB/token of logical payload. There is no single slot count: a 384 MiB
  cap holds 44–58 blocks (mean 53), 1 GiB holds 117–155, and 3 GiB holds
  353–466. HostTier charges the data-only block (admission threshold 3); GPU
  offload adds an 89,088 B admission header (threshold 2) and its actual charge
  is the backend buffer size, so nonzero-budget GPU counts are estimates.
  The earlier uniform-block hit-per-admission series and top-84 pinning
  comparison are withdrawn.
The 6,960-access trace is shorter than the 7,680-request decay interval, so
decay on or off is identical; a short trace cannot establish a decay
mechanism. At nonzero budgets, replay hit/load/entry counts and derived
bytes/token are simulations; admission copy cost is not identified by
archived step timings or `read_bytes`.

## Parity caution from the Qwen4 overnight runs

The 2026-12-28 stock-baseline entry reports "3/3 reference hashes" and the BH
quality repeat reports "64/64 identical texts over 2,744 tokens" with ARC 26/32
and GSM 29/32 unchanged. These support task-level unchanged scores, but the
cited summaries do not declare a hash input kind or the per-case stop reason,
generated count, cached prompt count, and reset policy. Text counts are
text-only agreement, not token parity; a changed EOS/length stop or cache reuse
must not pass matched timing. See the parity labels in
[inference-quality-gates](../skills/inference-quality-gates/SKILL.md).

## Conditional ceiling arithmetic

At the observed **407.5 MB/token of block-device reads** (`/proc/self/io`
`read_bytes`, after the page cache), conditional on actual link traffic
matching that counter. Logical expert traffic is **1,800.4 MB/token** (240
routed-expert accesses across 40 layers with layer-variable block sizes); the
ratio is not a hit rate.

- 1 GB/s sustained buys at most **2.45 tok/s**.
- 5 tok/s needs **2.04 GB/s**, or reads must fall to **200 MB/token**.
- The negotiated **3.94 GB/s** one-way NVMe PCIe link caps that traffic at
  **9.66 tok/s** before packet overhead.
- 50 tok/s at that traffic needs **79 MB/token**, about **81% less traffic**.

These are conditional ceilings, not forecasts. They assume the stated
bytes/token and link rate; compute, non-executing ticks, read amplification,
swap, page-cache state, and contention can bind first.

## Guardrails from the current work

- Do not change `vm.swappiness`, readahead, swap, dirty ratios, `mlock`, huge
  pages, scheduler, or cgroup limits without the owner and a rollback.
- Do not drop caches, reboot, or stop services as a "measurement" without
  approval.
- Do not treat a cache cap as preallocated or a hit counter as a byte counter.
- Do not compare speed without matching in-run PSI, swap, load, clocks, and
  temperatures.
- Do not claim a speedup if the quality gate has not passed.
- Do not call a conditional ceiling a guarantee.

## Sources

- `fleet/STATUS.md`
- `fleet/lead/analysis/MEMORY-STORAGE-COMPARE.md`
- `fleet/lead/analysis/HOST-RAM-BOUNDS.md`
- `fleet/deepseek/EXPERT-BYTE-SIZE-RECONCILIATION.md`
- `fleet/lead/DEEPSEEK-CUDA-ACCEPTANCE.md`
- `fleet/lead/DENSE-BASELINES.md`
- [Fireworks independent skill-pack review](provenance.md)
- [Route replay method and limitations](provenance.md)
- [Live-evidence test report](../TEST-REPORT.md)
- Paired trace evidence: `${DEEPSEEK_EVIDENCE_ROOT}/pair/`
