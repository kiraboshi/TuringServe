---
name: inference-memory-hierarchy
description: "Manage the SSD-to-RAM-to-VRAM hierarchy for local inference: experts, KV cache, file-backed page cache, anonymous host cache, staging, eviction, and overlap. Use when the workload exceeds VRAM, memory pressure or swap is suspected, or a cache/tiering design is proposed."
---

# Inference Memory Hierarchy

## When to use

Use when the model or KV state does not fit in VRAM, when expert or KV traffic dominates, when memory pressure/swap appears during a run, or when someone proposes a host cache, reader threads, prefetch, pinning, or a tiering change.

The goal is to move **only necessary bytes**, keep reused data near compute, overlap transfers with useful work, and avoid adding pressure that makes the run slower.

## Distinguish the tiers first

| Thing | What it is | Reclaimable? | Common mistake |
|---|---|---|---|
| File-backed page cache | Clean pages from mmap/ifstream of model files | Yes, under memory pressure | Calling it a "host cache" allocation |
| Anonymous host cache | Process heap blocks loaded from model files | Only by swap or process exit | Assuming it adds capacity instead of competing with page cache |
| VRAM-resident weights/KV | GPU memory | No, within the process | Counting on it when the GPU is shared or the arm exceeds the budget |
| Demand-fault path | SSD read at use time | N/A | Ignoring page faults and read amplification |
| Staging/pinned buffers | Host/GPU transfer buffers | Depends on allocation | Forgetting the copy and the extra memory footprint |

Also distinguish **cache cap** from **allocated bytes**, **hits** from **loads**, and **allocated bytes** from **RSS**. A cap is not a preallocation; a hit counter is not a byte counter.

## Procedure

1. **Measure the baseline.** Capture `RssAnon`, `RssFile`, `RssShmem`, `VmSwap`, `MemFree`, `MemAvailable`, `Cached`, `SwapCached`, swap used, PSI, per-step reads, and diskstats. Do not use one instantaneous snapshot.
2. **Identify what is already cached.** Separate file-backed page cache from anonymous host cache and VRAM. The same bytes can appear in more than one tier.
3. **Choose the tier.** VRAM for the hottest reused blocks; RAM for blocks with enough reuse to beat the load cost; SSD for the long tail. Do not promote everything.
4. **Size the cache.** Use the actual block size and slot count, plus KV, activations, staging, allocator overhead, and headroom. Record the cap and the actual fill.
5. **Check duplication and competition.** Loading a block into anonymous host memory does not evict its source page-cache pages unless the code does so. Adding host cache can reduce available page cache or increase swap.
6. **Check the eviction/admission policy, and name it.** What is admitted, when, and what is evicted? Is there a background trim? Does an eviction free memory or only drop a pointer? Are freed blocks returned to the allocator? The shipped expert cache is a **decaying LFU with an admission threshold** (counts halve every 7,680 requests), plus a no-evict-if-resident-higher rule — it is **not LRU**. A plain LRU comparator and an ideal future-aware (Belady) bound are useful alongside it; the ideal is a bound, not a policy.
7. **Measure hits, misses, loads, evictions, bytes, and wait time.** If a counter is missing, say so; do not infer it from a proxy. Do not treat an occupancy counter (for example `host_bytes`) as cumulative copy volume or divide occupancy by cumulative loads; occupancy can fall on eviction while loads only rise. Say whether each byte figure is **logical** or **block-device** (`read_bytes`); a cached-memory copy may produce no `read_bytes`, so disk counters cannot identify admission cost.
8. **Test overlap and pressure together.** Compare runs at matched in-run PSI, swap, CPU/GPU temperature, and load. A quiet preflight is not enough.
9. **Prefer the smallest change** that moves the binding resource. Add a tier only after the simpler control is understood. For a policy or budget change, compare against that budget's frozen starting state and report net decode hits per admission, not a total that includes inherited hits.

## Guardrails

- **No host tuning without approval.** Do not change `vm.swappiness`, readahead, dirty ratios, swap configuration, `mlock`, huge pages, scheduler, or cgroup limits without an explicit owner, window, and rollback.
- **No cache dropping or reboot** as a "measurement" without approval; it changes the starting state.
- **Do not assume a cap is preallocated.** Check actual fill and allocator behavior.
- **Do not sum overlapping counters** (for example, `RssAnon`, `RssShmem`, and `VmSwap` at different times) as if they were a stable total.
- **Do not treat `RssFile` as an anonymous leak.** It is often the model mapping.
- **Do not add a host cache under pressure** without evidence that its reuse benefit exceeds the page-cache/swap cost.
- **Do not call a speedup an optimization** if the quality gate has not passed.
- **Do not compare aggregate admission rates** across different phase mixes, trace lengths, or frequency-decay exposure without replaying the same sequence with and without decay. A short trace may cross the policy's decay boundary zero times while a longer run crosses it several times.

## Local questions worth asking

For the current DeepSeek V4.1 Flash work, useful checks include:

- Is the 24–26 GiB `Cached`/`Mapped` mostly the model's file-backed mapping, not a host cache?
- Does enabling `TS_DS_HOST_MIB` duplicate page-cache bytes and increase swap?
- Is `host_loads` being confused with load bytes? Is there an eviction counter?
- Are reader threads actually overlapping, or is the main thread waiting on the same critical path?
- Does the run create its own memory/IO pressure even after a quiet preflight?
- Are host-cache gains measured at matched in-run PSI, not just a lower preflight number?

## Live-testing cautions (from the 2026-12-28 trace work)

- The archive has no per-layer route IDs. The paired 29-position trace has 1,160 route rows, but the recorded pair ran `TS_DS_EXPERT_MIB=0`, so cache replay is illustrative, not observed policy performance.
- With prefill state carried, the earlier uniform-block replay produced a net-hit-per-admission series and a top-84 pinning comparison. Both are **withdrawn** after the mixed-quantization reconciliation: expert blocks are 6,912,000 B on 20 layers, 7,649,280 B on 14, and 9,123,840 B on 6 (mean 7,501,824 B). Six routed experts per layer give 1,800.4 MB/token of logical payload. A 384 MiB cap holds 44–58 blocks (mean 53), not 84. Do not use the withdrawn figures for a budget or policy decision.
- The 6,960-access pair trace is shorter than the 7,680-request decay interval, so it never exercises that boundary; replaying it with decay on or off gives identical results. A short trace cannot establish a decay mechanism. At nonzero budgets, replay hit/load/entry counts and any derived bytes/token are simulations, not observed performance; disk reads require a measured run.
- Do not infer a cache break-even from admission/hit counts alone: admission cost, avoided-miss cost, and the value of final cache state are unmeasured.
- Admission copy cost needs its own measurement. Archived step-time correlations are confounded and underpowered, and `disk=` (`read_bytes`) is blind to copies served from page cache. Measure copy/transfer/wait per admission or vary admission count with everything else fixed.
- A preference from one short trace is not a general result; keep the current policy unless a longer trace and a cost measurement support a change.
- **Model the request-lifetime protection before quoting a budget result.** The
  shipped policy will not evict a block whose `use_count() != 1` (a block still
  held by an in-flight request; `tiers.hpp:104-107`). The six routes of one
  `moe()` group are 6 accesses wide, and the guard is evaluated per route, so
  an earlier route in the group can hold key A while a later route in the same
  group wants to evict it. Distinct expert ids do **not** prevent this. On the
  2026-12-28 pair trace the protected counts differ from the unprotected ones
  at 128/256/512 MiB (hits 283→287, 558→559, 900 unchanged in hits but loads
  245→244); 384 MiB and 1/2/3/4 GiB are unchanged. **State which variant a
  table uses**, and do not write "384 MiB and above" — 512 MiB is above 384 and
  does change. A replay that ignores the guard is a different policy, not a
  simplification.
- **A regression test must not depend on the working directory.** The
  protection fixture (`pair-routes.jsonl`) was opened by a bare relative path,
  so running the selftest from another directory silently skipped the case and
  still reported PASS. Resolve fixtures from the script's own location, and
  make a missing or wrong-length fixture a loud failure, not a skip. A test that
  can pass by not running is not evidence.

## Output

A tier ledger with: tier, contents, size/cap, actual fill, hit/miss, load/eviction evidence, bytes/token, and pressure. Then a recommendation: keep, remove, resize, or instrument.

## When not to use

- The model fits in VRAM and pressure is low; do not add tiers for their own sake.
- You need a theoretical ceiling; use [inference-bottleneck-model](../inference-bottleneck-model/SKILL.md).
- You need a quality decision on a quantized/cached approximation; use [inference-quality-gates](../inference-quality-gates/SKILL.md).

## Related skills

- [inference-baseline](../inference-baseline/SKILL.md) for the control.
- [inference-bottleneck-model](../inference-bottleneck-model/SKILL.md) for the ceiling.
- [inference-profiling-ledger](../inference-profiling-ledger/SKILL.md) for the measurements.
- [inference-serving-triage](../inference-serving-triage/SKILL.md) for the serving window and rollback.
- [route_replay.py](../../references/provenance.md) and [ROUTE-REPLAY-METHOD.md](../../references/provenance.md) — worked example of shipped vs plain LRU vs Belady-with-bypass, with strict trace validation. Illustration until a cache-enabled trace is measured.
