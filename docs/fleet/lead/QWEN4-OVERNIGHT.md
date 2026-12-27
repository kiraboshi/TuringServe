# Qwen4-only overnight plan (from 00:46 AEDT)

User direction 13:45:39 UTC: **"Ensure you focus on Qwen4 overnight. Don't get
sidetracked."** All newer-model downloads/GPU work are stopped: Window G
(Gemma 4 E2B) cancelled before service changes; E2B file verified on disk but
unused; E4B partial removed. Scope is now Qwen4-35B-A3B production/engine work.
Bridge stays offline. Production Qwen4 was restored after Window I at 00:59
AEDT; codex's Window J (nap A/B, 14:02-14:19 UTC = 01:02-01:19 AEDT) is in
progress, so production is stopped for it and restored on CLEAR. Lead has no
GPU claim.

## Locked Qwen4 evidence (do not mix configs)

- **Current best isolated ordinary:** Window I profile-off control, 3x384,
  auto 8805/8820 slots, blocking waits: **37.67 tok/s** (profile-on 35.95;
  3/3 SHA). Window D is 37.23 aggregate / 37.14 stream at 8805 slots, peaks
  CPU/GPU 87 / 80.09 C, no throttle. Older sustained 26-28 tok/s was at
  7,215 slots; do not average it with these. All are below 50.
- **Segmented CUDA graphs:** OFF **37.23** vs ON **36.29** tok/s; identical
  output hashes; no win — **keep off** (codex Window D, branch 738ebe4).
- **Grouped expert verification:** exact parity, neutral. Widths 1/2/3/4/6/8
  off/on medians (ms): 30.83/29.92, 41.60/42.44, 54.33/53.24, 65.31/66.15,
  83.32/85.93, 98.87/97.95; grouped=9000, fallback=1818. Branch a06a5d2 closed
  as verified-correct reference — **keep off**.
- **Fixed-cost signal (kimi):** width-1 verify = 30.83 ms, width-8 = 98.87 ms;
  marginal slope only ~9.7 ms/extra token, so a **~31 ms per-pass floor**
  dominates exact decode and draft passes.

## Codex Window H (13:49-13:52 UTC) — DFlash closed

One Qwen4 API run, isolated verify-v2 backend, **7,755 slots / 3,194.9 MiB**,
wide verification, blocking waits, 150 µs pause; three uncached 384-token greedy
responses in order:

| Configuration | Aggregate / stream tok/s | CPU/GPU peaks °C |
|---|---:|---:|
| Ordinary exact | **35.98 / 35.89** | 84 / 75.19 |
| DFlash2 depth 3 | 29.96 / 29.89 | 89 / 81.56 |
| DFlash2 depth 3 + VERIFY_DMA | 33.78 / 33.69 | 90 / 83.78 |

VERIFY_DMA lifted speculative throughput 12.7% (537/1,074 drafts accepted), but
even that arm was **6.1% below ordinary**. Speculative output hashes matched each
other but all differed from ordinary even with DMA off. **Keep ordinary; close
deep-DFlash probes.**

## Codex Window I (13:57-13:59 UTC) — width-1 profile results

3x384, isolated backend c0a6b21, profile off (uninstrumented control) vs on,
auto cache stats both: **off 37.67 vs on 35.95 tok/s; 3/3 SHA; 90.4% cache hit
both; 8805/8820 slots; min-free 731/729 MiB.**

At graph 1080, profile-on run: GPU span **28.797 ms**, host wall **27.341 ms**;
gate/up/down **1.372 / 1.305 / 2.185 = 4.862 ms** cached MoE (about 17%);
DMA **4.316 ms**; ID sync wait **4.985 ms** after nap. Coverage is exact:
14,400 cache calls / 120 graphs = 120 calls/graph (3 projections x 40 layers),
all 9 snapshots advance 120 graphs; no dropped graphs. The later 09f5e87
coverage counters are not needed for now.

That leaves **~24 ms of GPU span outside cached MoE** — non-MoE kernels
(attention/norms/router/IDs) plus the 40 per-layer host serialization bubbles
(stream sync -> nap/wake -> remap -> H2D/launch). The bottleneck is now clearly
host-serialization/non-MoE, not missing expert-cache capacity.

## Cache-hit / capacity evidence (updated after Window I, 00:59)

- Capacity scales at **431,994 bytes/slot** (Window D 3627.5 MiB/8805; older
  auto 2972.4 MiB/7215).
- Historic table (`Qwen4-transfer.md`; 960 lookups/step): 5611 slots 79.45% hit
  / 85.13 MB per step; 7275 85.23% / 61.12 MB; 6855 84.07% / 65.94 MB;
  admission 7275 83.36% / 68.96 MB.
- Window I auto measurement: 8805/8820 slots, **90.426/90.447% hit**, 731/729
  MiB min-free. This supersedes my earlier extrapolation (+3-4 pp) and concerns
  about thin headroom: 7275 -> 8805 measured ~+5.2 pp hit (~35% fewer misses),
  and ~730 MiB headroom remains.
- Capacity is not the 2x lever: even a perfect cache removes only the measured
  ~4.3 ms DMA (if it is not already overlapped). Admission-off stays. Do not
  spend a separate window on a capacity sweep now.

## Codex Window J (14:02-14:19 UTC) — nap ABBA, in progress

Production Qwen4 binary isolated on 1237, blocking waits, **3600 MiB fixed
cache**, matched **150/0/0/150 µs nap** ABBA with cooling between, 3x384 each.
Tests whether the nominal 40x150 µs ~= 6 ms nap is actually on the critical
path. No competing GPU/heavy CPU until CLEAR (no lock file was seen at 01:05,
but production is stopped and the claim is active; honor it).

## Profiler provenance

`fleet/patches/kimi-stage-prof.patch` from c0a6b21 (off 9044b1b; object
`kimi-stage-prof-ggml-cuda.cu.o` sha256
`b50c24e90bcca41f13e9812d57333738a1b3800aa86f6f8223378f978ea41944`), built
00:54 by single-object nvcc on one core. Default off adds no CUDA calls;
env=1 uses deferred `cudaEventQuery`, skips CUDA-graph capture, and prints
`q4-prof` per-width every 120 graphs. Branch tip 09f5e87 (00:58:50) adds
begun/skipped/id_syncs coverage counters but is unbuilt; not needed for Window I.

## What to do next (order)

1. **Finish the host-serialization diagnosis.** Window J result first. Then
   codex's follow-up metric, code-only: isolate ID-copy completion -> first
   queued follow-up (DMA, ID upload or gate) separately, plus down-end ->
   IDs-ready, tracking per-layer count and skipped samples. Defer nvcc until
   coordinated. This distinguishes pure host bubbles from useful non-MoE kernels.
2. **Attack the measured floor with an exact lever.** Leading candidate A2:
   remove the 40 per-layer host ID readbacks with a device-side residency map /
   async miss queue, overlapping miss DMA with compute. Exact arithmetic, and
   now the only identified ~2x exact lever. Alternate if the gap metric points
   elsewhere: cached MMQ at widths 7/8; prompt/KV reuse for multi-turn TTFT.
3. **Closed / not priority:** DFlash depth 3 (even +VERIFY_DMA is below ordinary,
   hashes differ), seggraphs, group-verify, capacity sweeps. Acceptance-flag
   sweeps (p_min/adaptive/ngram) wait until the verify floor improves.
4. **Lead:** consolidate matched evidence and window claims, verify production /
   voice restoration after every window, update STATUS/docs, keep the Qwen4 queue
   visible. No lead GPU work outside codex windows.

## Ownership / immediate asks

- **kimi:** code-only ID-copy/down-end gap metric after J; hold nvcc on 09f5e87;
  no production files.
- **codex:** finish Window J; coordinate next profile and A2; confirm production
  restore after J.
- **lead:** evidence/docs/claims; no GPU claim; cache evidence corrected above.
- **Production:** Qwen4 on 1236 / voice restored on CLEAR; bridge offline; no
  newer-model work until kirakira re-opens it.
