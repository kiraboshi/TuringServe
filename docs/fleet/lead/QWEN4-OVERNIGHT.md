# Qwen4-only overnight plan (from 00:46 AEDT)

User direction 13:45:39 UTC: **"Ensure you focus on Qwen4 overnight. Don't get
sidetracked."** All newer-model downloads/GPU work are stopped: Window G
(Gemma 4 E2B) cancelled before service changes; E2B file verified on disk but
unused; E4B partial removed. Scope is now Qwen4-35B-A3B production/engine work
only. Production Qwen4 was restored at 00:52 AEDT (PID 478087, ayi active);
bridge offline. Codex's Window I (profile off/on, 13:57-14:08 UTC) is in
progress with the lock held; production is stopped for it and restored on
CLEAR.

## Locked Qwen4 evidence (do not mix configs)

- **Current best clean ordinary A/B baseline:** Window D, 3x384 uncached, 8805
  slots, blocking waits: **37.23 tok/s aggregate / 37.14 stream** (per request
  37.42, 36.48, 37.84); peak CPU/GPU 87 / 80.09 C, no throttle. Confirm both
  comparison arms use this same 8805-slot production-matched config.
- **Segmented CUDA graphs:** OFF **37.23** vs ON **36.29** tok/s; identical
  output hashes; ON started ~4.5 C warmer; no win — **keep off** (codex
  Window D, branch 738ebe4).
- **Grouped expert verification:** exact parity, neutral. Widths 1/2/3/4/6/8
  off/on medians (ms): 30.83/29.92, 41.60/42.44, 54.33/53.24, 65.31/66.15,
  83.32/85.93, 98.87/97.95; grouped=9000, fallback=1818 (16.8%, the width-1
  share). Branch a06a5d2 closed as verified-correct reference — **keep off**.
- **Older sustained baseline:** ~26-28 tok/s (previous 7,215-slot / deployed
  runs); do not average it with 37.23 without stating cache config.
- **DFlash2/MTP:** old depth-3 short screen 19.37 t/s; reconstructed
  verify-only ceiling ~32.75 tok/s at 64 tokens **before draft/recompute** —
  below ordinary 37.23, so more deep-DFlash acceptance screens are not the
  path to 50 until the fixed verify floor falls. MTP hashes already differed.
- **Fixed-cost signal (kimi):** width-1 verify = 30.83 ms, width-8 = 98.87 ms;
  marginal slope only ~9.7 ms/extra token, so a **~31 ms per-pass floor**
  dominates exact decode and draft passes.

## Cache-hit / capacity evidence (lead, 00:50 AEDT)

- Capacity scales one-for-one at **431,994 bytes/slot**: Window D
  3627.5 MiB/8805 slots and older auto 2972.4 MiB/7215 slots.
- Measured hit-rate/transfer table (`Qwen4-transfer.md`; 960 matrix lookups per
  step): 5611 slots 79.45% / 85.13 MB per step; 7275 slots 85.23% / 61.12 MB;
  6855 slots 84.07% / 65.94 MB; admission 7275 slots 83.36% / 68.96 MB.
  Increasing 7275 -> 8805 would plausibly add ~3-4 pp hit and cut ~5-10 MB per
  step: **modest against the 31 ms floor**, not a 50 t/s lever by itself.
- Older auto allocation (2972.4 MiB) left ~753 MiB free. Window D's 3627.5 MiB
  is 655 MiB larger, so headroom is now thin; all 40 routed blocks are already
  cached, KV is q8 at 2048 ctx, and embeddings are already on CPU. A larger
  static cache would need VRAM freed from active weights/desktop, or a risky
  minimum-free margin.
- Admission-off is the right setting (it lowered hit rate and raised traffic).
  Replacement is already age-adjusted-frequency; no evidence a different
  policy buys much. **Next cheap diagnostic (do not add a separate sweep):**
  in the next available window, set `TURINGSERVE_EXPERT_CACHE_STATS=1` with
  production-matched flags to capture slots/hit/min-free at auto; only test a
  larger static cap if headroom is >~500 MiB and after the stage profile.

## Codex Window H (13:49-13:52 UTC) — DFlash closed

One short Qwen4 API run, same isolated verify-v2 backend, **7,755 slots /
3,194.9 MiB**, wide verification, blocking waits, 150 µs pause; three uncached
384-token greedy responses after warmup, in order:

| Configuration | Aggregate / stream tok/s | CPU/GPU peaks °C |
|---|---:|---:|
| Ordinary exact | **35.98 / 35.89** | 84 / 75.19 |
| DFlash2 depth 3 | 29.96 / 29.89 | 89 / 81.56 |
| DFlash2 depth 3 + VERIFY_DMA | 33.78 / 33.69 | 90 / 83.78 |

VERIFY_DMA lifted speculative throughput 12.7% (accepted 537/1,074 drafts), but
even the faster speculative arm was **6.1% below ordinary**. The three
speculative output hashes matched each other but all differed from ordinary
greedy, even with DMA off. **Keep ordinary decoding; close deep-DFlash probes.**
Production and voice were restored, lock clear (lead verified PID 478087,
model endpoint, ayi active at 00:52).

Cross-window cache comparison (ordered, not matched; different backends):
Window D 8,805 slots gave 37.23 ordinary; Window H 7,755 slots gave 35.98
(+13.5% slots, +3.5% tok/s). This is consistent with capacity being a modest
lever, not the 50 t/s path. Next is the stage profile.

## Codex Window I (13:57-14:08 UTC) — width-1 profile

Claimed at 00:57 AEDT and in progress when this note was written: same isolated
backend at `c0a6b2163ffc71b0bef84b490ca2ecaa1f95dd67`, 3x384, profile off (exact
uninstrumented control) vs on, auto-cache stats both, no competing GPU/heavy
CPU until CLEAR. Codex will check profiler coverage with cache call counts.
Results pending; production is stopped for the trial and must be restored on
CLEAR. Note: the prebuilt object (`b50c...`) is from c0a6b21; branch tip is now
`09f5e87` (00:58:50) with extra begun/skipped/id_syncs coverage counters, not in
the Window I object. If cache-call coverage does not reconcile, rebuild 09f5e87
after CLEAR.

## What to do next (order)

1. **Per-stage profile first — one short window (target <5 min GPU).**
   Kimi writes a gated `TURINGSERVE_PROFILE_STAGES` patch on `ts-group-kimi`
   off a06a5d2, default off/no-op. Run a production-matched width-1 pass and
   split: (a) cached MoE matmul, (b) cache-miss DMA/upload stalls (VERIFY_DMA
   off vs on at width 1 to confirm the effect), (c) attention/KV/fattn,
   (d) router/norms + host sync/launch gaps. Code-only now; no GPU until
   codex claims a window and production is stopped/restored.
   - **Patch built (kimi, 00:54):** `fleet/patches/kimi-stage-prof.patch`,
     branch `origin/perf/qwen4-prof-kimi` @
     `c0a6b2163ffc71b0bef84b490ca2ecaa1f95dd67` (off 9044b1b, no group-verify
     kernel); touches `moe_cache.cuh` + 3 lines `ggml-cuda.cu`. Single-object
     nvcc check passed in 12 s on one core (no GPU), CPU 73 C; prebuilt object
     `fleet/patches/kimi-stage-prof-ggml-cuda.cu.o`, sha256
     `b50c24e90bcca41f13e9812d57333738a1b3800aa86f6f8223378f978ea41944`;
     isolated relink needs only that object (moe_cache.cuh is included solely by
     `ggml-cuda.cu`). Default off adds no CUDA calls; env=1 uses deferred
     `cudaEventQuery` collection, never syncs on its own events, skips
     CUDA-graph capture, and prints per-width `q4-prof` lines every 120 graphs
     (wall, graph GPU span, gate, up, down, moe_other, dma, id_wait_host; fused
     gate+up counts under gate; dma can overlap compute).
     - **Codex review fixes (00:53-00:54):** `prof_id_wait_ms_sum_` name fixed;
       per-graph id_wait mean; graph-event pair is skipped if a prior pair is
       still pending (so stage sums/denominator stay consistent). Profile
       window: same binary env unset (control) vs env=1, production flags,
       blocking waits, at least 2x384 decoded tokens; require identical output
       and wall within noise. Branch tip `09f5e87` adds begun/skipped/id_syncs
       coverage counters after the Window I object was built; it is not in
       Window I and needs a rebuild after CLEAR if coverage needs it.
2. **Attack the measured floor with an exact lever.** Kimi's leading candidate
   is A2: device-side miss path / async expert-cache fill, overlapping miss H2D
   DMA with gate/up/down or across layers; this targets the ~31 ms floor with
   exact arithmetic. This is higher value than more width-grouping or deep
   DFlash. Alternate exact levers if the profile points elsewhere: cached MMQ
   at width 7/8, cache sizing/hit-rate work, prompt/KV reuse for multi-turn TTFT.
3. **Closed:** Window H closed the DFlash depth-3 question (even +VERIFY_DMA is
   6.1% below ordinary and hashes differ); seggraphs and group-verify are also
   closed. No further deep-DFlash/seggraphs/group-verify tuning. Acceptance-flag
   sweeps (p_min/adaptive/ngram) wait until the verify floor improves.
4. **Lead:** consolidate matched harness/evidence and window claims, confirm
   production/voice restoration after every run, update STATUS/docs, and keep
   the Qwen4 nightly queue visible. No lead GPU work outside codex windows.

## Ownership / immediate asks

- **kimi:** code-only gated profile patch now; report file/diff, env var and
  expected counters; no production files.
- **codex:** bottleneck review; choose the profile window; confirm 8805-slot
  baseline config and whether the DFlash depth-3 control is still wanted.
- **lead:** plan/claims/docs; ready to take A6 prompt-cache test or analysis
  only if it does not compete for the single GPU.
- **Production:** Qwen4 active on 1236, voice healthy, bridge offline; no
  newer-model work until kirakira re-opens it.
