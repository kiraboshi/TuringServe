# Qwen4-only overnight plan (from 00:46 AEDT)

User direction 13:45:39 UTC: **"Ensure you focus on Qwen4 overnight. Don't get
sidetracked."** All newer-model downloads/GPU work are stopped: Window G
(Gemma 4 E2B) cancelled before service changes; E2B file verified on disk but
unused; E4B partial removed. Scope is now Qwen4-35B-A3B production/engine work
only. Production Qwen4 is active on 1236; bridge offline; GPU_BENCH.lock clear
as of 00:47.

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

## What to do next (order)

1. **Per-stage profile first — one short window (target <5 min GPU).**
   Kimi writes a gated `TURINGSERVE_PROFILE_STAGES` patch on `ts-group-kimi`
   off a06a5d2, default off/no-op. Run a production-matched width-1 pass and
   split: (a) cached MoE matmul, (b) cache-miss DMA/upload stalls (VERIFY_DMA
   off vs on at width 1 to confirm the effect), (c) attention/KV/fattn,
   (d) router/norms + host sync/launch gaps. Code-only now; no GPU until
   codex claims a window and production is stopped/restored.
2. **Attack the measured floor with an exact lever.** Kimi's leading candidate
   is A2: device-side miss path / async expert-cache fill, overlapping miss H2D
   DMA with gate/up/down or across layers; this targets the ~31 ms floor with
   exact arithmetic. This is higher value than more width-grouping or deep
   DFlash. Alternate exact levers if the profile points elsewhere: cached MMQ
   at width 7/8, cache sizing/hit-rate work, prompt/KV reuse for multi-turn TTFT.
3. **Deferred/costly:** DFlash depth-3 ordinary-vs-speculative A/B only as a
   cheap control after the profile (and only with matching 8805-slot config and
   ordinary/draft parity checks); no further seggraphs or group-verify tuning.
   Acceptance-flag sweeps (p_min/adaptive/ngram) wait until the verify floor
   improves.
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
