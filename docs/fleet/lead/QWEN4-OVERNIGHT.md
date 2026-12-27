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

## What to do next (order)

1. **Per-stage profile first — one short window (target <5 min GPU).**
   Kimi writes a gated `TURINGSERVE_PROFILE_STAGES` patch on `ts-group-kimi`
   off a06a5d2, default off/no-op. Run a production-matched width-1 pass and
   split: (a) cached MoE matmul, (b) cache-miss DMA/upload stalls (VERIFY_DMA
   off vs on at width 1 to confirm the effect), (c) attention/KV/fattn,
   (d) router/norms + host sync/launch gaps. Code-only now; no GPU until
   codex claims a window and production is stopped/restored.
   - **Patch is code-only ready (kimi, 00:49):** `fleet/patches/kimi-stage-prof.patch`,
     branch `origin/perf/qwen4-prof-kimi` @ `88e33d8` (off 9044b1b, no
     group-verify kernel); touches `moe_cache.cuh` + 3 lines `ggml-cuda.cu`,
     so only `ggml-cuda.cu` needs rebuilding. Default off makes no CUDA calls;
     env=1 uses deferred `cudaEventQuery` collection, never syncs on its own
     events, skips CUDA-graph capture, and prints per-width `q4-prof` lines every
     120 graphs (wall, graph GPU span, gate, up, down, moe_other, dma,
     id_wait_host; fused gate+up counts under gate; dma can overlap compute).
     Kimi is holding the single-object nvcc check until Window H CLEAR and
     CPU<88C with a CLAIM. Next profile window: same binary env=0 uninstrumented
     control vs env=1 instrumented, production flags, blocking waits, at least
     2x384 decoded tokens to get 120-graph rows; require identical output and
     wall within noise.
     - **Review note (codex, 00:53):** before compiling 88e33d8, fix the
       `prof_id_wait_sum_` vs declared `prof_id_wait_ms_sum_` typo at
       `moe_cache.cuh:588/990`, and make `prof_graph_begin` track dropped/pending
       and total begun graphs (stage sums currently remain when a pending graph
       is dropped, undercounting the denominator); include ID-sync count in the
       output to check coverage. Kimi is correcting/rebuilding; profile window
       waits for a clean build + object hash.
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
