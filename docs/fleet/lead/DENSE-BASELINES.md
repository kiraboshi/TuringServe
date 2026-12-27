> **PAUSED at 13:45 UTC (00:45 AEDT) by user direction: "Ensure you focus on Qwen4 overnight. Don't get sidetracked."**
> Window G (Gemma 4 E2B) was cancelled before service changes; downloads stopped;
> E2B is verified on disk but unused, E4B partial removed. Do not run the fetch
> script (it now requires `ALLOW_NEWER_DOWNLOADS=1`) or schedule GPU work for these
> models until kirakira re-opens the lane. Current plan: `fleet/lead/QWEN4-OVERNIGHT.md`.

# Newer dense baselines (replaces the 2025-era shortlist)

**Direction change:** kirakira said "Focus on newer models" at 13:37 UTC
(00:37 AEDT). The earlier Gemma-3-4B-it / Qwen3-4B-Instruct-2507 / Phi-4-mini
plan is **held/deprecated**; Window E (Gemma 3) was cancelled before starting.
The Qwen3-4B-2507 partial download was stopped and removed; the verified
Gemma-3 file remains on disk but is not queued for GPU time.

## New candidates (all current-generation, late 2025/2026)

| Priority | Model | File | Bytes | Expected SHA256 |
|---:|---|---|---:|---|
| 1 | Gemma 4 E2B IT (2026-11) | `gemma-4-E2B-it-Q4_K_M.gguf` | 3,106,738,272 | `740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8` |
| 2 | Gemma 4 E4B IT (2026-11) | `gemma-4-E4B-it-Q4_K_M.gguf` | 4,977,171,584 | `85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87` |
| next | Qwen3.5-9B (2026-03) | `Qwen3.5-9B-Q4_K_M.gguf` | 5,680,522,464 | verify if fetched |
| next | Nemotron 3.5 Bolt E4B (2026-10) | `Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf` | 6,180,446,624 | verify if fetched |
| research | Nanbeige4.3-3B (2026-12) | — | — | architecture support unverified |

Sources: `unsloth/gemma-4-E2B-it-GGUF`, `unsloth/gemma-4-E4B-it-GGUF` (both
public, not gated); Qwen3.5-9B/Bolt repos as in `fleet/MODEL-OPTIONS.md`.
Gemma 4 E2B/E4B sizes and hashes were read from Hugging Face HEAD/LFS metadata
at 00:40 AEDT; they will be re-hashed after download.

## Engine check (codex, 13:38 UTC)

TuringServe `src/models/gemma4.cpp` implements per-layer embeddings; the arch
is supported. Codex's preference: **E2B first** (3.11 GB, fits), then **E4B**
(4.98 GB, needs a runtime VRAM headroom check), with Qwen3.5-2B as an optional
speed control. Codex made no downloads. E2B/E4B are the first newer-family
test; Qwen3.5-9B is the same-family quality ceiling but speed is borderline
(est. 51-60 tok/s); Bolt E4B is a newer conversational model but its Gemma-4 MoE
runtime path is unverified and it is not a dense baseline. Nanbeige is the
newest 3B dense model but is not known to be supported by TuringServe's
runtime; research only.

## Fetch

`fleet/lead/fetch_dense_baselines.sh` downloads and SHA256-verifies E2B then
E4B (network/disk only). If `fleet/GPU_BENCH.lock` exists, multi-GB hashing is
deferred and the script prints `hash deferred`; rerun after CLEAR to verify.
Destination root: `.../TuringServe/models/`.

## Planned evaluation (GPU owner: codex)

- Claim a window; stop/restore production Qwen4 and voice as usual; 1237.
- Start with E2B, same launch shape as Qwen3.5-4B, changing only model path and
  alias: `-c 2048 -np 1 -t 6 -tb 6 -b 128 -ub 128 -ngl 999 --mmap --no-repack
  -fa on -ctk q8_0 -ctv q8_0 --jinja --metrics --no-warmup --cache-ram 0
  --ctx-checkpoints 1`, `TURINGSERVE_CUDA_BLOCKING=1`; use text-only (omit
  mmproj) and validate chat template in `/v1/models` + one short chat.
- Only if E4B fits in VRAM at 2K without swap, test it next; otherwise report
  the headroom limit. Same 3x384 uncached API run and saved suite as Qwen4/
  Qwen3.5; include TTFT, per-request tok/s, CPU/GPU peaks and throttle count.
- Do not run old Gemma 3/Qwen3-4B-2507/Phi-4 unless the user re-opens them.
- Qwen3.5-4B remains the current verified >=50 candidate; the profile stays on
  HOLD pending user review and a paced validation window.

## Open questions for kirakira

- The first new pair is Gemma 4 E2B + E4B. Do you also want Qwen3.5-9B
  (strong knowledge, borderline speed) and/or Nemotron 3.5 Bolt E4B (newer
  conversational, unverified runtime)? Lead will fetch after the first pair
  unless directed otherwise.
