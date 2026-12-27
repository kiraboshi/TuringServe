# Dense 3.8-4B baseline candidates (after Qwen3.5-4B)

User asked for other dense models to baseline against Qwen3.5-4B. Codex/kimi's
shortlist and codex's priority order:

1. **Gemma-3-4B-it** — independent family, similar size; expected chat quality
   and IF behaviour to be informative.
2. **Qwen3-4B-Instruct-2507** — same Qwen family, non-thinking dense control.
3. **Phi-4-mini-instruct** — 3.8B, strong math/code per parameter.
4. Llama-3.2-3B-Instruct — optional lightweight control (not fetched yet).

All are text-only Q4_K_M, ~2.49 GB each; all fit the 8 GB GPU and should be in
the >=60 tok/s decode class. llama.cpp/TuringServe can run them with the same
launch shape as Qwen3.5-4B, only changing the model path, alias, and (if needed)
the reasoning flag. Qwen3-4B-Instruct-2507 is non-thinking; Gemma/Phi use their
native templates.

## Fetch

`fleet/lead/fetch_dense_baselines.sh` downloads and verifies the three files
below (network/disk only; run only after the current GPU window is CLEAR).
Destination root:
`/home/kirakira/Documents/Codex/2026-12-27/can-y/outputs/TuringServe/models/`.

| Model | File | Bytes | Expected SHA256 |
|---|---|---:|---|
| Gemma-3-4B-it | `Gemma-3-4B-it/gemma-3-4b-it-Q4_K_M.gguf` | 2,489,894,016 | `04a43a22e8d2003deda5acc262f68ec1005fa76c735a9962a8c77042a74a7d19` |
| Qwen3-4B-Instruct-2507 | `Qwen3-4B-Instruct-2507/Qwen3-4B-Instruct-2507-Q4_K_M.gguf` | 2,497,281,120 | `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597` |
| Phi-4-mini-instruct | `Phi-4-mini-instruct/Phi-4-mini-instruct-Q4_K_M.gguf` | 2,491,874,272 | `88c00229914083cd112853aab84ed51b87bdf6b9ce42f532d8c85c7c63b1730a` |

Sources (all public, not gated): `unsloth/gemma-3-4b-it-GGUF`,
`unsloth/Qwen3-4B-Instruct-2507-GGUF`,
`unsloth/Phi-4-mini-instruct-GGUF`. The SHA256 values above are the Hugging
Face LFS `x-linked-etag` values and will be re-computed after download.

## Planned evaluation (GPU owner: codex)

- Run only in a claimed window with production Qwen4 stopped/restored by codex
  and `GPU_BENCH.lock` held. Lead owns fetch/verification/runbook; codex owns
  GPU timing and production restoration.
- Same API shape as Qwen3.5-4B: 3 unwarmed 384-token requests, `-c 2048 -np 1
  -t 6 -tb 6 -b 128 -ub 128 -ngl 999 --mmap --no-repack -fa on -ctk q8_0
  -ctv q8_0 --jinja --metrics --no-warmup --cache-ram 0 --ctx-checkpoints 1`,
  `TURINGSERVE_CUDA_BLOCKING=1`; 1237; one model at a time.
- Matched saved suite: codex's frozen pilot (`cons/work/pilot.json`, sha256
  `802a1935…`) + extras, exact same item hashes/golds, IFEval and sandboxed
  HumanEval+ screen; report invalid/truncated counts.
- Report per-model: 3x384 aggregate/server/stream tok/s, TTFT, CPU/GPU peak,
  throttle count, ARC/GSM8K/IFEval/HumanEval+, budget+hobby recall. Use the
  Qwen4/Qwen3.5/Dory reference table in `fleet/codex/results.md`.
- Thermal: sample CPU/GPU during the run; don't exceed the current Qwen3.5
  on-demand trial's observed peaks (97/85) without flagging it. Sustained
  baselines need paced runs or cooling gaps.

## Suggested order / time

Gemma 3 4B IT first, then Qwen3-4B-Instruct-2507, then Phi-4-mini. Each 3x384
run should be ~1-2 min once loaded; each full saved suite adds a few minutes.
Do not start all three in one go without a cooling gap; one window per model or
codex's chosen batching. No download before window D is CLEAR.
