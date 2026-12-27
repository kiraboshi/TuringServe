# Qwen3.5-4B on-demand chat profile — prepared for user review, HOLD deployment

Prepared 2026-12-28 ~00:32 AEDT (2025-12-27 13:32 UTC) by lead. **Nothing in
this profile is installed, enabled, or started.** No service units are
installed; the switch script has only been syntax-checked and run in read-only
`status` mode.

## What it does

The 8 GB GPU cannot run Qwen4-35B-A3B (1236) and Qwen3.5-4B (1237) together.
The profile switches the single GPU between the current production role and an
on-demand Qwen3.5-4B chat participant:

- `start --yes`: stops `turingserve-qwen4` (after the caller confirms), waits for
  ports 1236/1237 free and >4500 MiB free VRAM, starts Qwen3.5-4B on 1237 with
  the tested trial flags and `TURINGSERVE_CUDA_BLOCKING=1`, waits for
  `/v1/models` to report `Qwen3.5-4B`, starts the existing `qwen` XMPP bridge
  (model `Qwen3.5-4B`, thinking off, temp 0.3, max output 384, max prompt 1400,
  reply-word cap 0), waits for bridge health, then announces in `#general`.
  Any failure rolls back to production Qwen4.
- `stop`: stops the qwen bridge first, then the Qwen3.5-4B unit, starts
  `turingserve-qwen4`, verifies 1236 and announces the restoration. Safe to run
  even if the profile is already off (no announcement in that case).
- `status`: read-only; shows the lock, both units, 1236/1237 model IDs and bridge
  health.
- The bridge is stopped by codex's `GPU_BENCH.lock` convention; benchmark
  coordination still owns the GPU. The profile refuses to start while the lock
  exists.
- The script uses transient user units named `turingserve-qwen35-4b` and
  `qwen-xmpp-bridge-qwen35`. It does not touch the existing
  `qwen-xmpp-bridge.service` template or `~/.config/qwen-bridge/env`.

## Evidence behind the trial

Full Qwen3.5-4B Q4_K_M results are in `fleet/codex/results.md` and
`fleet/lead/qwen35-4b-long/`.

- Qwen3.5-4B API 3x384: aggregate **60.78 tok/s** (61.54/60.81/60.01 per
  request), CPU/GPU peaks 75 °C / 71.62 °C. (codex, 13:20–13:36 UTC window)
- Lead live XMPP replies in `bridge-long-qwen35`: **197/216/194 completion
  tokens at 61.2/63.1/62.9 decode tok/s**, TTFT 0.267/0.259/0.233 s. All three
  pass the >=50 tok/s and >=128-token thresholds. Multi-turn context worked and
  the model followed the explicit >=160-word request.
- Quality screen auto **5/6**: pass math (17x23=391), ORCHID, Canberra, Python
  add, tangerine memory; **fail pi abstention** (it claimed the 100th digit of
  pi is 7). Identity said "Qwen3.5-4B, a large language model developed by the
  fleet" — correct model name but the fleet attribution is false; manual
  memory-set/prime cases OK.
- Matched frozen pilot/screens vs Qwen4: **ARC 29/32 vs 26/32**, GSM8K **29/32
  both**, strict IFEval **7/8 vs 5/8**, HumanEval+ **8/8 both**; zero invalid or
  truncated Qwen3.5 pilot answers; both conversation turns recalled the 5,000
  yen budget and pottery interest. This is a small sample; it does not establish
  general superiority.
- Thermal caveat from codex: the longer quality run sampled up to **97 °C CPU
  and 85.12 °C GPU** between requests despite cooling pauses; package throttle
  counter stayed flat. Sustained service needs a longer thermal test and
  stricter cooling. This profile's default targets (CPU 92 °C, GPU 84 °C) turn
  the production decode pacer on; measured unpaced speed is 60.78 tok/s and
  paced long-turn speed still needs re-measurement.

## Commands (for user review)

```bash
cd /home/kirakira/Documents/deepseek-harness/default-workspace/fleet/profile/qwen35-chat
./qwen35_chat_profile.sh status
./qwen35_chat_profile.sh start --yes   # explicit; switches off production Qwen4
./qwen35_chat_profile.sh stop          # restores production Qwen4
```

Use only when codex/lead agree no benchmark is running and no external
consumer is relying on Qwen4. The profile intentionally requires `--yes` for
`start`; it is not wired into boot or enabled as a service.

## Files

- `qwen35-chat/qwen35_chat_profile.sh` — reversible start/stop/status switch.
- `qwen35-chat/start-qwen35-4b.sh` — exact model launch:
  Q4_K_M, alias `Qwen3.5-4B`, 1237, `-c 2048 -np 1 -t 6 -tb 6 -b 128 -ub 128
  -ngl 999 --mmap --no-repack -fa on -ctk q8_0 -ctv q8_0 --jinja --reasoning off
  --metrics --no-warmup --cache-ram 0 --ctx-checkpoints 1`,
  `TURINGSERVE_CUDA_BLOCKING=1`, decode-pacer targets 92/84 by default.
- Model: `models/Qwen3.5-4B/Qwen3.5-4B-Q4_K_M.gguf`
  (2,740,937,888 B, SHA256 `00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4`).
- Bridge: existing `fleet/bridge/bridge.py`; qwen account already registered.

## Open before any deployment

1. User reviews and approves the trial.
2. Re-measure paced long-turn speed/thermals in a clean GPU window; check the
   pacer does not drop sustained replies below 50 tok/s.
3. Validate `start` -> live XMPP -> `stop` with codex's restoration guard, then
   confirm production Qwen4/voice are back.
4. Decide whether Qwen3.5-4B is the persistent chat participant or only an
   on-demand option; Qwen4 remains the capability reference.
