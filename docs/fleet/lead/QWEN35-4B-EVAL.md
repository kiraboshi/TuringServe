# Qwen3.5-4B fallback runbook (lead)

Prepared while Dory K1 is under test. Do not download or start while
`fleet/GPU_BENCH.lock` exists or codex owns a GPU/IO window.

## Artifact

- `unsloth/Qwen3.5-4B-GGUF`, file `Qwen3.5-4B-Q4_K_M.gguf`, 2,740,937,888 bytes
  (2.74 GB). Apache-2.0. Text-only use; do NOT download/use mmproj for chat.
- URL: https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf
- Target dir: `/home/kirakira/Documents/Codex/2026-12-27/can-y/outputs/TuringServe/models/Qwen3.5-4B/`
- Expected SHA256 (HF LFS metadata): `00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4`; verify with `sha256sum` and size 2,740,937,888 bytes.

```bash
mkdir -p /home/kirakira/Documents/Codex/2026-12-27/can-y/outputs/TuringServe/models/Qwen3.5-4B
curl -L --fail --retry 3 -C - \
  -o /home/kirakira/Documents/Codex/2026-12-27/can-y/outputs/TuringServe/models/Qwen3.5-4B/Qwen3.5-4B-Q4_K_M.gguf \
  https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf
```

## Launch (port 1237, production 1236 stopped in an explicit window)

```bash
ENG=/home/kirakira/Documents/Codex/2026-12-27/can-y/outputs/TuringServe
MODELS=$ENG/models
"$ENG/build-cuda/bin/turing-serve" \
  -m "$MODELS/Qwen3.5-4B/Qwen3.5-4B-Q4_K_M.gguf" --alias Qwen3.5-4B \
  --host 127.0.0.1 --port 1237 -c 2048 -np 1 -t 6 -tb 6 -b 128 -ub 128 \
  -ngl 999 --mmap --no-repack -fa on -ctk q8_0 -ctv q8_0 \
  --jinja --reasoning off --metrics --no-warmup --cache-ram 0 --ctx-checkpoints 1
```

Check `curl -s http://127.0.0.1:1237/v1/models` shows exactly `Qwen3.5-4B`.
Keep the production 1236 service stopped until the window is released;
restore it afterward as codex directs.

## Minimal evaluation sequence (in one claimed window)

1. Long-turn throughput acceptance (direct API):
   `python3 fleet/bridge/acceptance.py --model-url http://127.0.0.1:1237/v1/chat/completions --model Qwen3.5-4B --persona-model Qwen3.5-4B --no-thinking --prompt-set long --require-50 --out fleet/lead/qwen35-4b-long.json`
2. Conversational quality screen:
   `python3 fleet/bridge/quality_check.py --model-url http://127.0.0.1:1237/v1/chat/completions --model Qwen3.5-4B --persona-model Qwen3.5-4B --no-thinking --out fleet/lead/qwen35-4b-quality.json`
3. Live XMPP sanity (new room, identity qwen, port 1237):
   adapt `fleet/lead/bridge_long_turn.sh` with ROOM=bridge-qwen35-4b,
   model-url ...:1237, --model/--persona-model Qwen3.5-4B; expect 3 long
   replies, >=128 tokens if the model follows length instructions.
4. Frozen pilot (ARC 32 + GSM8K 32) and extra screens (custom workloads,
   chat, IFEval/HumanEval+): coordinate with codex; use
   `public_bench.py --items /home/kirakira/Documents/Codex/2026-12-27/cons/work/pilot.json --port 1237 --model Qwen3.5-4B`.
5. If all pass, decide final service state with kirakira/codex (Qwen4 exact
   remains below 50; a Qwen3.5-4B chat participant may require swapping or a
   documented VRAM-split; see STATUS.md final-state options).

## Decision gate

- Required: sustained decode >=50 tok/s with >=128-token multi-turn replies,
  auto quality score >=5/6 (same case set), and pilot quality meaningfully
  better than Dory K1's weak arithmetic. If yes, it is the live chat fallback;
  if no, report and fall back to Dory K1 (fast but weak quality) or keep
  Qwen4 exact as the documented primary.

## Service-unit / handoff details (coordinated with codex, 00:14 AEDT)

- Model file: `/home/kirakira/Documents/Codex/2026-12-27/can-y/outputs/TuringServe/models/Qwen3.5-4B/Qwen3.5-4B-Q4_K_M.gguf`
  (expected 2,740,937,888 bytes, SHA256 `00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4`).
- Launch script: `fleet/lead/start-qwen35-4b.sh` (sources can-y env.sh,
  requires `turingserve-qwen4` inactive, ports 1236+1237 free, free VRAM >4500 MiB).
- Independent transient unit (for coordinator's restore timer):
  `systemd-run --user --unit=turingserve-qwen35-4b -p WorkingDirectory=/home/kirakira/Documents/Codex/2026-12-27/can-y/outputs/TuringServe --description='Qwen3.5-4B eval on 1237' /home/kirakira/Documents/deepseek-harness/default-workspace/fleet/lead/start-qwen35-4b.sh`
  (unit name `turingserve-qwen35-4b.service`; no restart policy).
- Stop/restore:
  `systemctl --user stop turingserve-qwen35-4b; systemctl --user reset-failed turingserve-qwen35-4b; systemctl --user start turingserve-qwen4`.
- Endpoint: `http://127.0.0.1:1237/v1`, alias `Qwen3.5-4B`; context 2048, one slot, full GPU offload. Do not touch production/voice. Periodically verify `/v1/models` contains only `Qwen3.5-4B`.
