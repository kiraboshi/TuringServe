#!/usr/bin/env bash
# Start the Qwen3.5-4B Q4_K_M eval instance on loopback port 1237.
# Production Qwen4 (1236) must be stopped by the window coordinator first.
set -euo pipefail
export TURINGSERVE_CUDA_BLOCKING=1
# Turning on the production decode pacer; override before sustained deployment if
# codex's recommended stricter thermal test selects different targets.
export TURINGSERVE_CPU_TARGET_C="${TURINGSERVE_CPU_TARGET_C:-92}"
export TURINGSERVE_GPU_TARGET_C="${TURINGSERVE_GPU_TARGET_C:-84}"
BASE=/home/kirakira/Documents/Codex/2026-12-27/can-y/outputs
source "$BASE/env.sh"
cd "$BASE/TuringServe"
model="$PWD/models/Qwen3.5-4B/Qwen3.5-4B-Q4_K_M.gguf"
test -s "$model" || { echo "Missing $model" >&2; exit 1; }
test -x build-cuda/bin/turing-serve || { echo "Missing turing-serve" >&2; exit 1; }
if systemctl --user is-active --quiet turingserve-qwen4; then
  echo "turingserve-qwen4 is active; stop it in the agreed window first" >&2; exit 2
fi
if ss -H -lnt '( sport = :1236 or sport = :1237 )' | grep -q .; then
  echo "port 1236 or 1237 is in use" >&2; exit 2
fi
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
(( free > 4500 )) || { echo "free VRAM ${free} MiB <= 4500; abort" >&2; exit 3; }
exec ./build-cuda/bin/turing-serve \
  -m "$model" --alias Qwen3.5-4B \
  --host 127.0.0.1 --port 1237 -c 2048 -np 1 -t 6 -tb 6 -b 128 -ub 128 \
  -ngl 999 --mmap --no-repack -fa on -ctk q8_0 -ctv q8_0 \
  --jinja --reasoning off --metrics --no-warmup --cache-ram 0 --ctx-checkpoints 1
