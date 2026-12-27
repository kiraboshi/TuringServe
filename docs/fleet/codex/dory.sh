#!/bin/bash
# Isolated loopback service. No changes to other services.
set -euo pipefail
base="$HOME/Documents/Codex/2026-12-27/can-y/outputs"
source "$base/env.sh"
cd "$base/TuringServe"
model="$PWD/models/Dory2.0-4B-Q4_K_M.gguf"
test -s "$model"
test -x build-cuda/bin/turing-serve
args=(./build-cuda/bin/turing-serve -m "$model" --alias Dory2.0-4B
      --host 127.0.0.1 --port 1235 -c 2048 -np 1 -t 6 -b 512 -ub 512
      -ngl 999 -fa on --jinja --reasoning off --metrics --no-warmup
      --override-kv 'dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:per_loop')
if [[ ${1:-} != --run ]]; then printf '%q ' "${args[@]}"; echo; exit 0; fi
if systemctl --user is-active --quiet turingserve-qwen4 || ss -H -lnt '( sport = :1235 or sport = :1236 )' | grep -q .; then
    echo 'Production or trial port busy' >&2
    exit 2
fi
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
(( free > 4500 )) || exit 3
exec "${args[@]}"
