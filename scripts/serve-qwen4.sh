#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
stem=Qwen4-35B-A3B-UD-Q2_K_XL
model="${TURINGSERVE_MODEL_DIR:-$PWD/models/$stem}/$stem"
for shard in "$model"-0000{1,2}-of-00002.gguf; do
    [[ -s $shard ]] || { echo "Missing $shard" >&2; exit 1; }
done
# The backing weights remain mapped in host memory. Cache active matrices
# in a bounded GPU pool.
case "${TURINGSERVE_SPEC_RS:-0}" in
    0) unset LLAMA_QWEN4_RS ;;
    [1-7]) export LLAMA_QWEN4_RS="$TURINGSERVE_SPEC_RS" ;;
    *) echo "TURINGSERVE_SPEC_RS must be 0 to 7" >&2; exit 2 ;;
esac
export TURINGSERVE_EXPERT_CACHE_MB="${TURINGSERVE_EXPERT_CACHE_MB:-auto}"
export TURINGSERVE_Q4_CACHE_LAYERS="${TURINGSERVE_Q4_CACHE_LAYERS:-40}"
# Size-matched cache pools and grouped pinned transfers, exact routing.
export TURINGSERVE_Q4_POOLS="${TURINGSERVE_Q4_POOLS:-1}"
export TURINGSERVE_Q4_SLABS="${TURINGSERVE_Q4_SLABS:-1}"
export TURINGSERVE_Q4_ADMIT="${TURINGSERVE_Q4_ADMIT:-0}"
export TURINGSERVE_CPU_TARGET_C="${TURINGSERVE_CPU_TARGET_C:-92}"
export TURINGSERVE_GPU_TARGET_C="${TURINGSERVE_GPU_TARGET_C:-84}"
# Share input quantization and fuse CPU gate, up and SwiGLU during decode.
export TURINGSERVE_FUSE_EXPERTS="${TURINGSERVE_FUSE_EXPERTS:-1}"
exec ./build-cuda/bin/turing-serve -m "$model-00001-of-00002.gguf" \
    --alias Qwen4-35B-A3B --host 127.0.0.1 --port 1236 --path "$PWD/webui" \
    -c 2048 -np 1 -t 6 -tb 6 -b 128 -ub 128 -ngl 999 --mmap --no-repack \
    -fa on -ctk q8_0 -ctv q8_0 --jinja --reasoning off --metrics \
    --no-warmup --cache-ram 0 --ctx-checkpoints 1 \
    -ot 'token_embd\.weight=CPU,^blk\.[0-9]+\.ffn_(up|down|gate|gate_up)_exps\.weight$=CPU' "$@"
