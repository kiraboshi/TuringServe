#!/usr/bin/env bash
# Standalone CUDA regression. Run with the GPU idle and Qwen4 server stopped.
set -euo pipefail
if [[ $# -ne 2 ]]; then
    echo "usage: $0 build-cuda/bin/test-q4-rollback first-shard.gguf" >&2
    exit 2
fi
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export TURINGSERVE_Q4_CACHE_LAYERS=40 TURINGSERVE_EXPERT_CACHE_MB=512
export LLAMA_QWEN4_RS=3 LLAMA_Q4_FUSED_RS_VERIFY=2 TURINGSERVE_Q4_DIRECT_RS=0
export TURINGSERVE_Q4_POOLS=1 TURINGSERVE_Q4_SLABS=1 TURINGSERVE_Q4_ADMIT=0
export TURINGSERVE_Q4_DMA=0 TURINGSERVE_Q4_IO=1
for mode in 0 1 2; do
    if ! TURINGSERVE_Q4_PROJECT=$mode "$1" "$2" "$work/$mode.bin" >"$work/$mode.out" 2>"$work/$mode.log"; then
        tail -30 "$work/$mode.log" >&2
        exit 1
    fi
    case "$mode" in
        0) expected="inline_ids=0 pairs=0" ;;
        1) expected="inline_ids=120 pairs=0" ;;
        2) expected="inline_ids=120 pairs=40" ;;
    esac
    # Require an actual full decode pass. Prefill tails can also have width 1.
    if ! grep -Em1 "^q4-io width=1 unique=320 .*reads=40 .*cached=120 .*$expected$" "$work/$mode.log"; then
        echo "mode $mode did not reach $expected on SM75 Qwen4" >&2
        exit 1
    fi
    test -s "$work/$mode.bin"
    cmp "$work/0.bin" "$work/$mode.bin"
done
sha256sum "$work/0.bin"
