#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
backend=${1:-cuda}
case "$backend" in
    cpu) preset=cpu-release ;;
    cuda)
        preset=cuda-turing
        if [[ -n ${CUDA_HOME:-} ]]; then export PATH="$CUDA_HOME/bin:$PATH"; fi
        command -v nvcc >/dev/null || { echo 'Set CUDA_HOME or put nvcc on PATH.' >&2; exit 1; }
        ;;
    *) echo "Usage: $0 [cpu|cuda]" >&2; exit 2 ;;
esac
build="build-$backend"
cmake --preset "$preset" -B "$build"
cmake --build "$build" --parallel "${JOBS:-6}" --target turing-serve \
    llama-bench llama-completion test-backend-ops test-neuron-lab test-server-lab test-q4-routing
