#!/bin/bash
set -eu
base=${1:?Pass the TuringServe production source directory}
lib="$base/build-cuda/bin"
g++ -std=c++17 -O2 -Wall -Wextra -DGGML_BACKEND_SHARED -DGGML_SHARED -DGGML_USE_CPU -DGGML_USE_CUDA -DLLAMA_SHARED -I"$base/include" -I"$base/ggml/include" "$(dirname "$0")/verify.cpp" -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-cpu -lggml-cuda -lggml-base -o "${2:-verify}"
