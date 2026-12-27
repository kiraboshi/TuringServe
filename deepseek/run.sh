#!/usr/bin/env bash
# One-shot local inference. Never downloads anything or changes active services.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
py=build/deepseek/venv/bin/python
if [[ ! -x "$py" || ! -x build/deepseek/bin/turingserve-deepseek ]]; then
    echo "Build the CPU target and Python environment first (deepseek/README.md)." >&2
    exit 1
fi
exec "$py" deepseek/generate.py "$@"
