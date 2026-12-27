#!/usr/bin/env bash
# Run only against the five complete, hash-checked GGUF shards.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export OMP_NUM_THREADS=3 OMP_WAIT_POLICY=PASSIVE
py=build/deepseek/venv/bin/python
model=models/DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ1_S
"$py" deepseek/check.py
build/deepseek/bin/test-deepseek "$model"
"$py" deepseek/test_text.py --full
