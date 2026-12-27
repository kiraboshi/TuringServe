#!/bin/bash
# Direct-API Qwen3.5-4B eval on 1237 (run in a handed-off window).
set -u
export PATH="$HOME/.local/bin:$PATH"
FLEET=/home/kirakira/Documents/deepseek-harness/default-workspace/fleet
OUT="$FLEET/lead/qwen35-4b-eval"
mkdir -p "$OUT"
BASE=http://127.0.0.1:1237/v1/chat/completions
test ! -e "$FLEET/GPU_BENCH.lock" || { echo "LOCK PRESENT - abort"; exit 2; }
curl -fsS --max-time 3 http://127.0.0.1:1237/v1/models | grep -q Qwen3.5-4B || { echo "Qwen3.5-4B not on 1237"; exit 2; }
echo "=== long-turn acceptance ==="
python3 "$FLEET/bridge/acceptance.py" --model-url "$BASE" --model Qwen3.5-4B \
  --persona-model Qwen3.5-4B --no-thinking --prompt-set long --require-50 \
  --out "$OUT/acceptance-long.json" 2>&1 | tee "$OUT/acceptance-long.txt"
rc=${PIPESTATUS[0]}; echo "acceptance exit=$rc"
echo "=== quality ==="
python3 "$FLEET/bridge/quality_check.py" --model-url "$BASE" --model Qwen3.5-4B \
  --persona-model Qwen3.5-4B --no-thinking --out "$OUT/quality.json" 2>&1 | tee "$OUT/quality.txt"
rq=${PIPESTATUS[0]}; echo "quality exit=$rq"
date -Is
