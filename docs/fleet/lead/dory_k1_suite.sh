#!/bin/bash
# Dory K=1 evaluation suite for a handed-off GPU window (1235 live, alias Dory2.0-4B).
# Order: direct long-turn acceptance, conversational quality check, saved frozen pilot.
set -u
export PATH="$HOME/.local/bin:$PATH"
FLEET=/home/kirakira/Documents/deepseek-harness/default-workspace/fleet
OUT="$FLEET/lead/dory-k1-eval"
mkdir -p "$OUT"
LOCK="$FLEET/GPU_BENCH.lock"
BASE=http://127.0.0.1:1235/v1/chat/completions

test ! -e "$LOCK" || { echo "LOCK PRESENT - abort"; exit 2; }
curl -fsS --max-time 3 http://127.0.0.1:1235/v1/models | head -c 160; echo

echo "=== long-turn acceptance ==="
python3 "$FLEET/bridge/acceptance.py" --model-url "$BASE" --model Dory2.0-4B \
  --persona-model Dory2.0-4B --no-thinking --prompt-set long --require-50 \
  --out "$OUT/acceptance-long.json" 2>&1 | tee "$OUT/acceptance-long.txt"
rc=${PIPESTATUS[0]}; echo "acceptance exit=$rc"

echo "=== conversational quality ==="
python3 "$FLEET/bridge/quality_check.py" --model-url "$BASE" --model Dory2.0-4B \
  --persona-model Dory2.0-4B --no-thinking --out "$OUT/quality.json" 2>&1 | tee "$OUT/quality.txt"

echo "=== saved frozen public pilot (64 items) ==="
printf 'pid=%s purpose=dory-public-pilot token=suite started=%s\n' "$$" "$(date -Is)" > "$LOCK"
( cd /home/kirakira/Documents/Codex/2026-12-27/cons/outputs && \
  python3 public_bench.py --items /home/kirakira/Documents/Codex/2026-12-27/cons/work/pilot.json \
    --port 1235 --model Dory2.0-4B --out "$OUT/dory-k1-pilot.jsonl" ) 2>&1 | tee "$OUT/pilot.txt"
prc=${PIPESTATUS[0]}; rm -f "$LOCK"; echo "pilot exit=$prc"
ls -la "$OUT"
