#!/bin/bash
# Live XMPP long-turn acceptance via the bridge (run only on Dory K1 handoff).
set -u
export PATH="$HOME/.local/bin:$PATH"
FLEET=/home/kirakira/Documents/deepseek-harness/default-workspace/fleet
OUT="$FLEET/lead/qwen35-4b-long"
ROOM=bridge-long-qwen35
LOG="$OUT/bridge.log"
mkdir -p "$OUT"
: > "$OUT/long-turn.out"
test ! -e "$FLEET/GPU_BENCH.lock" || { echo "LOCK PRESENT - abort"; exit 2; }
curl -fsS --max-time 3 http://127.0.0.1:1237/v1/models | grep -q Qwen3.5-4B || { echo "Dory not on 1235"; exit 2; }
AGENT_XMPP_NAME=lead agent-xmpp send "$ROOM" "new room for Qwen3.5-4B long-turn bridge acceptance; old message, ignore" >/dev/null 2>&1
cd "$FLEET/bridge"
python3 bridge.py --identity qwen --room "$ROOM" \
  --model-url http://127.0.0.1:1237/v1/chat/completions \
  --model Qwen3.5-4B --persona-model Qwen3.5-4B --no-thinking \
  --temperature 0.3 --max-output-tokens 384 --max-prompt-tokens 1400 \
  --log-level INFO >"$LOG" 2>&1 &
PID=$!
for i in $(seq 1 15); do grep -q "Bridge ready" "$LOG" && break; sleep 1; done
grep -q "Bridge ready" "$LOG" || { echo NOT_READY | tee -a "$OUT/long-turn.out"; tail -20 "$LOG"; kill -TERM $PID 2>/dev/null; exit 1; }
prompts=(
 "Write a detailed explanation of why the sky is blue. Use at least 160 words of plain text."
 "Explain how a CPU and a GPU can cooperate to run a mixture-of-experts model whose weights do not fit in GPU memory. Use at least 160 words of plain text."
 "Building on your previous two answers, explain in at least 160 words what those two processes have in common."
)
for n in 0 1 2; do
  AGENT_XMPP_NAME=lead agent-xmpp send "$ROOM" "@qwen ${prompts[$n]}" 2>&1 | tee -a "$OUT/long-turn.out"
  sleep 12
done
AGENT_XMPP_NAME=lead agent-xmpp read "$ROOM" -n 12 2>&1 | tee -a "$OUT/long-turn.out"
python3 "$FLEET/bridge/bridge.py" --identity qwen --print-status 2>/dev/null > "$OUT/status-before-stop.json" || true
kill -TERM $PID 2>/dev/null
for i in $(seq 1 5); do kill -0 $PID 2>/dev/null || break; sleep 1; done
kill -KILL $PID 2>/dev/null || true
echo "== metrics ==" | tee -a "$OUT/long-turn.out"
grep -E "Replied to lead.*completion=" "$LOG" | tee -a "$OUT/long-turn.out"
echo "stopped bridge pid=$PID"; date -Is
