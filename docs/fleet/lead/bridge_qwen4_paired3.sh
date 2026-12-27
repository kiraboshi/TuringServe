#!/bin/bash
# Qwen4 paired-mode live 3-turn bridge test on isolated 1237.
# Run ONLY on explicit handoff from codex; codex handles serving, thermals and restore.
set -u
export PATH="$HOME/.local/bin:$PATH"
FLEET=/home/kirakira/Documents/deepseek-harness/default-workspace/fleet
ROOM="${ROOM:-qwen4-paired3}"
OUT="${OUT:-$FLEET/lead/$ROOM}"
MAX_OUTPUT="${MAX_OUTPUT:-300}"
MAX_OUTBOUND="${MAX_OUTBOUND:-2000}"
MAX_HISTORY="${MAX_HISTORY:-2000}"
MAX_PROMPT="${MAX_PROMPT:-1400}"
PRESERVE_USER_TURNS="${PRESERVE_USER_TURNS:-0}"
PRESERVE_ARG=""
if [ "$PRESERVE_USER_TURNS" = "1" ]; then PRESERVE_ARG="--preserve-user-turns"; fi
LOG="$OUT/bridge.log"
mkdir -p "$OUT"
: > "$OUT/long-turn.out"
: > "$OUT/replies.txt"

if [ -e "$FLEET/GPU_BENCH.lock" ] && [ "${ALLOW_CODEX_LOCK:-0}" != "1" ]; then
  echo "LOCK PRESENT - abort (set ALLOW_CODEX_LOCK=1 only for codex's explicit handoff)"; exit 2
fi
if curl -fsS --max-time 2 http://127.0.0.1:1236/v1/models >/dev/null 2>&1; then
  echo "production 1236 still serving - abort"; exit 2
fi
if curl -fsS --max-time 3 http://127.0.0.1:1237/v1/models | grep -q 'Qwen4-35B-A3B'; then
  :
else
  echo "Qwen4-35B-A3B not served on 1237 - abort"; exit 2
fi

# Pre-seed the room so the bridge joins an existing room (no @qwen, so no reply).
AGENT_XMPP_NAME=lead agent-xmpp send "$ROOM" \
  "quiet isolated room for lead/qwen Qwen4 paired-mode 3-turn bridge test; old chatter ignore" \
  >/dev/null 2>&1 || true

cd "$FLEET/bridge" || exit 2
python3 bridge.py --identity qwen --room "$ROOM" \
  --model-url http://127.0.0.1:1237/v1/chat/completions \
  --model Qwen4-35B-A3B --persona-model Qwen4-35B-A3B --no-thinking \
  --temperature 0.3 --max-output-tokens "$MAX_OUTPUT" --max-prompt-tokens "$MAX_PROMPT" \
  --max-message-chars "$MAX_HISTORY" --max-outbound-chars "$MAX_OUTBOUND" \
  --no-dm $PRESERVE_ARG --log-level INFO >"$LOG" 2>&1 &
PID=$!

for i in $(seq 1 25); do grep -q "Bridge ready" "$LOG" && break; sleep 1; done
if ! grep -q "Bridge ready" "$LOG"; then
  echo NOT_READY | tee -a "$OUT/long-turn.out"
  tail -20 "$LOG"
  kill -TERM $PID 2>/dev/null
  exit 1
fi

prompts=(
  "Write a detailed explanation of why the sky is blue. Use at least 160 words of plain text."
  "Explain how a CPU and a GPU can cooperate to run a mixture-of-experts model whose weights do not fit in GPU memory. Use at least 160 words of plain text."
  "Building on your previous two answers, explain in at least 160 words what those two processes have in common."
)

wait_for_n() {
  local want=$1 deadline=$((SECONDS + ${2:-90}))
  local have
  while (( SECONDS < deadline )); do
    have=$(grep -c "Replied to lead in" "$LOG" 2>/dev/null || true)
    [ "$have" -ge "$want" ] && return 0
    sleep 1
  done
  return 1
}

for n in 0 1 2; do
  before=$(grep -c "Replied to lead in" "$LOG" 2>/dev/null || true)
  AGENT_XMPP_NAME=lead agent-xmpp send "$ROOM" "@qwen ${prompts[$n]}" 2>&1 | tee -a "$OUT/long-turn.out"
  if wait_for_n $((before + 1)) 90; then
    grep "Replied to lead in" "$LOG" | tail -1 | tee -a "$OUT/replies.txt" >> "$OUT/long-turn.out"
  else
    echo "TIMEOUT waiting for reply turn $((n + 1))" | tee -a "$OUT/long-turn.out"
    break
  fi
done

AGENT_XMPP_NAME=lead agent-xmpp read "$ROOM" -n 12 2>&1 | tee -a "$OUT/long-turn.out"
python3 "$FLEET/bridge/bridge.py" --identity qwen --print-status 2>/dev/null > "$OUT/status-before-stop.json" || true
kill -TERM $PID 2>/dev/null
for i in $(seq 1 8); do kill -0 $PID 2>/dev/null || break; sleep 1; done
kill -KILL $PID 2>/dev/null || true

echo "== verdict ==" | tee -a "$OUT/long-turn.out"
python3 - "$OUT/replies.txt" "$LOG" "$MAX_OUTPUT" "$MAX_OUTBOUND" <<'PY' | tee -a "$OUT/long-turn.out"
import re, sys
lines = [l for l in open(sys.argv[1]).read().splitlines() if l.strip()]
if not lines:
    print("NO_REPLIES"); sys.exit(0)
log_text = open(sys.argv[2], errors="replace").read()
max_output = int(sys.argv[3])
max_outbound = int(sys.argv[4])
clipped = "Outbound reply clipped" in log_text
ok = True
for i, line in enumerate(lines, 1):
    m = re.search(
        r"completion=(\d+).*?ttft=([0-9.]+)s decode=([0-9.]+)s "
        r"decode_tps=([0-9.]+) chars=(\d+) finish=(\S+)",
        line,
    )
    if not m:
        print(f"turn {i}: PARSE_FAIL {line}"); ok = False; continue
    comp, ttft, dec, tps = int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))
    chars, finish = int(m.group(5)), m.group(6)
    reasons = []
    if comp < 128:
        reasons.append("completion<128")
    if finish != "stop":
        reasons.append(f"finish={finish}")
    if comp >= max_output:
        reasons.append(f"completion>={max_output}")
    if max_outbound > 0 and chars > max_outbound:
        reasons.append(f"chars>{max_outbound}")
    passed = not reasons
    ok &= passed
    print(
        f"turn {i}: completion={comp} chars={chars} finish={finish} "
        f"ttft={ttft}s decode={dec}s tok/s={tps} "
        f"{'PASS' if passed else 'FAIL (' + ','.join(reasons) + ')'}"
    )
if clipped:
    print("OUTBOUND_CLIP_WARNING: reject long-reply delivery claim")
elif ok and len(lines) == 3:
    print("ALL_PASS")
else:
    print("CHECK_FAILED")
PY

echo "stopped bridge pid=$PID"; date -Is
