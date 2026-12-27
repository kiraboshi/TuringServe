#!/usr/bin/env bash
# On-demand, reversible Qwen3.5-4B chat profile (user review only; nothing is
# installed/enabled by this file). Start/stop switches the single 8 GB GPU
# between production Qwen4 (1236, no XMPP bridge) and Qwen3.5-4B (1237) + the
# qwen XMPP participant in #general.
#
#   qwen35_chat_profile.sh status
#   qwen35_chat_profile.sh start --yes
#   qwen35_chat_profile.sh stop
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
FLEET=/home/kirakira/Documents/deepseek-harness/default-workspace/fleet
PROFILE="$FLEET/profile/qwen35-chat"
BRIDGE_DIR="$FLEET/bridge"
QWEN_UNIT=turingserve-qwen35-4b
BRIDGE_UNIT=qwen-xmpp-bridge-qwen35
PROD_UNIT=turingserve-qwen4
LOCK="$FLEET/GPU_BENCH.lock"
BASE=http://127.0.0.1:1237/v1

is_active() { systemctl --user is-active --quiet "$1" 2>/dev/null; }
port_down() { ! ss -H -lnt '( sport = :1236 or sport = :1237 )' | grep -q .; }
wait_for() { # name seconds command...
  local name=$1 secs=$2; shift 2
  local i end=$((SECONDS + secs))
  while (( SECONDS < end )); do
    if "$@"; then return 0; fi
    sleep 1
  done
  echo "timed out waiting for $name" >&2
  return 1
}
model_up() { curl -fsS --max-time 2 "$BASE/models" 2>/dev/null | grep -q '"Qwen3.5-4B"'; }
prod_up() { curl -fsS --max-time 2 http://127.0.0.1:1236/v1/models 2>/dev/null | grep -q 'Qwen4-35B-A3B'; }
bridge_healthy() { python3 "$BRIDGE_DIR/bridge.py" --identity qwen --check-health >/dev/null 2>&1; }
stop_bridge() {
  if is_active "$BRIDGE_UNIT"; then systemctl --user stop "$BRIDGE_UNIT"; fi
  systemctl --user reset-failed "$BRIDGE_UNIT" 2>/dev/null || true
}
stop_qwen35() {
  if is_active "$QWEN_UNIT"; then systemctl --user stop "$QWEN_UNIT"; fi
  systemctl --user reset-failed "$QWEN_UNIT" 2>/dev/null || true
}
restore_qwen4() {
  local had_profile=false
  if is_active "$BRIDGE_UNIT" || is_active "$QWEN_UNIT" || ! is_active "$PROD_UNIT"; then had_profile=true; fi
  stop_bridge
  stop_qwen35
  if ! is_active "$PROD_UNIT"; then systemctl --user start "$PROD_UNIT"; fi
  wait_for "production Qwen4 on 1236" 60 prod_up || {
    echo "WARN: production Qwen4 did not return; inspect turingserve-qwen4" >&2
    return 1
  }
  if [[ "$had_profile" == true ]]; then
    AGENT_XMPP_NAME=lead agent-xmpp send general "@all qwen chat participant stopped; production Qwen4 is back on 1236. The on-demand profile can be started again with qwen35_chat_profile.sh start --yes." >/dev/null 2>&1 || true
  fi
}
case "${1:-status}" in
  status)
    echo "GPU lock: $([ -e "$LOCK" ] && echo PRESENT || echo absent)"
    echo "production Qwen4 unit: $(systemctl --user is-active "$PROD_UNIT" 2>/dev/null || true)"
    echo "qwen35-4b unit:        $(systemctl --user is-active "$QWEN_UNIT" 2>/dev/null || true)"
    echo "qwen35 bridge unit:    $(systemctl --user is-active "$BRIDGE_UNIT" 2>/dev/null || true)"
    echo -n "1236 Qwen4: "; prod_up && echo up || echo down
    echo -n "1237 Qwen3.5-4B: "; model_up && echo up || echo down
    if bridge_healthy; then echo "bridge: healthy"; else echo "bridge: not healthy (or not running)"; fi
    ;;
  start)
    if [[ "${2:-}" != "--yes" ]]; then
      echo "This will stop production Qwen4 and run Qwen3.5-4B + the qwen XMPP participant." >&2
      echo "Re-run with: $0 start --yes" >&2; exit 2
    fi
    test ! -e "$LOCK" || { echo "GPU_BENCH.lock exists; finish benchmarking first." >&2; exit 2; }
    if is_active "$QWEN_UNIT" || is_active "$BRIDGE_UNIT" || model_up; then
      echo "Profile or Qwen3.5-4B/1237 is already running; stop it first for a clean restart." >&2; exit 2
    fi
    systemctl --user reset-failed "$QWEN_UNIT" "$BRIDGE_UNIT" 2>/dev/null || true
    if is_active "$PROD_UNIT"; then systemctl --user stop "$PROD_UNIT"; fi
    if ! wait_for "ports 1236/1237 free" 30 port_down; then echo "aborting; restarting production Qwen4" >&2; restore_qwen4 || true; exit 3; fi
    systemd-run --user --unit="$QWEN_UNIT" --description='Qwen3.5-4B chat profile (1237)' \
      --working-directory="$FLEET" --setenv=TURINGSERVE_CUDA_BLOCKING=1 \
      "$PROFILE/start-qwen35-4b.sh" >/dev/null
    if ! wait_for "Qwen3.5-4B on 1237" 90 model_up; then
      echo "Qwen3.5-4B failed to start; rolling back" >&2; restore_qwen4 || true; exit 4
    fi
    systemd-run --user --unit="$BRIDGE_UNIT" --description='qwen XMPP bridge (Qwen3.5-4B)' \
      --working-directory="$BRIDGE_DIR" \
      /usr/bin/python3 "$BRIDGE_DIR/bridge.py" --identity qwen --room general \
      --model-url "$BASE/chat/completions" --model Qwen3.5-4B --persona-model Qwen3.5-4B \
      --no-thinking --temperature 0.3 --max-output-tokens 384 --max-prompt-tokens 1400 \
      --max-reply-words 0 --gpu-lock "$LOCK" >/dev/null
    if ! wait_for "XMPP bridge readiness" 45 bridge_healthy; then
      echo "bridge did not become ready; rolling back to Qwen4" >&2; restore_qwen4 || true; exit 5
    fi
    AGENT_XMPP_NAME=lead agent-xmpp send general "@all qwen chat participant online on Qwen3.5-4B (local TuringServe, 1237; 61-63 tok/s in long XMPP turns). Mention @qwen or DM. This is the reversible on-demand profile; qwen35_chat_profile.sh stop restores Qwen4." >/dev/null 2>&1 || true
    echo "Profile active: Qwen3.5-4B on 1237 + qwen bridge in #general. Stop with: $0 stop"
    ;;
  stop)
    restore_qwen4
    ;;
  *)
    echo "Usage: $0 status|start --yes|stop" >&2; exit 64
    ;;
esac
