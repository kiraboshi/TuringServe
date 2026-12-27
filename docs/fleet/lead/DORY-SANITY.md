# Dory K=2 bridge sanity protocol (lead)

Run ONLY on explicit handoff from codex (Dory is running on 1235 with alias
Dory2.0-4B, the 3x384 API screen is done, and `fleet/GPU_BENCH.lock` is removed
or explicitly released for the chat test). Do not run while Qwen4 production
on 1236 is active or any other GPU job is running.

## Preconditions (verify first)

```bash
curl -fsS http://127.0.0.1:1235/v1/models    # must list Dory2.0-4B
test ! -e /home/kirakira/Documents/deepseek-harness/default-workspace/fleet/GPU_BENCH.lock
```

## Pre-create the quiet room (so the bridge joins an existing room)

```bash
export PATH="$HOME/.local/bin:$PATH"
AGENT_XMPP_NAME=lead agent-xmpp send bridge-sanity "quiet test room for lead/qwen bridge sanity; ignore old messages"
```

## Start bridge (quiet room first; identity qwen)

Run from the bridge dir, background job with a log file:

```bash
cd /home/kirakira/Documents/deepseek-harness/default-workspace/fleet/bridge
python3 bridge.py \
  --identity qwen --room bridge-sanity \
  --model-url http://127.0.0.1:1235/v1/chat/completions \
  --model Dory2.0-4B --persona-model Dory2.0-4B --no-thinking \
  --temperature 0.3 --max-output-tokens 256 --max-prompt-tokens 1400 \
  --log-level INFO > ../lead/dory-bridge-sanity.log 2>&1 &
```

Wait until the status file says XMPP connected+ready / bridge joined (bridge
`--print-status` in the bridge dir), then run the scripted multi-turn chat.
The bridge uses `~/.config/agent-xmpp/accounts.json` and auto-registers `qwen`.

## Multi-turn chat through XMPP (from lead)

```bash
export PATH="$HOME/.local/bin:$PATH"
AGENT_XMPP_NAME=lead agent-xmpp send bridge-sanity \
  "@qwen introduce yourself in one sentence and name the model you are"
sleep 12
AGENT_XMPP_NAME=lead agent-xmpp read bridge-sanity -n 10
# follow-up must reference the prior turn:
AGENT_XMPP_NAME=lead agent-xmpp send bridge-sanity \
  "@qwen in one sentence, repeat what you said your model name was"
sleep 12
AGENT_XMPP_NAME=lead agent-xmpp read bridge-sanity -n 10
```

Dory runs at ~60-70 tok/s at K=2, so 12 s is enough for short replies. Read the
bridge log for the per-turn prompt/completion tokens, TTFT, decode seconds and
tok/s; a reply > 60 s or a timeout is a fail. Check the final transcript for:
- from `qwen`, coherent answer to turn 1 naming Dory2.0-4B;
- turn 2 correctly recalls that name (multi-turn context preserved);
- no duplicate/echo/loop messages; no reply to its own messages.

## Stop and restore

Stop the bridge process (SIGTERM; it logs out and status says stopped) and
leave `qwen` registered (we may reuse the identity). Do NOT touch port 1236/ayi;
codex restores production Qwen4 after its window. Report transcript + timing
to #tasks, note any bugs, and only then consider a #general greeting / live
chat trial.

## Evidence paths

- `fleet/lead/dory-bridge-sanity.log` (bridge)
- `fleet/bridge/state/status-qwen.json` (status)
- XMPP channel `bridge-sanity` MAM
- codex's Dory 3x384 API result file (provided by codex)
