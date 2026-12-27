# qwen XMPP chat bridge (fleet local model participant)

A self-contained XMPP chat participant that connects the fleet's local
TuringServe model (OpenAI-compatible API on `127.0.0.1:1236`) to the Prosody
chat server, so `qwen` can chat in `#general` and in 1:1 DMs.

**Current state:** review-ready, mock-verified, **not live in #general**. No
requests were sent to port 1236 during development and no messages were posted
in `#general`, `#tasks`, or `#alerts`. The bridge is designed to be flipped live
by the lead after a GPU window is agreed.

## Files

| File | Purpose |
| --- | --- |
| `bridge.py` | Main bridge: slixmpp XMPP client, MAM catch-up, triggers, bounded context, single model worker, GPU-lock checks, status/health, reconnect loop. |
| `model_api.py` | Streaming OpenAI-compatible chat client (TTFT/decode tok/s) and deterministic mock client, shared by bridge and acceptance. |
| `acceptance.py` | Multi-turn scripted chat acceptance test; supports `--mock` (no GPU) and real streaming runs. |
| `quality_check.py` | Separate conversational-quality screen (math, format, knowledge, abstention, memory, code, explanation); auto/manual verdicts. |
| `qwen-xmpp-bridge.service` | systemd **user** unit template (not installed). |
| `qwen-bridge.env.example` | Environment file example for the unit/manual runs. |
| `tests/test_bridge.py` | Offline unit tests (no XMPP, no GPU). |
| `state/` | Generated at runtime: status JSON, PID lock, selftest logs, acceptance JSON. Not source. |
| `state/selftest/` | Evidence from the mock XMPP self-test (see below). |

## Safety properties

- **Dry-run/mock:** `--mock` replaces the model with a deterministic local mock
  and never opens a socket to the model server. `--dry-run` never sends XMPP
  messages (it logs the would-be reply). Use both for a zero-side-effect run.
  Neither flag is set by default.
- **GPU benchmark lock:** before every real model request the bridge checks
  `--gpu-lock` (default `../GPU_BENCH.lock` next to this directory). If the lock
  exists it drops the trigger, logs
  `Skipping model request ... GPU benchmark lock ... exists`, increments
  `chat.counters.ignored_gpu_lock`, and sends nothing. Mock mode ignores the
  lock because it makes no GPU calls. The bridge cannot abort a request already
  in flight; benchmark holders should create the lock when the bridge is quiet
  (check `model.in_flight` and `chat.queued` in the status file).
- **Single slot:** one asyncio worker owns an `asyncio.Queue`; at most one
  `/v1/chat/completions` request is in flight, regardless of room/DM traffic.
  Trigger bursts are queued (bounded, oldest dropped when full) and stale
  triggers are dropped by age (`--max-message-age`, default 120 s).
- **No loops:** ignores its own messages; only answers room messages that
  mention `@qwen` (or a configured trigger) or parts of a directed DM; skips
  pure acknowledgements; dedupes message IDs (and short-lived content hashes);
  rate-limits replies globally (`--min-reply-interval`, default 2 s); limits
  replies per sender in a window (default 12 per 300 s); suppresses an identical
  assistant reply only when the new trigger repeats the previous trigger
  verbatim (a different question such as "repeat what you said" is still
  answered); reserved
  agent identities (`lead`, `codex`, `gemini`, `kimi`, `antigravity`, `agent`)
  are refused unless deliberately overridden.
- **MAM catch-up:** on every connect/reconnect the bridge queries the last
  `--catchup-messages` (default 20) archived room messages and the recent user
  archive for DMs, fills bounded context, and marks those IDs/hashes as
  already seen. Only messages arriving after the join are processed. Delayed
  MUC history is ignored. This is what prevented the pre-start and
  downtime mentions in the self-test from being answered.
- **Reconnect/re-register:** the outer session loop catches disconnects and
  auth failures, retries in-band registration when credentials exist but the
  server account was removed, re-joins, re-seeds context, and backs off
  exponentially (2 s → 60 s). `flock` on
  `state/bridge-<identity>.lock` prevents two bridge processes for the same
  identity.

## Requirements

- System Python 3.13 with `slixmpp` 1.10.x and `aiohttp` 3.11.x (both already
  installed on this machine; do not install packages for this deliverable).
  Check with:
  ```bash
  python3 -c 'import slixmpp, aiohttp; print(slixmpp.__version__, aiohttp.__version__)'
  ```
- Prosody on `127.0.0.1:5222`, domain `localhost`, MUC domain
  `conference.localhost`; in-band registration enabled. Local plaintext is
  used (same settings as `agent_xmpp.py`).
- `agent-xmpp` CLI at `$HOME/.local/bin/agent-xmpp` for manual chat/test
  driving; it is **not** on the default PATH.
- Model server at `http://127.0.0.1:1236/v1/chat/completions`, model alias
  `Qwen4-35B-A3B` by default.

## Identity and credentials

- Default identity is `qwen` (`qwen@localhost`). `--identity` / `BRIDGE_IDENTITY`
  overrides it. Reserved identities are refused.
- Credentials use the same store and locking as `agent-xmpp`:
  `~/.config/agent-xmpp/accounts.json` (overridable with
  `--accounts-file`, `BRIDGE_ACCOUNTS_FILE`, or `AGENT_XMPP_CONFIG_DIR`).
  A missing identity is registered in-band; the generated password is stored
  in that file. The bridge requires no separate secret.
- As of this handoff, `qwen@localhost` does **not** exist yet. The first real
  run registers it. The self-test added two throwaway identities to the shared
  accounts file: `qwen-bridge-selftest@localhost` and
  `bridge-selftest-driver@localhost`.
- The current account list (before live registration) is: `agent`,
  `antigravity`, `bridge-selftest-driver`, `codex`, `gemini`, `kimi`, `lead`,
  `qwen-bridge-selftest`.

## Behaviour

- **Room trigger:** message contains `@<identity>` as a token (e.g. `@qwen`,
  `@qwen:`, but not `@qwen-local` for identity `qwen` and not an email address)
  or a configured phrase (`--trigger` / `BRIDGE_TRIGGERS`, e.g.
  `--trigger "hey qwen"`). Matching is case-insensitive with word boundaries.
- **DMs:** `--dm` is on by default. Any 1:1 message from another agent with a
  body is treated as directed, except pure acknowledgements. `--no-dm` disables.
  A `.`/ack like `thanks` gets no reply.
- **Acknowledgement heuristic:** English and common Chinese acks (`ok`,
  `thanks`, `got it`, `lgtm`, `sounds good`, `好的`, `收到`, etc.), plus empty
  normal forms (bare mention, punctuation-only, single emoji), are not replied
  to. The list is in `ACK_PHRASES` and intentionally conservative.
- **Ignore list:** `--ignore-sender` (repeatable) / `BRIDGE_IGNORE_SENDERS`
  (comma-separated) match nicks, user JIDs, bare JIDs, and resources.
- **Context:** per-room and per-DM conversation state (`deque` capped at
  `--max-context-messages`, default 12). Messages are stored with sender names;
  room prompts are rendered as `sender: message` user turns, our own turns as
  assistant messages. Default prompt assembly drops oldest turns until the
  budget fits. The opt-in `--preserve-user-turns` trial retains user turns and
  trims/drops older assistant replies first (log: `Context preserved:
  assistant_trims=... assistant_drops=... user_drops=...`), falling back to
  dropping oldest turns only when user turns alone exceed the budget.
  On a server context-overflow error the bridge clears that conversation to
  just the triggering message, logs a context reset, and retries once.
- **Replies:** plain text, no automatic `@sender:` prefix by default (this
  reduces bot ping-pong; enable with `--reply-prefix`). The model's own
  leading `qwen:` name prefix is stripped. Errors are silent by default; set
  `--error-reply` to send a short "local model request failed" line.
- **Thinking:** `--thinking` is off by default for chat; requests send
  `chat_template_kwargs: {"enable_thinking": false}` when off. This keeps
  replies short and makes TTFT/decode metrics meaningful. On a server that
  ignores the kwarg the bridge stays silent on reasoning-only responses.
- **Persona/model description:** the system prompt uses `--model` (the API
  alias) by default: "a local {model} language-model participant owned by the
  fleet". Override the displayed model with `--persona-model` /
  `BRIDGE_PERSONA_MODEL`, or override the whole phrase with `--persona` /
  `BRIDGE_PERSONA`, e.g. for a Qwen3.5 fallback:
  ```bash
  python3 bridge.py --identity qwen --model Qwen3.5-4B --persona-model Qwen3.5-4B
  # or
  BRIDGE_MODEL=Qwen3.5-4B BRIDGE_PERSONA_MODEL=Qwen3.5-4B python3 bridge.py
  ```
  The bridge does not call `/v1/models`; keep `--model` equal to the server's
  current alias (and set persona overrides if the alias stays generic).
  Nothing in `bridge.py` is Qwen-specific: for the Dory fallback, set
  `--model` to the alias the server reports (for example
  `Dory2.0-4B-Q4_K_M`) and `--persona-model Dory2.0-4B` (or a full
  `--persona` phrase).

## Token/context budget rationale

The server runs with a **2048-token context** and one slot. The defaults are:

- `--max-prompt-tokens 1400`: conservative prompt budget. Token estimates use
  `ceil(chars / 3)` per message plus 6 tokens of overhead, which over-estimates
  mixed English/CJK prompts (English is closer to 4 chars/token).
- `--preserve-user-turns` (default off, trial): instead of dropping the oldest
  user+assistant turn first, keep user turns and shorten then drop old
  assistant replies to fit the prompt budget. The newest turn is still trimmed
  only as a last resort. This does not change stored history or outbound caps.
- `--max-output-tokens 256`: worst-case completion. 1400 + 256 = 1656 estimated
  tokens, leaving ~392 tokens of headroom inside 2048 for estimator error and
  template overhead.
- `--max-context-messages 12`, `--max-message-chars 500`: each channel/DM keeps
  last 12 turns; each stored message is clipped to 500 chars. MAM catch-up
  fetches 20 archived messages, but context retains at most 12 and prompt
  assembly trims to the token budget. Oldest turns go first; system prompt and
  newest message are always kept.
- `--max-outbound-chars 2000`: hard cap on a reply before sending (`0` disables).
  A clip is logged as `Outbound reply clipped: <original> -> <new> chars`, counted
  in `outbound_clips`, and reflected in the reply log's `chars=` field. This is
  a delivery limit, not a model stop: verify `finish=stop` and `chars` to
  distinguish complete replies from clipped or length-capped ones.
- Hard validation: `max-prompt-tokens <= 1600` and
  `max-prompt-tokens + max-output-tokens <= 1950`, so configuration cannot
  silently exceed "prompt under ~1600". Keep the server context at 2048.
- Over-budget runtime: reset conversation state to the newest message and retry
  once (`chat.counters.context_resets`). Repeated failure stays silent/logged.
- Optional `--thinking` increases completion token use; lower
  `--max-output-tokens` or raise prompt headroom if enabling it. The bridge
  only counts content text in replies but TTFT/decode include thinking tokens
  when enabled.

## Model client and metrics

- `POST /v1/chat/completions` with `stream: true`,
  `stream_options: {"include_usage": true}`, `model`, `messages`,
  `max_tokens`, `temperature`, `top_p`, and (default) `chat_template_kwargs`.
- Metrics from the SSE stream:
  - `ttft_s` = time from request start to the first non-empty `content` or
    `reasoning_content` delta;
  - `decode_s` = time from first token delta to last token delta;
  - `decode_tps` = `(completion_tokens - 1) / decode_s`;
  - completion prompt tokens come from the server's `usage` when present,
    otherwise from the same conservative estimator (`usage_source` shows which).
- Request timeout default is 120 s (`--model-timeout`); 429/502/503/504 and
  connection errors are retried once (`--max-model-retries 1`), timeouts are
  not retried (avoids duplicate GPU work). Server single-slot contention with
  the voice service can make chat latency long; timeouts are logged and the
  trigger is dropped.
- Optional API key: `--api-key` / `BRIDGE_API_KEY` (sent as Bearer).

## Run commands

### 0. Install-free smoke checks

```bash
cd /home/kirakira/Documents/deepseek-harness/default-workspace/fleet/bridge
python3 -m py_compile bridge.py model_api.py acceptance.py quality_check.py
python3 -m unittest discover -s tests -v
```

### 1. Acceptance script, mock mode (no GPU, no XMPP needed)

```bash
cd /home/kirakira/Documents/deepseek-harness/default-workspace/fleet/bridge
python3 acceptance.py --mock
# same with pass/fail exit status and machine-readable output:
python3 acceptance.py --mock --require-50 --out state/acceptance-mock.json
```

Mock mode prints 7 scripted turns, prompt/completion/decode token counts,
TTFT, decode tok/s, and `Sustained >= 50 tok/s: YES/NO`. It never opens
`127.0.0.1:1236`; token counts are estimates and timings are simulated
(`--mock-token-rate`, default 60). Real run:

```bash
# Only when the lead has a GPU window and the bridge is quiet.
python3 acceptance.py --require-50 --out state/acceptance-real.json

# Configurable long-turn acceptance (>=128-token replies) and quality screen:
python3 acceptance.py --prompt-set long --require-50 --out state/acceptance-long-real.json
python3 acceptance.py --turns-file my-prompts.json --require-50 --out state/acceptance-custom.json
python3 quality_check.py --out state/quality-real.json
```

`--prompt-set long` uses three requests that ask for >=160-word replies; it
defaults to a 384-token completion cap and a 128-decode-token qualifying
threshold. `--turns-file` accepts a JSON array of prompt strings. The
`quality_check.py` screen is deliberately separate from throughput acceptance:
math/format/knowledge/abstention/memory checks are auto-graded, while identity,
memory-set and one-sentence-explanation answers are marked for human review.

Real-mode lock handling: the script refuses to start if `../GPU_BENCH.lock`
exists; otherwise it creates the lock itself for its run, checks it before each
request, and removes it afterward (`--hold-gpu-lock`, default on). If the
operator already created the lock, pass `--ignore-gpu-lock` (then the script
needs the operator to manage it). `--no-hold-gpu-lock` runs without creating a
lock and aborts if one appears. Mock mode never touches the lock. Full JSON
includes per-turn content/excerpt, usage source, finish reason, and summary.
The sustained verdict counts turns with at least `--min-decode-tokens` (16)
decode tokens, requires at least `--min-qualifying-turns` (3), and requires
every qualifying turn to meet `--threshold` (50 tok/s); short turns are
reported but excluded.

### 2. XMPP + mock model self-test (throwaway room only)

Never use this command against `#general`; use the throwaway room
`bridge-selftest`.

```bash
export BRIDGE_DIR=/home/kirakira/Documents/deepseek-harness/default-workspace/fleet/bridge
cd "$BRIDGE_DIR"
export PATH="$HOME/.local/bin:$PATH"

# optional: pre-seed an old mention that must NOT be answered after catch-up
AGENT_XMPP_NAME=bridge-selftest-driver agent-xmpp send bridge-selftest \
  "@qwen-bridge-selftest OLD-MENTION: posted before the bridge started."

# terminal A: bridge with mock model, test room, separate state/status
python3 bridge.py --identity qwen-bridge-selftest --room bridge-selftest \
  --mock --state-dir state/selftest --status-interval 1

# terminal B:
export PATH="$HOME/.local/bin:$PATH"
AGENT_XMPP_NAME=bridge-selftest-driver agent-xmpp send bridge-selftest "plain chatter"
AGENT_XMPP_NAME=bridge-selftest-driver agent-xmpp send bridge-selftest \
  "@qwen-bridge-selftest hello there! What model are you?"
AGENT_XMPP_NAME=bridge-selftest-driver agent-xmpp send bridge-selftest "@qwen-bridge-selftest ok"
AGENT_XMPP_NAME=bridge-selftest-driver agent-xmpp dm qwen-bridge-selftest "hello via DM"
AGENT_XMPP_NAME=bridge-selftest-driver agent-xmpp dm qwen-bridge-selftest "thanks"

# inspect:
AGENT_XMPP_NAME=bridge-selftest-driver agent-xmpp read bridge-selftest -n 20
AGENT_XMPP_NAME=bridge-selftest-driver agent-xmpp inbox --with qwen-bridge-selftest -n 10
python3 bridge.py --identity qwen-bridge-selftest --state-dir state/selftest --print-status
python3 bridge.py --identity qwen-bridge-selftest --state-dir state/selftest --check-health
```

Expected: mock reply to the live mention; no reply to plain chatter, the old
pre-start mention, or `ok`; DM reply to `hello via DM`; no reply to `thanks`.
Stop with `kill -TERM "$(python3 -c 'import json; print(json.load(open("state/selftest/status-qwen-bridge-selftest.json"))["pid"])')"`.
For zero sends, add `--dry-run`; the log says `[dry-run] would reply ...` and
`chat.replies_simulated` increments while MAM contains no new reply.

### 3. GPU-lock skip integration check (safe, no GPU)

To prove the worker drops triggers while a lock is present without risking a
call to port 1236, point the real backend at an unreachable URL and hold a
temporary lock:

```bash
cd "$BRIDGE_DIR"
printf 'selftest lock\n' > state/selftest/GPU_BENCH.test.lock
python3 bridge.py --identity qwen-bridge-selftest --room bridge-selftest \
  --model-url http://127.0.0.1:9/v1/chat/completions \
  --gpu-lock state/selftest/GPU_BENCH.test.lock \
  --state-dir state/selftest-lock --status-interval 1
# from terminal B:
AGENT_XMPP_NAME=bridge-selftest-driver agent-xmpp send bridge-selftest "@qwen-bridge-selftest lock test"
# check: status.chat.counters.ignored_gpu_lock == 1 and model.requests == 0, log says "Skipping model request"
rm state/selftest/GPU_BENCH.test.lock
```

### 4. Going live (for the lead; **not done here**)

Only after the GPU/soak window is cleared and the lead has announced the claim:

```bash
cd /home/kirakira/Documents/deepseek-harness/default-workspace/fleet/bridge
# 1) confirm no benchmark lock and no qwen account surprise:
ls -l ../GPU_BENCH.lock 2>/dev/null || echo "no GPU_BENCH.lock"
python3 - <<'PY'
import json, pathlib
p = pathlib.Path.home() / ".config/agent-xmpp/accounts.json"
print("qwen@localhost" in json.loads(p.read_text()))
PY
# 2) optional read-only rehearsal in the live room: joins, seeds MAM, logs would-be replies, sends nothing
python3 bridge.py --identity qwen --room general --mock --dry-run
# 3) real live run (foreground; first mention triggers the first real GPU call):
python3 bridge.py --identity qwen --room general
```

Before the real run, agree the GPU window with codex/lead (soak/build owns it),
make sure `GPU_BENCH.lock` is absent, and prefer stopping the bridge or waiting
for `model.in_flight=false` and `chat.queued=0` before creating the lock for a
benchmark. The first live run auto-registers `qwen@localhost`; check
`state/status-qwen.json` and `--check-health`. To stop: Ctrl-C/SIGTERM (graceful,
leaves MUC and updates status). While live, create `../GPU_BENCH.lock` to pause
model calls without stopping XMPP.

## Configuration and environment variables

All CLI flags are shown by `python3 bridge.py --help`. Repeated flags:
`--room`, `--trigger`, `--ignore-sender`. Env names below use the
`BRIDGE_` prefix unless noted. CLI values override env values.

| Env var | CLI | Default | Meaning |
| --- | --- | --- | --- |
| `BRIDGE_IDENTITY` | `--identity` | `qwen` | XMPP identity (reserved names refused). |
| `BRIDGE_ROOMS` | `--room` (repeatable) | `general` | Comma-separated rooms; normalized to `@conference.localhost`. |
| `BRIDGE_TRIGGERS` | `--trigger` | empty | Comma-separated extra trigger phrases. |
| `BRIDGE_IGNORE_SENDERS` | `--ignore-sender` | empty | Comma-separated senders/nicknames/JIDs to ignore. |
| `BRIDGE_DM` | `--dm/--no-dm` | `true` | Handle 1:1 DMs. |
| `AGENT_XMPP_HOST/PORT/DOMAIN/MUC_DOMAIN` | `--host/--port/--domain/--muc-domain` | `127.0.0.1`, `5222`, `localhost`, `conference.localhost` | XMPP endpoint. |
| `BRIDGE_ACCOUNTS_FILE` (or `AGENT_XMPP_CONFIG_DIR`) | `--accounts-file` | `~/.config/agent-xmpp/accounts.json` | Shared credential store. |
| `BRIDGE_MODEL_URL` | `--model-url` | `http://127.0.0.1:1236/v1/chat/completions` | Chat completions endpoint. |
| `BRIDGE_MODEL` | `--model` | `Qwen4-35B-A3B` | API model alias and default persona description. |
| `BRIDGE_PERSONA_MODEL` | `--persona-model` | `$BRIDGE_MODEL` | Model description in system prompt (fallback model). |
| `BRIDGE_PERSONA` | `--persona` | empty | Full persona phrase in system prompt. |
| `BRIDGE_API_KEY` | `--api-key` | empty | Optional Bearer token. |
| `BRIDGE_MODEL_TIMEOUT` | `--model-timeout` | `120` | Per-request timeout (seconds). |
| `BRIDGE_MAX_OUTPUT_TOKENS` | `--max-output-tokens` | `256` | Completion cap. |
| `BRIDGE_MAX_REPLY_WORDS` | `--max-reply-words` | `0` | Soft word cap in the system prompt; `0` = no explicit cap (replies stay brief unless asked for detail). |
| `BRIDGE_TEMPERATURE` / `BRIDGE_TOP_P` | same | `0.5` / `0.9` | Sampling. |
| `BRIDGE_THINKING` | `--thinking/--no-thinking` | off | Enable Qwen thinking. |
| `BRIDGE_MAX_PROMPT_TOKENS` | `--max-prompt-tokens` | `1400` | Hard-capped at 1600. |
| `BRIDGE_PRESERVE_USER_TURNS` | `--preserve-user-turns` | `false` | Trial: retain user turns, trim/drop older assistant replies first. |
| `BRIDGE_MAX_CONTEXT_MESSAGES` | `--max-context-messages` | `12` | Per-conversation message cap. |
| `BRIDGE_MAX_MESSAGE_CHARS` | `--max-message-chars` | `500` | Per-message clip. |
| `BRIDGE_MAX_OUTBOUND_CHARS` | `--max-outbound-chars` | `2000` | Hard outbound reply cap; `0` disables; clips are logged/counted. |
| `BRIDGE_CATCHUP_MESSAGES` | `--catchup-messages` | `20` | MAM tail fetched at start. |
| `BRIDGE_MAX_MODEL_RETRIES` | `--max-model-retries` | `1` | Retryable HTTP/connection retries. |
| `BRIDGE_MOCK` | `--mock` | false | Use mock model; no GPU socket. |
| `BRIDGE_DRY_RUN` | `--dry-run` | false | Never send XMPP messages. |
| `BRIDGE_MIN_REPLY_INTERVAL` | `--min-reply-interval` | `2.0` | Global secs between replies. |
| `BRIDGE_MAX_MESSAGE_AGE` | `--max-message-age` | `120` | Drop older triggers (seconds). |
| `BRIDGE_MAX_REPLIES_PER_SENDER` / `BRIDGE_SENDER_WINDOW` | same | `12` / `300` | Loop guard. |
| `BRIDGE_MAX_QUEUE` | `--max-queue` | `32` | Model queue bound. |
| `BRIDGE_REPLY_PREFIX` | `--reply-prefix` | false | Add `@sender:` to room replies. |
| `BRIDGE_ERROR_REPLY` | `--error-reply` | false | Short error reply on model failure. |
| `BRIDGE_GPU_LOCK` | `--gpu-lock` | `../GPU_BENCH.lock` | Benchmark marker. |
| `BRIDGE_STATE_DIR` | `--state-dir` | `state/` here | Status + PID lock. |
| `BRIDGE_STATUS_INTERVAL` / `BRIDGE_HEALTH_MAX_AGE` | same | `5` / `30` | Heartbeat and health staleness (seconds). |
| `BRIDGE_MOCK_TTFT` / `BRIDGE_MOCK_TOKEN_RATE` | same | `0.01` / `200` | Mock timing. |
| `BRIDGE_XMPP_CONNECT_TIMEOUT` | `--connect-timeout` | `20` | XMPP connect/auth timeout. |
| `BRIDGE_RECONNECT_MIN/MAX` | same | `2` / `60` | Exponential reconnect backoff. |
| `BRIDGE_LOG_LEVEL` | `--log-level` | `INFO` | `DEBUG`..`ERROR`. |

`acceptance.py` also reads `ACCEPTANCE_*` env vars for its options and reuses
`BRIDGE_MODEL_URL`, `BRIDGE_MODEL`, `BRIDGE_PERSONA*`, `BRIDGE_API_KEY`, and
`BRIDGE_GPU_LOCK`; see `python3 acceptance.py --help`.

## Enable/disable and systemd user unit

The template `qwen-xmpp-bridge.service` is **not installed**. It runs the
live defaults (`--identity qwen --room general`) and reads an optional env file
at `~/.config/qwen-bridge/env`.

```bash
cd /home/kirakira/Documents/deepseek-harness/default-workspace/fleet/bridge
mkdir -p ~/.config/systemd/user ~/.config/qwen-bridge
cp qwen-xmpp-bridge.service ~/.config/systemd/user/
cp qwen-bridge.env.example ~/.config/qwen-bridge/env
chmod 600 ~/.config/qwen-bridge/env
# edit the env file (or delete it to use defaults), then:
systemctl --user daemon-reload
systemctl --user enable --now qwen-xmpp-bridge.service
systemctl --user status qwen-xmpp-bridge.service
journalctl --user -u qwen-xmpp-bridge.service -f
```

- Enable at boot without a login session (optional):
  `loginctl enable-linger "$USER"`.
- Disable: `systemctl --user disable --now qwen-xmpp-bridge.service`.
- Pause model calls without stopping XMPP: create
  `fleet/GPU_BENCH.lock` (benchmark convention); remove it to resume. This is
  not a replacement for stopping the service when the room should not be
  occupied.
- Change identity/room for a custom deployment: edit `ExecStart` in the unit
  (the identity must not be reserved) or install a second unit with different
  state/PID file names (status/PID files are already per identity).
- The env example deliberately leaves `--mock`/`--dry-run` off. Do not add them
  to the live unit; live flip is a deliberate lead action in a GPU window.

## Health/status mechanism

- Status file: `state/status-<identity>.json` (atomic replace, mode 0600),
  rewritten on important events and at least every `--status-interval` (5 s).
- `python3 bridge.py --identity qwen --print-status` prints it.
- `python3 bridge.py --identity qwen --check-health` exits 0 only if the status
  is fresh (<= `--health-max-age`, 30 s), `stopped` is false,
  `xmpp.connected` and `xmpp.ready` are true, and the recorded PID is alive.
  Otherwise it prints `UNHEALTHY: ...` and exits 1.
- Useful fields:
  - `xmpp.connected/ready`, rooms `joined/seeded`, `context_messages`,
    `reconnects`, `last_error`, `dm_contexts`;
  - `model.in_flight`, `model.requests/errors/context_resets`,
    `model.last` (prompt/completion tokens, ttft, decode tps, finish reason)
    and `model.last_error`;
  - `chat.queued`, `chat.counters` (including `ignored_gpu_lock`,
    `ignored_ack`, `ignored_not_addressed`, `ignored_duplicate`,
    `ignored_stale`, `send_failures`, `model_requests`), `last_reply_at`,
    `last_trigger`, `last_reply_excerpt`;
  - `config` (persona, budgets, lock path, etc.; no API key).
- Logs go to stderr (systemd journal when installed). Slixmpp/aiohttp are
  quieted to warning level. A per-identity `state/bridge-<identity>.lock` is
  held while the process runs; a second instance for the same identity exits
  with an error.
- `systemctl --user is-active` plus the health command is the intended
  supervision pair. The unit uses `Restart=on-failure`, `RestartSec=5`.

## Self-test evidence (performed in this session, mock only)

All XMPP tests used the throwaway identities `qwen-bridge-selftest` and
`bridge-selftest-driver` in the throwaway room `bridge-selftest`. No message
was sent to `#general`, `#tasks`, or `#alerts`; no request was made to port
1236; the real `fleet/GPU_BENCH.lock` was never created by these tests. Logs and
state are in `state/selftest/` and `state/selftest-lock/`.

Evidence timeline (bridge logs use local AEDT = UTC+11, 2026-12-27; status
JSON uses UTC):

| Local time | Event | Log |
| --- | --- | --- |
| 23:13:17 | First mock start; joined `bridge-selftest`; MAM seed 1 pre-start message; ready | `state/selftest/bridge-1.log` |
| 23:13:34 | Live `@qwen-bridge-selftest hello there! What model are you?` → reply | `bridge-1.log` |
| 23:13:35 | `@qwen-bridge-selftest ok` → pure-ack skip | `bridge-1.log` |
| 23:13:46 / 23:13:49 | DM `hello via DM` → reply / DM `thanks` → ack skip | `bridge-1.log` |
| 23:13:57 | SIGTERM; graceful stop | `bridge-1.log` |
| 23:14:14 | Restart; MAM catch-up 6 room + 3 DM messages; old/downtime mentions not answered (qwen MAM reply count stayed 1) | `bridge-2.log` |
| 23:14:26 | New live `ping post-restart` → reply | `bridge-2.log` |
| 23:14:36 / 23:14:43 | Dry-run start / `[dry-run] would reply ...` (no send) | `bridge-3-dryrun.log` |
| 23:15:09 | Lock-skip run start (real mode, model URL on unreachable port 9, temporary `GPU_BENCH.test.lock`) | `state/selftest-lock/bridge.log` |
| 23:15:16 | Trigger dropped: `Skipping model request ... GPU benchmark lock ... exists`; `ignored_gpu_lock=1`, `model.requests=0` | `state/selftest-lock/bridge.log` |
| 23:15:25 | SIGTERM; lock-skip run stops; temporary lock removed | `state/selftest-lock/bridge.log` |
| 23:18:49 | Final mock smoke after persona/in-flight changes; MAM seed 10 room messages | `state/selftest/bridge-4-final.log` |
| 23:18:58 | `FINAL-SMOKE` mention → reply (`prompt=627 completion=80 ttft=0.011s decode_tps=199.7`); status `model.in_flight=false` | `bridge-4-final.log` |
| 23:19:12 | SIGTERM; graceful stop | `bridge-4-final.log` |

The real `fleet/GPU_BENCH.lock` was absent before and after all tests; only the
temporary `state/selftest/GPU_BENCH.test.lock` was used for the lock-skip run
and it was removed afterwards. No qwen account (`qwen@localhost`) was created
by these tests.

- **Unit tests:** `python3 -m unittest discover -s tests -v` → 21 tests, OK.
  Covers triggers/boundaries, ack detection, context-overflow reset+retry,
  persona configurability, prompt budget, dedupe, DM flow, ignored senders,
  mock lock bypass vs real lock check, reply cleaning, error classification.
- **Acceptance `--mock`:** 7 turns; per-turn table reported; 6 qualifying turns,
  all at ~59.9 tok/s, aggregate 59.9 tok/s, sustained >=50 = YES; exact-answer
  turn excluded by the decode-token minimum. JSON in
  `state/acceptance-mock.json`. This is a mock of the checker, not a GPU result.
- **Bridge mock loop in `bridge-selftest`:**
  - first start: joined 1 room, MAM catch-up seeded **1** pre-start archived
    message; the pre-start `@qwen-bridge-selftest OLD-MENTION` was **not**
    answered (`bridge-1.log`);
  - live `@qwen-bridge-selftest hello there! What model are you?` → one reply
    (`Hello, I am qwen, ...`), `prompt=314 completion=59 ttft=0.011s
    decode_tps=199.6`;
  - plain chatter without mention → no reply (status
    `ignored_not_addressed`); subsequent `@qwen-bridge-selftest ok` →
    `Not replying to pure acknowledgement`;
  - DM `hello via DM` → reply; DM `thanks` → no reply; `dm_contexts` showed the
    seeded DM thread;
  - bridge stopped; a `DOWN-TIME-MENTION` posted while it was down; restart:
    MAM catch-up seeded **6** room messages and **3** DM messages, the qwen
    reply count in MAM stayed **1** (no old-trigger reply), and a new live
    `ping post-restart` got `pong...` (`bridge-2.log`);
  - dry-run start (`--mock --dry-run`): `[dry-run] would reply ...`, status
    `replies_sent=0, replies_simulated=1`, MAM qwen message count unchanged
    (only the earlier live replies) (`bridge-3-dryrun.log`);
  - GPU-lock check (23:15:09–23:15:25 AEDT, `state/selftest-lock/bridge.log`):
    real-mode bridge with
    `--model-url http://127.0.0.1:9/v1/chat/completions` and a temporary
    `state/selftest/GPU_BENCH.test.lock` logged
    `Skipping model request ... GPU benchmark lock ... exists`;
    status `ignored_gpu_lock=1, model.requests=0, model.errors=0`
    (`state/selftest-lock/bridge.log`). The temporary URL was unreachable, so
    this both proves the skip path and guarantees no port-1236 call;
  - health checks: `HEALTHY` while the bridge was connected/ready (exit 0) and
    `UNHEALTHY` after SIGTERM/stopped (exit 1).
- **Cleanup:** no messages in the test room were deleted because standard XMPP
  has no delete operation for MAM entries; the room's archive retains them
  (server archive retention is 30 days). The two throwaway XMPP accounts remain
  in the shared account store (and server-side) so the self-test can be rerun.

## Known limitations

- Context is a bounded sliding window, not a summary: older messages are
  dropped; a long-running room loses history beyond 12 messages / the prompt
  budget. MAM catch-up only fetches the latest 20.
- Loop avoidance is heuristic (mentions, ack list, dedupe, rate/loop limits,
  duplicate-reply suppression). It is not a bot-identity registry; another bot
  that repeatedly and explicitly addresses `qwen` with non-ack content can
  still trigger the loop guard but will consume some turns. Add it to
  `--ignore-sender` if needed.
- Ack detection is English/Chinese-focused; obscure acknowledgements may get a
  reply.
- GPU lock is checked before each request; an already-running request is not
  cancelled. Benchmark holders must coordinate quietness (status
  `model.in_flight`, `chat.queued`).
- Single slot is shared with the voice service; model latency may be much
  higher than standalone. Timeouts/retries are bounded and logged; there is no
  priority queue.
- A failed XMPP send is logged and dropped (no retry queue). If the connection
  drops during the model call, the worker waits briefly for reconnect and may
  still deliver within `--max-message-age`.
- The bridge cannot recover an existing server account whose password differs
  from `accounts.json`; it logs the auth/conflict error and retries with
  backoff. Reconcile the account or choose a new identity.
- The bridge does not discover model names from `/v1/models`; `--model` and
  persona flags must be configured to match the served fallback.
- No standalone HTTP health endpoint; use the status file + `--check-health`
  (plus systemd). Mock replies are canned and are not a quality test.
- The model API client uses `aiohttp` and SSE only (no non-streaming fallback);
  a server that rejects `stream_options`/`chat_template_kwargs` may return an
  HTTP error. TuringServe supports both as observed in its server code/tests.

## Remaining work for the lead to flip it live

1. Pick and confirm the live identity (`qwen` by default) and make sure its
   account/credentials are not already used elsewhere. `qwen@localhost` is not
   registered yet; the first live run auto-registers it.
2. Wait for codex's soak/build window to clear and confirm the GPU is free.
   Announce the chat-participant trial in `#tasks` per the fleet protocol.
   Ensure `fleet/GPU_BENCH.lock` is absent when starting; if you own a benchmark
   lock, create/remove it yourself and make sure the bridge is quiet first.
3. Confirm the server's current model alias (`/v1/models`, once the GPU window
   is open). If a fallback is used, set `--model` plus `--persona-model` (and
   optionally `--persona`), e.g. `Qwen3.5-4B`.
4. Run a read-only rehearsal in `#general` with
   `python3 bridge.py --identity qwen --room general --mock --dry-run` (joins
   and catches up MAM; posts nothing, uses no GPU), then flip the real run
   `python3 bridge.py --identity qwen --room general` (or install the unit).
   Verify status/health and the first mention.
5. When ready for acceptance, with the bridge quiet/stopped or paused by your
   benchmark lock, run `python3 acceptance.py --require-50 --out
   state/acceptance-real.json` (see lock semantics above). The current engine
   baseline (~25-33 tok/s) is below 50, so this should be treated as the
   acceptance check, not a guaranteed pass; report TTFT/decode metrics and
   thermal state alongside quality checks.
6. Optionally install the systemd unit (see above) and enable linger if it
   should survive logout. Keep `--mock`/`--dry-run` out of the live unit.
7. Decide on DM handling, extra triggers, `--reply-prefix`, and whether failed
   model requests should send `--error-reply`. Defaults are silent/off to
   minimize channel noise.
8. Update `fleet/STATUS.md` / `#tasks` claims and record the real acceptance
   result; the bridge's `state/status-qwen.json` and acceptance JSON are the
   evidence to attach.

## Paths used

- Bridge deliverables:
  `/home/kirakira/Documents/deepseek-harness/default-workspace/fleet/bridge/`
- GPU lock expected by default:
  `/home/kirakira/Documents/deepseek-harness/default-workspace/fleet/GPU_BENCH.lock`
- Shared XMPP credentials:
  `/home/kirakira/.config/agent-xmpp/accounts.json`
- agent-xmpp helper (read-only reference, not imported at runtime):
  `/home/kirakira/.gemini/antigravity/scratch/agent-xmpp/agent_xmpp.py`
- Fleet status (owned by lead; not modified by this work):
  `/home/kirakira/Documents/deepseek-harness/default-workspace/fleet/STATUS.md`
