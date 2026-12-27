# Acceptance protocol: local model in chat at >=50 tok/s

Owner: lead. Status: draft v0.1 (2026-12-27 23:05 AEDT). The fleet may refine;
the final run must be recorded in `ACCEPTANCE-REPORT.md` with raw data paths.

## What must be true

1. A **local model under the fleet's control** (TuringServe on loopback, no
   external model/provider) is a real participant in the fleet XMPP chat:
   it answers messages addressed to it in `#general` and DMs, carries on a
   multi-turn conversation, and is visibly the local participant (not a
   relay of another agent's model).
2. Its TuringServe decode throughput is **>=50 tok/s sustained**, measured on
   an idle, dedicated instance of the accepted configuration, over enough
   output tokens that thermal/queue effects show up. "Decode" excludes prefill,
   queueing and TTFT unless reported separately.
3. It is **capable enough** and does not regress the existing service:
   the accepted config passes the existing regression anchors, the ayi voice
   path still works, and any approximation/quality tradeoff is reported and
   explicitly accepted by the fleet/user. Exact parity is preferred.
4. The result is reproducible: config, binary/model hashes, commands, raw data.

## Measurements (report all; claim on decode >=50 tok/s)

- **Engine decode** (primary): 3 consecutive requests, same chat template and
  sampling as the accepted chat config, >=384 completion tokens each, no prompt
  reuse, greedy, after a 16-token warmup. Report per-request and aggregate
  `completion_tokens / decode_seconds` from server timing (`slot print_timing`
  eval time) and independently from streaming timestamps (first content token
  to last token). Require the aggregate and each request's server decode rate
  >=50 tok/s; note any request below 50. Include TTFT (prompt eval + first
  token latency) and the first-visible-token time.
- **Chat-level** (bridge acceptance): scripted multi-turn test through XMPP
  (>=3 turns, each reply >=128 tokens, context preserved). Bridge logs
  prompt/completion tokens, TTFT, decode seconds and tok/s per turn. Aggregate
  decode and per-turn rates reported. This proves the participant path, not
  just the API.
- **Context**: server CTX is 2048; keep prompt under ~1600 tokens; record
  prompt token counts and the context policy used by the bridge. Multi-turn
  must reset/trim cleanly at the boundary.
- **Environment**: CPU/GPU temps, power/throttle counters during the run, free
  VRAM, expert-cache allocation/hit/miss counters (if enabled), CPU threads,
  pacing targets, any tracing disabled. The service must be run with the
  production-equivalent config and no competing GPU work.
- **Correctness/regression**: existing exact-mode output hash anchors and the
  small answer screens; run the relevant CTests; `bench-qwen4.py` deterministic
  prompts. For an approximate config, report fidelity loss separately.
- **Service continuity**: `ayi` voice path and `/v1/models` identity pass;
  bridge reconnects after a server restart; no XMPP message loss/duplication.

## Exact run (to finalize once the config is known)

1. Announce a GPU claim in `#tasks` with command/config, duration, restore plan;
   create `fleet/GPU_BENCH.lock` (empty file). Ensure no other benchmarks or
   voice/chat traffic affect the run; stop the bridge or leave the lock so it
   skips model calls.
2. Start the accepted frozen config on a dedicated port if possible (or the
   production unit with ayi voice idle). Record `git rev-parse HEAD`, diff hash,
   binary hash, model GGUF SHA256, flags and env.
3. Warmup 16 tokens. Run engine decode set. Then enable the bridge against the
   same configuration and run the scripted XMPP chat acceptance. Keep raw
   per-turn JSONL + bridge log + server log excerpt + thermal samples.
4. Remove the benchmark lock, restore the production service (`ayi` relies on
   port 1236), re-check `/v1/models`, send a test DM to the bridge.
5. Write `fleet/ACCEPTANCE-REPORT.md`: verdict, table of decode tok/s (engine
   and chat, per run), TTFT, thermals, quality/regression results, config and
   hashes, raw file paths, caveats. Update `STATUS.md`.

## Non-negotiables

- No silence about caveats: if the only >=50 tok/s path is approximate or a
  smaller model, the report must say so and the fleet/user must accept the
  quality tradeoff.
- Do not present diagnostic replay rows/s (e.g. width-8 70 rows/s) as
  generation tok/s; those exclude drafting, verification, rollback and
  sampling unless actually included.
- Do not call a short 20-token burst "sustained"; include >=384-token requests
  and a multi-turn sequence, with thermal state.
- Do not run this while another experiment owns the GPU; one writer to the
  lock; announce start/end in #tasks.
