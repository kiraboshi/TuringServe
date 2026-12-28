# Ordinary single-slot trace

This diagnostic uses the same automatic expert cache, one checkpoint and 128/128 batch settings as mbA2 with LLAMA_Q4_TRACE=1 and verbosity 4. It has its own fresh process. Exclude its timings from the speed comparisons.

The [trace](trace.txt) contains only Q4TRACE lines in order. A single [item-17 warmup](warmup.jsonl) preceded one [item-34 lookup](results.jsonl) on the same 48-row table. Both requests disabled prompt reuse. The server reported no speculative decoding implementation. Launch task 0 was the warmup and task 10 the lookup. Initialization appeared after the warmup launch and before the first graph.

Each final_response summary closes a request. Cumulative target/decode counts were 9/4 and 18/8. Subtract consecutive summaries to obtain the second request's counts. Each request had five prompt chunks (128, 128, 128, 128, 58 tokens) followed by four one-token decode chunks. Server response timings reported 570 prompt and five predicted tokens for each. There were no draft calls, checkpoint loads, recomputations or nonzero return codes. The trace counts graph chunks. It does not establish a general conversion to logical decode steps, particularly for split batches or speculation.

## Offline validation

From the repository root, run the following with Python 3.10 or later against the diagnostic files introduced in aa5e09b.

    t=docs/evaluation/q4-hybrid/trace1
    python3 scripts/q4/validate_q4trace.py --selftest
    python3 scripts/q4/validate_q4trace.py --trace "$t/trace.txt" \
      --warmup "$t/warmup.jsonl" --results "$t/results.jsonl"

For the corresponding local server log, also pass `--log "$SERVER_LOG"` to check processing launches, slot IDs and reported prompt lengths where available. The published trace omits unrelated server output. Without that log the validator cannot independently establish the server slot configuration. Omitting timing files skips the comparison to client token counts. A valid trace checks chunk accounting only. Answer correctness requires a separate fixture check.
