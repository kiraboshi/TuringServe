# Qwen4 first visible text and response completion

Mode 2 finished all six archived 384-token comparisons sooner. First text
arrived later in three, including library code in both launch orders.
Neither adjacent pair passed the retrospective pressure checks. Keep the
default unchanged.

## Mode 2 minus stock in milliseconds

Positive values indicate longer durations with mode 2. The table uses
B1 minus A1 and B2 minus A2 regardless of launch order. Fireworks reviewed
the archive and the coordinator checked all 30 deltas against the
[comparison script](https://github.com/kiraboshi/TuringServe/blob/68b859ccdbba30c8ad1cc508e2f38d85883adb5a/scripts/q4/cross_latency.py)
by negating each reported saving.

| Order | Prompt | First text | Server prompt | Residual | Completion | Server decode |
|---|---|---:|---:|---:|---:|---:|
| AB | lighthouse | -3.785 | -3.799 | +0.014 | -455.04 | -451.16 |
| AB | cloud | -15.197 | -12.786 | -2.411 | -373.70 | -358.44 |
| AB | library | +2.716 | -1.654 | +4.370 | -305.24 | -307.94 |
| BA | lighthouse | -7.721 | -7.575 | -0.146 | -309.83 | -302.15 |
| BA | cloud | +7.635 | +8.838 | -1.203 | -198.06 | -205.70 |
| BA | library | +7.384 | +5.400 | +1.984 | -260.83 | -268.26 |

The residual equals client time to first visible text minus server prompt
time. In the AB library comparison, prompt time fell by 1.654 ms while
first text took 2.716 ms longer. The archive cannot explain the 4.370 ms
increase in the residual. The client and server measure different intervals.
Across the 12 requests, client completion differed from first text plus
server decode by up to 0.1191 ms.

All measured requests passed their pressure checks. B1 failed during
warmup and B2 required a second preflight. These fixed-order observations
cannot establish a first-text benefit or predict short-answer performance.

## What counts as first text

The [client](https://github.com/kiraboshi/TuringServe/blob/754046f47b7df3a8559394ec685609f8ca84e745/scripts/q4/repeat_decode.py#L35-L38)
starts its clock just before the POST. The
[stream reader](https://github.com/kiraboshi/TuringServe/blob/754046f47b7df3a8559394ec685609f8ca84e745/scripts/q4/cold_screen.py#L27-L62)
records the first nonempty `delta.content` string, including whitespace.
This measures parsed content. It cannot tell when a user saw a glyph.

A synthetic stream confirmed that role-only, progress-only, reasoning-only
and empty content events left the clock running. A single space stopped it.
All four archived launches disabled reasoning. For future comparisons,
use the same content rule at the writer and client. If reasoning is enabled,
track its first delta separately.

## Where the clocks start and stop

In the ordinary non-speculative path, the server starts its prompt clock
[when the slot starts processing](https://github.com/kiraboshi/TuringServe/blob/68b859ccdbba30c8ad1cc508e2f38d85883adb5a/tools/server/server-context.cpp#L4603).
It stops [after accepting the first sampled token](https://github.com/kiraboshi/TuringServe/blob/68b859ccdbba30c8ad1cc508e2f38d85883adb5a/tools/server/server-context.cpp#L5850-L5865).
Neither boundary measures delivery to the client.

[Partial responses](https://github.com/kiraboshi/TuringServe/blob/68b859ccdbba30c8ad1cc508e2f38d85883adb5a/tools/server/server-context.cpp#L2940-L2977)
enter a results queue that also carries progress events. The
[HTTP writer](https://github.com/kiraboshi/TuringServe/blob/68b859ccdbba30c8ad1cc508e2f38d85883adb5a/tools/server/server-http.cpp#L649-L671)
later writes serialized chunks. A nonempty chunk can contain metadata alone.

For a future diagnostic, correlate handler entry, task enqueue, dequeue,
slot start, first nonempty content queued and the first successful write
carrying a nonempty content string. Exclude progress, empty deltas and role-only
events. Use a monotonic clock and separate request and response indices.
Measure queue wait from enqueue to dequeue so parsing and tokenization
stay separate. Keep the client's first visible text measurement even when
server timestamps are available. The archived timings cannot reconstruct
these intervals.

## Startup before streamed requests

The four archived launches spent most of the logged startup interval
between the final unused-tensor warning and the output-layer offload
message. The table uses seconds from server log timestamps. The final
column runs from the CUDA buffer report to the first common initialization
message.

| Launch | Model load start to first idle | Warning to offload | Share of startup | Buffer to init |
|---|---:|---:|---:|---:|
| A1 | 14.012 | 10.786 | 77.0% | 2.554 |
| B1 | 25.339 | 22.011 | 86.9% | 2.657 |
| B2 | 15.650 | 12.579 | 80.4% | 2.407 |
| A2 | 11.770 | 8.794 | 74.7% | 2.293 |

The [loader source](https://github.com/kiraboshi/TuringServe/blob/754046f47b7df3a8559394ec685609f8ca84e745/src/llama-model.cpp#L1739-L1866)
places mapping initialization and buffer allocation within the dominant
interval. Loading tensor data and [registering pinned memory](https://github.com/kiraboshi/TuringServe/blob/754046f47b7df3a8559394ec685609f8ca84e745/src/llama-model.cpp#L1886-L2004)
occur later. The logs cannot separate those costs or establish page-cache
state. Measure each operation separately before selecting an optimization.
First idle is a server log marker. Process launch and client readiness
require independent timestamps.

### Reproducing startup settings

All four launch command lines used identical model flags, including
`--mmap`, `--no-repack` and CPU placement for expert weights. None
explicitly selected NUMA or memory locking. Each launch set
`TURINGSERVE_Q4_PIN_MB=12900` and registered 12,656 MiB. CUDA host
registration and operating system memory locking are separate operations.
The logs leave the effective prefetch policy and prior page residency unknown.

The [optional startup trace](https://github.com/kiraboshi/TuringServe/blob/0f1e7a1/docs/evaluation/q4-hybrid/startup-trace.md)
records five host intervals when `TURINGSERVE_Q4_STARTUP_TRACE=1`.
Keep it disabled for throughput comparisons. The archived launches predate
the trace, so the table above cannot attribute the gap to any single phase.

### Checking aggregate pin coverage

For the [40-layer active set](../../tools/signal-crawler/ops/upstream-triage-20261228.md#1839-utc--expert-formats-and-cuda-graph-replay),
the expected total is 80 × 98 + 24 × 110 + 16 × 136 = 12,656 MiB.
Compare both 120 registrations and 13,270,777,856 bytes with the trace.
A successful pin phase can still omit tensors when the budget runs out.

Of 48 archived launch logs, 47 report 120 tensors and 12,656 MiB under a
12,900 MiB budget. One lacks a summary. None contains the new startup
records. The legacy summaries report whole MiB and cannot verify exact
byte counts or individual tensor identities.

### What the first-content range measures

Across 12 measured requests the client first-content range was 594.808 to
680.766 ms. Both extremes came from mode 2, with different prompts (B2
position 1, 56 tokens and B1 position 3, 59 tokens). The 85.958 ms gap
splits arithmetically into 81.799 ms of reported server prompt time and
4.159 ms of residual. Across all 12 requests the residual, defined as
client first-content time minus server prompt time, varied by 4.596 ms.

These endpoints cannot estimate the effect of switching modes. The first
server result may have no content, and client receipt can overlap later
generation. The archive lacks a timestamp linking the first nonempty text
to its sampled token and subsequent delivery. Leave the residual unattributed.
