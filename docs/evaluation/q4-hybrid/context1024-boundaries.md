# Qwen4 output-length checks with 1,024-token prompts

Both follow-ups on 29 December 2026 UTC stopped early. **Neither supports a throughput comparison.** The [completed 384-token comparison](context1024-0015.md) remains specific to its original workload.

The two follow-ups retained the prompts and planned PROJECT order of 0, 2, 2, 0. Each arm required a fresh process, a 56-token warmup with 16 generated tokens, then two uncached 1,024-token requests at the selected output length. Arm indices start at zero.

| Series | Output tokens per request | Arms completing requests | Stopped arm | I/O stall time | Window | I/O pressure | Memory pressure |
|---|---:|---|---:|---:|---:|---:|---:|
| 0024 | 128 | 0, 1 | 2 | 116.699 ms | 5.000066 s | 2.334% | 0.583% |
| 0029 | 768 | 0 | 1 | 104.111 ms | 5.000097 s | 2.082% | 0.187% |

The preflight check divides the change in the host pressure stall information (PSI) `some` counter by the measured interval. It requires I/O pressure below 2% and memory pressure below 1%. Both stopped arms exceeded the I/O limit after server startup and before any generation request. Process release was confirmed in each case. Neither stopped arm received a full cleanup attestation. No partial measurements were pooled or used to rank modes.

A later background check covered 36 fixed windows totaling 180.004 seconds. No window reached either limit. Peak I/O pressure was 0.297% and the time-weighted mean was 0.216%. The check began more than 15 minutes after the second failure. It cannot establish what happened during either startup or justify a retry.

The archived records lack simultaneous device and process I/O counters and finer pressure samples. The source, timing and duration of individual stalls remain unknown. The original limits and defaults remain unchanged.
