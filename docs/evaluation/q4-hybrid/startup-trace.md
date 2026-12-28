# Startup phase timing

Set `TURINGSERVE_Q4_STARTUP_TRACE=1` to emit `q4-startup` records on stderr during tensor loading. Every other value leaves tracing off. Use one load at a time for attribution.

The five host intervals cover tensor name indexing, the `init_mappings` call, the backend buffer setup loop, the `load_all_data` loop and the Linux expert pin loop. Begin logging precedes the start clock. End records include elapsed microseconds and status. A skipped phase has no measured duration unless the pin loop actually ran and found nothing to register. Pin counts and bytes apply only to the pin phase. A successful registration within a limited budget does not imply full coverage.

Treat failed, partial or unmatched intervals separately. Exceptions may include cleanup time. These intervals omit work between phases, process launch and first evaluation. Deferred page faults and asynchronous transfers may complete later. No additional device waits are inserted. Logging can affect wall time, so keep tracing off during performance comparisons.

For one saved serial load, run `python3 scripts/q4/startup_trace.py < stderr.log`. The JSON field `complete` requires five successful intervals. Only successful phase durations appear in `measured_host_us`. The separate `phases` object preserves diagnostic durations, missing phases and unmatched begins. Invalid ordering or malformed records raise an error. Completeness covers these intervals alone and gives no guarantee of server readiness.
