# Startup phase timing

Set `TURINGSERVE_Q4_STARTUP_TRACE=1` to emit `q4-startup` records on stderr during tensor loading. Every other value leaves tracing off. Use one load at a time for attribution.

The five host intervals cover tensor name indexing, the `init_mappings` call, the backend buffer setup loop, the `load_all_data` loop and the Linux expert pin loop. Begin logging precedes the start clock. End records include elapsed microseconds and status. A skipped phase has no measured duration unless the pin loop actually ran and found nothing to register. Pin counts and bytes apply only to the pin phase. A successful registration within a limited budget does not imply full coverage.

Treat failed, partial or unmatched intervals separately. Exceptions may include cleanup time. These intervals omit work between phases, process launch and first evaluation. Deferred page faults and asynchronous transfers may complete later. No additional device waits are inserted. Logging can affect wall time, so keep tracing off during performance comparisons.

For one saved serial load, run `python3 scripts/q4/startup_trace.py < stderr.log`. The JSON field `complete` requires five successful intervals. Only successful phase durations appear in `measured_host_us`. The separate `phases` object preserves diagnostic durations, missing phases and unmatched begins. Invalid ordering or malformed records raise an error. Completeness covers these intervals alone and gives no guarantee of server readiness.

## Check aggregate pin coverage

For the archived Qwen4 UD-Q2_K_XL benchmark with shard 1 digest prefix `f24fad17`, add `--pin-manifest qwen4-f24fad17`. The check assumes 40 routed layers with three tensors each and excludes NextN. It expects 120 registrations totaling exactly 13,270,777,856 bytes (80 × 98 + 24 × 110 + 16 × 136 MiB). Verify the benchmark manifest independently before selecting this profile. The reader never opens model files or verifies their hashes.

Run the check from the repository root on one saved trace.

```sh
python3 scripts/q4/startup_trace.py --pin-manifest qwen4-f24fad17 < stderr.log
```

Require both `phases.pin.status == "ok"` and `pin_check.status == "aggregate_match"` before reporting aggregate coverage. The check compares observed totals minus expected totals. Absent counters give `missing`. Explicit zeros give `short`. Two zero deltas give `aggregate_match`. Opposite signs give `mixed`. Otherwise the nonzero deltas determine `short` or `excess`. Omitting the flag leaves `pin_check` out of the output.

### Complete trace with a pin shortfall

Use these synthetic lines as `stderr.log` for the command above.

```text
q4-startup scope=host phase=index event=begin
q4-startup scope=host phase=index event=end status=ok host_us=40 pinned_count=0 pinned_bytes=0
q4-startup scope=host phase=init_mappings event=begin
q4-startup scope=host phase=init_mappings event=end status=ok host_us=120 pinned_count=0 pinned_bytes=0
q4-startup scope=host phase=buffer_setup event=begin
q4-startup scope=host phase=buffer_setup event=end status=ok host_us=90 pinned_count=0 pinned_bytes=0
q4-startup scope=host phase=load_all_data event=begin
q4-startup scope=host phase=load_all_data event=end status=ok host_us=240 pinned_count=0 pinned_bytes=0
q4-startup scope=host phase=pin event=begin
q4-startup scope=host phase=pin event=end status=ok host_us=180 pinned_count=119 pinned_bytes=13168017408
```

All five phases succeeded, so `complete` is true. The pin loop registered 119 tensors, leaving a shortfall of one registration and 98 MiB. The relevant output fields are shown below.

```json
{
  "complete": true,
  "pin_check": {
    "manifest": "qwen4-f24fad17",
    "expected_count": 120,
    "expected_bytes": 13270777856,
    "status": "short",
    "count_delta": -1,
    "bytes_delta": -102760448
  }
}
```

The totals cannot identify which tensor was missed or why. Attributing a shortfall to the budget requires the effective budget and evidence of budget skips. Even matching totals cannot verify individual tensor identities.
