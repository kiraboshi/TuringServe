# Dense CUDA selection trace

Set `TURINGSERVE_Q4_DENSE_TRACE=1` before first graph evaluation. The process caches this opt-in. Leave it unset for performance measurements. Host allocation and stderr output can perturb timing. The recorder reserves space before capture and emits records after submission without waiting for device completion.

Group `q4-dense` lines by process and invocation. Each header gives the backend device and number of selection rows. Reject incomplete groups. The mode is `direct` for ordinary evaluation, `capture` for selection while recording a graph, and `replay` for a previously recorded graph with zero fresh selections. The invocation counter cannot identify a replay's source capture.

Each node index refers to the current backend graph order. The numeric weight type uses the build's ggml type enum. K and M are the first two weight dimensions and N is the second activation dimension. Direct `mmq` and `mmvq` labels identify the selected host branch. The `split_mmq` and `split_mmvq` wrapper labels do not establish per-device dispatch. Other ordinary dense paths, including early returns, use `other`. Routed expert slices and operations consumed by graph fusion have no selection rows.

Request, phase, microbatch, scheduler split and stable graph identity remain unknown. Never join on unknown values or infer prefill from N. These records alone cannot prove kernel completion, packed activation reuse, or speedup.

## Offline validation

Run `python3 scripts/q4/read_dense_trace.py < stderr.log` on raw stderr from one process, starting at invocation 1. The reader ignores unrelated lines and requires newline-terminated records without log prefixes. It accepts interleaved invocations, including out-of-order headers, and returns JSON in invocation order. Within each invocation, node indices must increase and the count must match the header. Replay has no fresh selections. Missing headers, malformed records and incomplete groups fail the entire read.

A complete final invocation cannot reveal whether later invocations were lost in their entirety. Keep process logs separate because the records have no process identifier.
