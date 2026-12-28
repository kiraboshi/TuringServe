# Dense CUDA selection trace

Set `TURINGSERVE_Q4_DENSE_TRACE=1` before first graph evaluation. The process caches this opt-in. Leave it unset for performance measurements. Host allocation and stderr output can perturb timing. The recorder reserves space before capture and emits records after submission without waiting for device completion.

Group `q4-dense` lines by process and invocation. Each header gives the backend device and number of selection rows. Reject incomplete groups. The mode is `direct` for ordinary evaluation, `capture` for selection while recording a graph, and `replay` for a previously recorded graph with zero fresh selections. The invocation counter cannot identify a replay's source capture.

Each node index refers to the current backend graph order. The numeric weight type uses the build's ggml type enum. K and M are the first two weight dimensions and N is the second activation dimension. Direct `mmq` and `mmvq` labels identify the selected host branch. The `split_mmq` and `split_mmvq` wrapper labels do not establish per-device dispatch. Other ordinary dense paths, including early returns, use `other`. Routed expert slices and operations consumed by graph fusion have no selection rows.

Stable graph identity remains unknown. Scheduler and server metadata depend on the submission path. Never join on unknown values or infer prefill from N. These records alone cannot prove kernel completion, packed activation reuse, or speedup.

## Offline validation

Run `python3 scripts/q4/read_dense_trace.py < stderr.log` on raw stderr from one process, starting at invocation 1. The reader ignores unrelated lines and requires newline-terminated records without log prefixes. It accepts interleaved invocations, including out-of-order headers, and returns JSON in invocation order. Within each invocation, node indices must increase and the count must match the header. Replay has no fresh selections. Missing headers, malformed records and incomplete groups fail the entire read.

A complete final invocation cannot reveal whether later invocations were lost in their entirety. Keep process logs separate because the records have no process identifier.

## Server row provenance

Set `TURINGSERVE_Q4_ROW_TRACE=1` before the first server batch to enable a separate diagnostic on the target decode path. It defaults off. The server tags appended rows with its numeric task ID and phase (`prefill`, `decode` or speculative `verify`). Each retry slices the original labels again. The allocator uses the same indices as the actual microbatch and keeps a single label only if every row agrees on both fields. Mixed or missing provenance produces two `unknown` fields.

Each traced host call starts with a `q4-row` begin record and a process-local submission ID. Each retry gets a new ID. Microbatch records use that ID and a zero-based index assigned immediately before processing. A normal return emits `event=host_return` with the exact signed return code and attempted microbatch count, including zero for calls that never reached processing. This diagnostic emits no token values, positions or prompts. It does not change other server logging or pacing.

Run `python3 scripts/q4/read_row_trace.py < stderr.log` on raw stderr from one process. A begin, contiguous row sequence and matching return yield `host_ok` for zero or `host_nonzero` otherwise. The reader preserves nonzero codes for separate interpretation. Incomplete attempts, exceptions without a return and legacy row-only records remain `unresolved`. A torn final line supplies no evidence. An entirely missing attempt cannot be detected. Host success does not establish GPU completion, client receipt or which prior attempt a retry superseded.

## Scheduler attribution

Enable both flags to correlate `q4-row` and `q4-dense` within one process by the explicit pair `(submission, ubatch)`. One pair can span many dense invocations. Mixed rows retain this pair with unknown request and phase. With dense tracing alone, scheduler views still carry split metadata, while the server fields remain unknown. The reader also accepts legacy headers with unknown provenance.

Scheduler split IDs are zero-based. Each view has a half-open range `[begin, end)` relative to that split. A `full` view covers the whole split. Overlap submits a `prefix` of the next split early and its `remainder` later. A `callback` view records the range submitted between evaluation callbacks. Node indices are local to the submitted graph order. Graph optimization can reorder nodes, so a range alone cannot establish original tensor identity.

The scheduler binds the metadata only around the inline backend call on the submitting thread. CUDA copies the values into its host trace before return. Nested calls restore the previous scope. A different thread, backend or graph has no implicit access to the record. Replay labels describe the current submission and never reconstruct the original selections. No new synchronization or device completion checks are added.

## Direct dense MMQ launch details

With `TURINGSERVE_Q4_DENSE_TRACE=1`, the ordinary dense MMQ branch passes its preallocated selection slot into the host launch helper. The helper records the selected tile and launch dimensions before submitting work. Formatting and stderr writes occur after graph evaluation and outside capture. No additional CUDA calls or waits are required.

The reader exposes these fields under a node's optional `launch` object. The tile is ordered X, Y (activation columns, weight rows). Grid and thread block dimensions use CUDA X, Y, Z order. `check` indicates the row boundary check. `stream_k` and `fixup` are separate decisions. Both fixup dimension triples are zero when the extra kernel is skipped.

A capture records the host selection once. Replay supplies no new rows. Routed slices, split wrappers (including full-width chunks), MMVQ and other paths have no tile details. Older traces without these fields remain readable. Missing details cannot establish whether a fixup occurred. These fields give no measured device duration or completion guarantee.
