# Optional diagnostic counters

This offline contract validates recorded observations. It performs no
sampling and grants no safety approval. Use the Python entry point
`counters.collect_report(folder, design, tier, primed_extra=None)` on a
complete comparison as described in VALIDATION.md. Tests generate all
inputs in temporary directories. No actual timing or overhead is inferred.

## Assignment and ownership

Keep the independent safety stream enabled in every arm. Embed optional
records in private.jsonl under the event name counter so the existing
evidence digests bind them. Null A has none. Null B records one pre and
one post sample for every row including warmup. In the primed comparison
use the same instrumentation in all arms. Either disable optional sampling
or set primed_extra to the same tier and include both primes and probes.
Never use a failed tier for timing attribution.

Each event is [monotonic_seconds, "counter", object]. Copy the run_id, pid,
start_ticks and tier from the assigned process and tier. Include position
(zero-based row index), request (full request SHA-256), phase (pre or post),
clock (CLOCK_MONOTONIC), begin_ns and end_ns. Match one predeclared server
thread by tid and thread_start_ticks, using the same 100 Hz clock as
start_ticks. Keep GPU ordinal gpu_id fixed within the arm. Record cpu_id
for the frequency observation at each sample, allowing thread migration.
The producer must verify the process and thread at both ends of each
read and record the actual identities. Unavailable measurements invalidate
the tier. Do not substitute zeros.

## Windows and units

Convert monotonic seconds to nearest integer nanoseconds, ties to even,
as in the chronology checks. Pre begins at or after the preceding row
save (origin for warmup) and must finish and be logged by request start.
Post begins at or after response end and must finish and be logged by
row persistence. Each read takes positive time. The order in the stream
is pre, dispatch, post, saved row. Cumulative differences span the
request and boundary work. They cannot resolve individual GPU operations.

Each sample provides exactly the units map in counters.UNITS and a values
map with identical keys and nonnegative integers. Use process and tracked
thread CPU time in ns, tracked thread scheduler runtime and runqueue wait
in ns, tracked thread context switches in counts, process minor and major
fault counts and process read_bytes in bytes. These counters cannot regress,
including between requests. Use CPU frequency in kHz, GPU SM and memory
clocks in MHz, GPU utilization in integer percent, power in mW and
temperature in degrees Celsius. Clocks must be positive. Gauge values are
snapshots and may reflect device averaging intervals.

The report retains raw endpoints and cumulative deltas. Use integrate.evaluate
for tier decisions. It checks the counter report against both independent
reviews before scoring. The standalone overhead arithmetic and counter
report alone cannot qualify a monitoring tier.
Unit labels cannot establish sensor calibration or detect all mislabeled
magnitudes. Instrumentation provenance and independent safety review
remain external requirements.

## Thread assignment before sampling

For every instrumented arm, an independent supervisor must record one
counter_assignment event after the second startup guard and strictly
before origin, with the same assignment in pending.json under
counter_assignment. Neither record may appear in a safety-only arm.
The assignment contains exactly run_id, pid, start_ticks, tier, tid,
thread_start_ticks and gpu_id. Bind the selected thread and device before
observing any counter sample. The thread must already exist at assignment.
For the process leader, thread_start_ticks must equal start_ticks.
The two records are covered by the reviewed evidence hashes. Independent
review must still verify actual membership and the supervisor's provenance.
