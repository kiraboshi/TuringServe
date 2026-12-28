# Offline evidence validator

Run `python3 -B -m unittest -v test_validate` from this directory.
Temporary synthetic evidence exercises both comparisons. The package
includes no actual run logs, launcher or attestation. The schedule in
predicted.json is pinned by digest. The log_contract module contains the
required chronology and task parsers for standalone use.

Call validate(folder, design, tier, primed_extra=None) for one 16-arm
comparison or both(null_root, primed_root, tier, primed_extra=None)
for cross-layer identity and non-overlap checks. Each comparison folder
contains exactly 0 through 15 in scheduled order. Each arm retains
pending.json, private.jsonl, events.json and server.log as illustrated by the synthetic
builder in test_validate.py. Results include integer prompt_us for
every position including warmup and primes, plus original file hashes.

- Record run_id, design (null or primed), zero-based block and position,
  arm (A or B), extra_tier and hint in pending.json and as the first
  private stream event named identity. Use a unique run ID per process.
  Null B uses tier and null A has extra_tier null. Primed instrumentation
  is fixed across arms. Only primed B has hint true.
- Require 100 Hz process ticks and aligned monotonic and boot clocks
  within the launch window, with no suspend or reboot during collection.
  The private stream retains both process snapshots, guard PIDs,
  dispatches, rows, release and cleanup. Keep guards_ok false.
- The original response timing retained in both row copies supplies
  prompt_ms. Parse as decimal and require exact integer microseconds.
  The task-scoped server print is rounded to 0.01 ms and can corroborate
  within 5 microseconds only. It cannot independently resolve smaller
  changes to both copies. The parser does not authenticate the recorder.
- Probe zero resets require a zero initial memory cursor, ordered
  invalidations, no restore, matching full prompt count and ordinary
  saves. Both openers additionally require the forced full prompt marker.
  Unexpected logging formats fail closed and require separate review.

Independent evidence provenance, instrumentation, thermal safety,
pressure, credentials, process cleanup and runtime verification remain
required. No safety_ok or audit_ok attestation is produced. Do not use
projected rows as evidence. Only audited null probes enter overhead scoring.

## Ordering checks

Both openers require the exact recorded reset warning just
after policy, followed by invalidations, cursor zero and ordered cursor
and save markers. Each probe and warmup also requires its entire cursor
sequence. This contract is specific to the reviewed build and fixtures.

The supervisor ready event precedes spawn. At 100 Hz the process start
tick interval must overlap the interval from ready to first guard.
The before snapshot must be read and logged between the saved warmup
and next request start. The after snapshot read follows the last response
and may precede saving the last row. Its record follows the row and
precedes supervisor cleanup.
