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

## Connecting independent reviews to the null overhead scorer

Use the Python entry point below from the package directory. The two
pins must arrive through independently authenticated channels outside the
evidence folder. Each pin is a tuple of the canonical reviewer ID and
the lowercase SHA-256 digest of the exact bytes of that review file.
The caller must verify reviewer identity, independence and role. A digest
computed from an untrusted file itself cannot establish those facts.

```python
from integrate import evaluate

result = evaluate(null_folder, tier, safety=safety_file, audit=audit_file,
                  safety_pin=trusted_safety_pin, audit_pin=trusted_audit_pin)
```

Each reviewer supplies a separate JSON object with exactly these fields.

- `role` is `safety` or `audit`. The two `reviewer` IDs must be distinct
  lowercase identifiers using letters, digits, dots, underscores, @ or
  hyphens and beginning with a letter or digit.
- `design` is `null`, `tier` names the single extra monitoring tier and
  `schedule_sha256` pins the complete predicted.json file.
- `arms` contains all 16 records in schedule order. For each record include
  run_id, design, block, position, arm, extra_tier, hint, pid, start_ticks,
  prompt_us, hashes and approved. Include all three integer microsecond
  values in row order. The hashes object maps the four evidence filenames
  to their SHA-256 hex digests. Each reviewer must explicitly approve each
  arm with a JSON boolean true. The safety reviewer checks the operating
  safeguards. The auditor verifies provenance, assignment and evidence.

The adapter revalidates the raw null folder and compares both reviews to
those results. It scores only validated timings and returns the two pins
for traceability. Rejected inputs produce no score. Reviewed evidence can
still fail the overhead limit. Check overhead_pass. The synthetic review
builder in test_integrate.py is solely a test fixture.

The integrated gate also runs the [counter checks](COUNTERS.md) on
the full null comparison before scoring. Each B arm requires three
pre/post pairs including warmup, with the predeclared assignment. Each
A arm must contain neither optional samples nor a counter assignment.
A valid change to a counter still invalidates a prior review. The adapter
requires identical ordered run IDs and matching hashes of all four files
between passes. The counter_coverage output retains those hashes and the
number of pairs per run for both passing and failing overhead results.
Missing evidence produces no score. Independent safety and audit reviews
remain mandatory. The standalone arithmetic in overhead.py cannot establish
that monitoring actually occurred.


## Record identity and policy

Compare each run ID, PID, start tick, block and position to independently
retained launch records before approving evidence. The validator checks
internal consistency, uniqueness and non-overlap. Consistent relabeling
before review cannot be detected from the relabeled records alone.

The frozen schedule, task-scoped server marker and row.evidence fields
must agree on hint and cache. If a row also contains hint or cache at
top level, accept only matching booleans or integer bits (0 or 1).
A cached opener may have cache enabled and still reuse zero tokens.

See [LAUNCH_RECORDS.md](LAUNCH_RECORDS.md) for the independent pre-review identity check.
