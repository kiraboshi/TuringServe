# Optional monitoring overhead

Run python3 -B overhead.py audited.json or python3 -B -m unittest -v.
The scorer is offline and accepts only normalized, independently audited
null arms. It cannot establish process identity, safety, telemetry coverage
or the truth of an attestation. Never substitute predicted events or test
data for observations. Keep all original evidence even for rejected tiers.

The JSON object has exactly two fields, tier (a nonempty diagnostic tier
name) and arms (all 16 in the order of predicted.json's null array).
Each arm must match the frozen block, position, arm, order and three rows
including warmup, with these additional fields.

- run_id is a distinct nonempty string for the fresh process.
- safety_ok and audit_ok must both be boolean true after independent checks.
- extra_tier is null for safety only (A) and the tier string for B.
- Each row adds prompt_us, a positive integer. Convert the original
  prompt_ms decimal exactly to microseconds. Reject precision loss.
  The warmup must be present but does not contribute a shift.

Pair adjacent positions 01 and 23 within each block. For each probe use
B per-token time divided by A per-token time minus one, regardless of
order. Use the midpoint of the two central sorted values for every median.
The complete 16-shift median must have absolute value strictly below
0.005. A hash vetoes the tier when both of its four-shift order medians
exceed 0.02 or both fall below −0.02. The flags array retains every
individual excursion beyond ±0.02, including those contributing to a veto.
CLI output uses exact rational strings. Read overhead_pass for the gate.
Invalid inputs raise an error without a partial result. No R123 scoring.

The exact label safety-only is reserved for uninstrumented primed analysis. Neither null validation nor standalone overhead scoring accepts it as an extra tier, even with matching assignments and reviews.
