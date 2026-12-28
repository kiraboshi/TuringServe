# Paired primed prompt timings

Use primed.analyze with the complete 16-arm primed folder and separate
safety and audit review files and trusted pins as in VALIDATION.md.
The two reviewers must independently verify identity and instrumentation.
Run IDs and PIDs are opaque. Consistent relabeling changes the reviewed
file hashes and invalidates prior approvals. To detect relabeling before
review, compare against independent launch records. Optional top-level
row hint and cache fields must match the scheduled policy and the
task-scoped evidence in the server log.

For safety-only collection, set design to primed and tier to safety-only
in both review files. Leave extra_tier, null_folder and null_reviews unset.
For extra monitoring, set extra_tier to the single fixed tier named by the
primed reviews. Supply null_folder and a null_reviews dictionary with
safety, audit, safety_pin and audit_pin for that same tier. The analyzer
reruns the reviewed null gate, checks the two comparisons for reused runs
and overlapping processes, and checks for evidence changes between passes.
It accepts no cached gate decision. All instrumented primed arms need
five counter pairs, including warmup and both openers.

Each row is validated even though only positions 2 and 4 enter timings.
Both probes immediately follow a verified fresh opener. Pair positions
01 and 23 within each block. For each probe, report ON minus OFF prompt
microseconds and the exact ON/OFF ratio minus one. Positive means slower
with the hint. Equal prompt lengths make the per-token ratio identical.
Keep the 16 shifts and the four midpoint medians by probe hash and AB
or BA order, with four observations per cell. Null timings never enter
these summaries. No causal conclusion, pilot decision or R123 score follows.
