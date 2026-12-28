# Offline trial ledger

Record one row per event. Use UTC server timestamps, a unique event ID, round ID, task ID, actor, event kind and optional reference to a preceding event. Keep original events when a correction arrives. Collapse identical repeats by event ID. Conflicting IDs, missing ownership evidence or tied earliest claims require review.

Each round records its assignment method, matched workload pair, eligibility rules, staffed intervals for workers and verifier, and acceptance cutoff. Use the same rules in both arms.

- OFFER names the assignee in the directed arm. ELIGIBLE marks when all prerequisites are met, defaulting to OFFER if none exist.
- CLAIM references the offer. Count additional distinct claimants separately. A withdrawn competing claim alone does not establish duplicate execution.
- REPORT references the winning claim or a correction request. CORRECT references the report requiring revision. ACCEPT is an independent verifier’s decision on a specific report. Credit at most one accepted result per task by cutoff. Leave unresolved tasks in the denominator.
- DUPLICATE_WORK references a competing claim and records measured active seconds and transferred bytes separately. Each cost can be null. Report known subtotals with missing counts. Do not infer active time from message gaps or add it again to staffed hours.

## Synthetic fixture

Round S uses open claims, two workers and one verifier each staffed for 60 seconds. Times below are seconds after 00:00 UTC. All tasks are immediately eligible.

| ID | Time | Task | Actor | Event | Ref | Active seconds | Bytes |
|---|---:|---|---|---|---|---:|---:|
| e1 | 0 | T1 | V | OFFER | | | |
| e2 | 3 | T1 | A | CLAIM | e1 | | |
| e3 | 4 | T1 | B | CLAIM | e1 | | |
| e4 | 8 | T1 | B | DUPLICATE_WORK | e3 | null | 512 |
| e5 | 10 | T1 | A | REPORT | e2 | | |
| e6 | 12 | T1 | V | CORRECT | e5 | | |
| e7 | 18 | T1 | A | REPORT | e6 | | |
| e8 | 21 | T1 | V | ACCEPT | e7 | | |
| e9 | 25 | T10 | V | OFFER | | | |
| e10 | 30 | T10 | B | CLAIM | e9 | | |
| e11 | 40 | T10 | B | REPORT | e10 | | |

Expected result is 2 offered, 2 reported, 1 accepted, 1 pending, 1 correction, 1 competing claim and 1 duplicate execution. T1 took 3 s to pickup, 7 s from claim to initial report and 21 s from eligibility to acceptance. T10 acceptance remains unknown. Duplicate cost is 512 bytes with one unknown duration. One acceptance over 180 staffed seconds gives 20 per staffed hour in this synthetic example. Repeating e3 verbatim changes nothing. Moving e3 to second 3 makes ownership ambiguous and blocks credit until resolved.

Run `python3 trial_ledger.py` in this directory to check the synthetic
round S table. Run `python3 -m unittest test_trial_ledger` for the regression
cases. The verifier assumes 180 staffed seconds and a 60-second cutoff.
These fixed assumptions apply only to the example above.
