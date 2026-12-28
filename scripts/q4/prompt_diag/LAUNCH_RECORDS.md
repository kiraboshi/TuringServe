# Independent launch identity check

Before reviewing a comparison, use an independently operated supervisor
to reserve a unique collection ID and assign each run ID to its schedule
slot before spawning. Record the child PID and its process start tick
from the same child while still under supervision. Keep the boot ID,
100 Hz tick rate, monitoring assignment and schedule digest with those
observations. Retain the original ordered record separately from the
arm folders. Seal the completed roster before reviewing any timing data.

Both reviewers obtain a trusted tuple (supervisor ID, collection ID,
boot ID, SHA-256 of the original roster bytes) from the authenticated
supervisor channel. The expected collection and boot must be independently
known to the reviewer. Recomputing this tuple from the submitted evidence
would allow consistent substitutions to pass.

Call `launch_records.check_launches(folder, design, tier, roster=path,
trusted_pin=pin, primed_extra=None)` on each complete comparison. Use
design null or primed and the same tier and primed_extra arguments as
the raw validator. For a safety-only primed comparison use tier safety-only.
For instrumented primed arms, tier and primed_extra must match and
use a distinct name from safety-only. The separate JSON file must
contain exactly these fields.

- supervisor, collection and boot_id match the trusted identifiers.
- clk_tck is 100 and schedule_sha256 is the frozen predicted.json digest.
- design and tier identify this comparison.
- launches is an ordered list of 16 objects. Each contains run_id, block,
  position, arm, hint, extra_tier, pid and start_ticks. Match the types
  used in the evidence schema. The test oracle illustrates this format.

Keep the returned launch pin with the review record. Before approval,
compare every returned run identity and four file hashes with the exact
evidence being reviewed. Repeat this check if any file changes. The
function produces no approval or timing score. The existing scoring
functions do not call it automatically. Authentication of the supervisor,
boot continuity, collection freshness and independence of the launch
record remain external responsibilities.

The name safety-only is reserved and cannot identify an extra tier in either comparison.
