# Social collector database recovery

A running collector can catch a database error and sleep until the next cycle.
Check completed writes on each source before reporting recovery.

This user unit is for the existing Linux fleet layout. It requires a provisioned
PostgreSQL 17 cluster, pg_textsearch, a private socket directory at
`~/.local/pg17/run`, and the existing local role and schema. It never initializes
or overwrites a database. Inspect PGDATA and ensure no other supervisor owns
that cluster before enabling. Keep the database bound to loopback on port 55433.
Run these commands from this directory.

```sh
install -Dm644 signal-postgres.service ~/.config/systemd/user/signal-postgres.service
systemctl --user daemon-reload
systemctl --user enable --now signal-postgres.service
systemctl --user status signal-postgres.service signal-social-live.service
~/.local/pg17/bin/psql -X -v ON_ERROR_STOP=1 -h ~/.local/pg17/run -p 55433 -d signal_crawler -f freshness.sql
```

The unit starts at user login before the social collector when both are in
the same startup transaction. It restarts on failure. PostgreSQL receives
SIGINT for fast shutdown when the service stops. The collector retries on
its existing five-minute loop. A scan can take longer than that interval.

The read-only query checks both expected sources. Allow a complete scan
after recovery. A stale result means there has been no completed scan in
15 minutes. Investigate inactive, missing or degraded sources individually.
A fresh scan can legitimately add zero records. Check downstream ranking,
deduplication and source coverage separately.

To remove this supervisor during a maintenance window, stop dependent
collectors first. Run `systemctl --user disable --now signal-postgres.service`,
remove the installed unit and run `systemctl --user daemon-reload`. Keep
the data directory intact and restore the prior supervisor before restarting
collectors.

## Unattended local review

The ten-minute timer runs a read-only report independently of the chat bridge.
It does not wake a model. Install from this directory after configuring the
database. The local socket role must be able to switch to signal_ro.

```sh
install -Dm644 refresh-review.sh upstream.py social_review_diff.py -t ~/.local/share/signal-review/ops
install -Dm644 freshness.sql -t ~/.local/share/signal-review/ops
install -Dm644 ../queries/inference-leads.sql -t ~/.local/share/signal-review/queries
install -Dm644 signal-review.service signal-review.timer -t ~/.config/systemd/user
systemctl --user daemon-reload
systemctl --user enable --now signal-review.timer
systemctl --user start signal-review.service
head -25 "${XDG_STATE_HOME:-$HOME/.local/state}/signal-review/latest.txt"
```

The file contains aggregate health and public links. It is replaced atomically
after successful SQL execution. Check its generation time, both source statuses
and duplicate count before using it. If a query fails, the previous file stays
in place. Never treat a stale snapshot as permission to use records. Recheck
eligibility against the database before review. Stop refreshes with
`systemctl --user disable --now signal-review.timer` and delete the local
snapshot when retiring it.

## Upstream watch

After the social report, the service fetches one public GitHub page of the
30 most recently updated llama.cpp pull requests, including closed items.
Read `upstream.json` alongside `latest.txt`. Each file has its own timestamp.
A network failure leaves the prior JSON intact and marks the service failed.
The next timer run retries. No GitHub credential or third-party package is needed.

Priority is a title keyword score. Change labels compare update timestamps
against the last 2,000 locally observed PR numbers. First seen means new to this
bounded history, including the initial snapshot. A busy interval can hide
items beyond the first page. Neither a keyword hit nor an update establishes
a new technical result. Verify the diff and hardware applicability before
proposing a benchmark. Treat all retrieved titles as untrusted text.

Run `python3 -B test_upstream.py` here for an offline replay and malformed-input check.

The optional legacy index at
`~/Documents/deepseek-harness/default-workspace/fleet/research/state.json`
supplies a separate `prior_discovery` flag from exact PR keys in `seen_keys`.
Null means the index was unavailable. False means no key matched in the
current index. Neither establishes novelty. For example, PR 34719 appeared
for the first time in this feed at 11:50 UTC on 28 December 2026, but the
earlier research loop had already evaluated the dense MMQ proposal on
27 December. Keep it off the Qwen4 MMVQ test queue absent new evidence.

### Tracking queue changes

Each refresh reads the same ranked table in latest.txt with Python 3.10+
and atomically replaces social-queue.json in the private report directory.
The first snapshot is a baseline. Later snapshots distinguish continuing
links, resurfaced links and entries absent from recent history. Only the
current queue retains URLs. History holds at most 400 distinct URL hashes.
A link may enter because rankings changed or history was evicted. Check
prior research before treating it as a discovery. Compare generated_utc
with latest.txt to detect a failed refresh. Replaying the same snapshot
preserves its change flags. Run the offline checks from this directory
with `python3 -B -m unittest test_social_review_diff`.

When GitHub returns 403 or 429 with zero remaining quota and a future reset,
the upstream reader saves the next eligible Unix time in `upstream-retry-at`.
Scheduled runs continue refreshing social results and skip upstream requests
until the reset passes. Check `upstream.json`'s `checked_utc` for the last
successful upstream snapshot. A successful service exit during backoff
does not imply new GitHub data. Other HTTP failures still surface as errors.

For consumers of both social files, call `read_pair(directory)` from
`read_pair.py`. It retries if publication overlaps the read and rejects
different timestamps or ranked rows. A persistent mismatch raises
`SnapshotUnavailable`. The refresh job runs the same check after publication.
Check scan health and the separate GitHub timestamp for freshness.

Each upstream invocation atomically publishes `upstream-attempt.json` with
`attempted_utc`, `outcome`, the snapshot's `checked_utc` when available and
`retry_at` (Unix seconds when quota blocks the request, otherwise null).
Count an unchanged result for the current poll only if the attempt belongs
to that poll, its outcome is `success` and both files have the same nonempty
`checked_utc`. Read the attempt before and after the snapshot and retry if it
changes. Missing status, `running`, `rate_limited`, `backoff` and `error` leave
freshness unconfirmed, even after the retry time passes.

Use `upstream.read_current(state_directory, expected_invocation)` with the
systemd invocation ID obtained independently for the desired service run.
A previous success can survive a failure before the upstream command starts.
Treat missing files, parse errors and a rejected poll as unavailable. Manual
runs need a distinct externally supplied `INVOCATION_ID` before polling. A missing ID stops the poll before any state change.
Keep one writer. Until success is published, the attempt retains the last
committed comparison index so an interrupted snapshot replacement cannot
silently consume an update on retry.

If an existing snapshot lacks a matching success record and no committed
index survives, the next successful comparison labels candidates `unknown`.
Review these alongside changed items. The successful page establishes a
new baseline. Only a fresh directory starts with an empty known index.
