# Evidence prerequisites for a live diagnostic

The offline rehearsal checks consistency.
It has no trusted identity directory, independent recorder, immutable
storage provider or live collection authority. The synthetic test helpers
create their own pins and approvals. They cannot supply live evidence.

## Before collection

1. Name the collecting process, independent launch supervisor, safety
   reviewer and evidence auditor. Establish who controls each identity
   and which role each may exercise. Check that the collector cannot
   impersonate the reviewers or replace their trusted records. Distinct
   strings, files or chat handles alone do not establish independence.
2. Establish an authenticated source for each role's pins outside the
   evidence writer's control. Verify the sender and role against that
   independent record. Retain the original receipt, issuer, issue time
   and scope. Define how a revoked or superseded pin invalidates a review.
3. Reserve the two collection IDs and ordered run IDs in advance. Bind
   them to the same host and boot, frozen schedule and code revision,
   tier configuration, comparison and a unique rehearsal identifier.
   The supervisor must independently record process and thread ownership,
   PID and start ticks at launch, before sampling. Reconcile the boot
   ID with an independent observation and check clock continuity.
4. Select a snapshot store and a custodian independent of the collector.
   First rehearse sealing, reading by version, rejecting replacements,
   retaining failures and restoring the same bytes with disposable data.
   Specify retention through audit and reproduction. Keep raw logs private.
   The package does not implement this storage boundary.

## After collection and before scoring

1. Finish and close each writer. Preserve partial and failed runs separately.
   Seal a versioned snapshot with no writable aliases for the collector or
   reviewers. Pin a manifest of the four files per arm, their relative
   paths, byte lengths and digests. Record the two supervisor rosters
   independently. Bind any supporting safety records, instrumentation
   configuration and the exact code and schedule used. The existing 128
   file checks cover only the four core files for each of 32 arms.
2. Give both reviewers the same read-only version and each supervisor
   receipt. Each reviewer checks the ordered identities and file hashes
   before issuing a separate review for each layer. Preserve the four
   review files as independent immutable objects. Bind their authenticated
   receipts to the same collection, roster digest, snapshot ID and manifest.
   Today the review JSON does not carry all of that context. Retain and
   verify the linkage externally before passing pins to the package.
3. Resolve the six trusted pins from those receipts. Check freshness,
   revocation, scope and independence before invoking the rehearsal.
   Hold the exact same versions through both scoring passes and retain
   the version references with the result. Stop on missing trust, stale
   pins, mutable inputs or changed bytes. Preserve the rejected evidence.

## Remaining acceptance tests

Demonstrate that an unauthorized writer cannot replace an object or
redirect the version reference during review. Exercise a valid old
receipt for a different collection, a revoked reviewer, an alias for
the same operator, an interrupted seal and a changed-then-restored file.
Repeated reads can detect observed drift but cannot rule out a temporary
change between reads. These checks require the selected external systems.

The rehearsal checks equal boot labels, complete rosters and exact review
bytes. A separate live decision still needs independent safety and cleanup
checks, verified monitoring overhead before using extra-counter timings,
and explicit launch authority. No R123 decision changes here.
