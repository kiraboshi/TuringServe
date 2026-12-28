# R37 — offline provenance schema and migration fixture (2026-12-29)

R37 asks for an offline schema and migration fixture that keeps **first
observed**, **prior mention**, and **reviewed revision** as separate fields,
with unknown historical dates left unknown. This is a design and synthetic
fixture only: no crawler, database, service, timer, or live-state change.

This revision addresses the R73 review: earliest-known is separate from
unknown historical first, current head is separate from reviewed revision,
coverage is explicit, absent and reviewed states have non-empty required
evidence, a mention with an artifact revision is not a review, `seen` is
scoped by repo/kind, review history is sorted by UTC instant, duplicate
snapshots merge into history, and byte repeatability uses a fixed
`migrated_utc`. Crawler `change="unknown"` is accepted.

This revision also addresses the R73 recheck: when no explicit
`current_head` is supplied, the latest candidate snapshot by observation time
is selected before looking for a head, regardless of input order. If that
snapshot has no head, or if the latest observations disagree, `current_head`
becomes `unknown` and the review is `reviewed_head_unknown` with history
preserved. Candidate `updated` (upstream artifact update time) is not used as
observation time. A candidate with no observation time cannot be ordered
against timed ones, so it is treated as potentially latest; a missing or
conflicting head there makes `current_head` unknown instead of being hidden
behind an earlier timed snapshot. Matching heads retain the latest documented observation time in either order. `earliest_known` includes `triage_digest`/`idea_index`
section dates only when that key is actually mentioned; and
`validate_record()` recomputes `head_match` from `current_head` and the review
revision/kind instead of trusting the stored flag.

## Artifacts

- [`r37_schema.json`](r37_schema.json): JSON Schema (draft 2020-12) for
  `queue-provenance-v1` records.
- [`r37_provenance.py`](r37_provenance.py): stdlib-only migration fixture and
  record validator. No network and no live-state reads.
- [`r37_fixture.json`](r37_fixture.json): synthetic legacy bundle covering the
  separation cases and R73 regressions.
- [`test_r37_provenance.py`](test_r37_provenance.py): 55 offline tests.

Run:

```sh
cd fleet/research/signal-pipeline-20261228
python3 test_r37_provenance.py
python3 r37_provenance.py --input r37_fixture.json \
  --migrated-utc 2026-12-28T19:20:00Z --output /tmp/r37_out.json
```

## Why this shape

R6 found that the current queue labels do not distinguish first crawler
sighting from first team review. `seen` stores the latest GitHub `updated_at`;
`change` is a snapshot delta; `prior_discovery` is a boolean membership test
against the legacy `state.json` index. Those are three different questions.
The schema therefore keeps them in separate objects and preserves the old
snapshot labels only in `crawler_snapshot`.

| Field | Question answered | Not to be confused with |
|---|---|---|
| `coverage` | Which sources were checked, at what revision/time, and how complete was the check? | A claim that absence is universal |
| `earliest_known` | What is the earliest timestamp known from any supplied source? | `first_observed` |
| `first_observed` | When did the crawler/queue first record this artifact? | `updated`, `checked_utc`, `change="first_seen"` |
| `current_head` | What is the artifact's current head revision? | `reviewed_revision` |
| `prior_mention` | Was it mentioned earlier in any supplied source? | A review, or a reviewed revision |
| `reviewed_revision` | Which artifact revision was explicitly reviewed, where, and when? | A digest publication time or a bare key mention |
| `crawler_snapshot` | What did the latest crawler snapshot say? | Provenance or review state |

### Unknown values

Unknown historical values are `null`, never a guessed timestamp and never a
string such as `"unknown"`. Each provenance object carries a `status` so a
consumer can distinguish “known absent” from “not checked”:

- `earliest_known.status`: `known` (with `utc`) or `unknown`.
- `first_observed.status`: `known` (with `utc`) or `unknown`.
- `current_head.status`: `known` (with `revision` and `revision_kind`) or
  `unknown`.
- `prior_mention.status`: `present`, `absent` (absent from the supplied
  `checked_sources` only), or `unknown`.
- `reviewed_revision.status`: `reviewed` (explicit evidence, revision known,
  exact head match), `reviewed_stale` (explicit evidence, revision known,
  current head differs), `reviewed_head_unknown` (explicit evidence, revision
  known, no current head), `reviewed_revision_unknown` (explicit evidence,
  artifact revision not known), `not_reviewed` (explicitly recorded), or
  `unknown` (no explicit review record).
- `migration.unknown_fields` lists the paths left unknown for audit.

## Migration rules

The migration fixture reads a synthetic legacy bundle and emits records. It
does not read the live `upstream.json`, `state.json`, digest, or index.

1. **Earliest known is not first observed.** `earliest_known` takes the
   earliest supplied timestamp (for example `seen`/`updated`, a scan time, a
   digest publication time, or a review time). `first_observed.utc` is set
   only from an explicit first-observation record; otherwise it stays `null`.
2. **`seen` is scoped by repo and kind.** A numeric `seen` key applies only to
   a pull request in `upstream.repo`; it does not leak into another repo's
   PR or into an issue. Full keys (`pr:repo#n`, `issue:repo#n`) are matched
   exactly.
3. **`change` stays a snapshot delta.** `first_seen`/`updated`/`unchanged`/
   `unknown` are preserved in `crawler_snapshot` and are not used as
   provenance.
4. **Prior mention is source-scoped.** `legacy_state`, `triage_digest`,
   `idea_index`, `social_queue`, and explicit records are kept as separate
   `sources` entries with their own `ref`, `revision`, and `observed_utc`.
   `absent` requires non-empty `checked_sources`.
5. **A mention with an artifact revision is not a review.** Digest/index
   mentions may carry `artifact_revision` in `prior_mention.sources`, but
   `reviewed_revision` is populated only from explicit `review_records`.
6. **Explicit review evidence is required.** A review record must carry
   non-empty `evidence` and `review_ref`; a known revision requires a known
   `revision_kind`. `reviewed` additionally requires `head_match=true`, which
   means the reviewed revision and kind exactly equal `current_head`.
7. **Review history is retained and sorted by UTC instant.** All explicit
   review records are kept in `reviewed_revision.history`; comparisons parse
   RFC3339 offsets rather than sorting strings. If H1 was reviewed and H2 is
   now current, the record is `reviewed_stale`, H1 remains in `history`, and
   `current_head` is H2.
8. **Duplicate snapshots merge.** Repeated candidate keys are not rejected;
   each snapshot is retained in `crawler_snapshot.history` and the latest
   snapshot supplies the current snapshot fields.
9. **Publication times are not review times.** `triage_digest.published_utc`
   is retained as the mention source's `observed_utc`, not as
   `reviewed_utc` or `first_mentioned_utc`. Those dates are set only when
   explicitly recorded.
10. **Byte repeatability.** `migrated_utc` is taken from `--migrated-utc`,
    then `bundle.migrated_utc`, then the current time. Fixtures and tests pass
    a fixed timestamp so repeated runs are byte-identical.

## Synthetic fixture cases

`r37_fixture.json` uses only `example/repo` records. It covers:

| Key | Earliest known | First observed | Current head | Prior mention | Reviewed revision |
|---|---|---|---|---|---|
| `#101` | 17:18:09Z from `updated` | unknown; `seen`/`updated` not copied | unknown | present in legacy index, digest, and idea index | unknown; no explicit review |
| `#102` | 18:05:00Z | explicit 18:05:00Z | `def456` | absent from supplied sources | `reviewed` at `def456` (exact match) |
| `#103` | 18:20:00Z | unknown | `abc123` | present in digest with artifact revision | `reviewed` at `abc123` (explicit record) |
| `#104` | 18:30:00Z | unknown | unknown | absent from supplied sources | unknown; no review record |
| `#105` | 18:40:00Z | unknown | unknown | absent from supplied sources | explicitly `not_reviewed` |
| `#106` | 18:25:00Z | unknown | unknown | present in digest with artifact revision `def789` | unknown; mention alone is not a review |
| `#107` | 18:15:00Z | unknown | `head2` | absent from supplied sources | `reviewed_stale` at `head1`; H1 preserved in history |
| `#108` | 18:15:00Z | unknown | unknown | absent from supplied sources | `reviewed_head_unknown` at `head3` |
| `#109` | 18:20:00Z | unknown | `head2` | absent from supplied sources | `reviewed_revision_unknown`; explicit review lacks revision |

The fixture intentionally has no real repository, PR, commit, or person. The
`#101` case demonstrates the R6 problem directly: `first_observed` is unknown
even though `earliest_known` and `crawler_snapshot.latest_updated_utc` are
known. `#106` demonstrates that a digest mention with an artifact revision is
not a review. `#107` demonstrates that an H1 review is preserved when H2 is
the current head.

## Validation

`validate_record()` checks the record shape and status/date consistency. The
55 tests cover:

- unknown first observation not inferred from `seen`/`updated`;
- explicit first observation;
- `earliest_known` separate from `first_observed`;
- `current_head` separate from `reviewed_revision`;
- exact head match (`reviewed`), stale head (`reviewed_stale`), unknown head
  (`reviewed_head_unknown`), and unknown revision (`reviewed_revision_unknown`);
- explicit review evidence and `review_ref` requirements;
- H1 review preserved in history when H2 is current;
- prior mention present with multiple sources, absent from checked sources,
  and unknown with no sources;
- absent requiring non-empty `checked_sources`;
- reviewed requiring non-empty revision, known kind, evidence, and ref;
- digest mention with artifact revision alone not becoming a review;
- explicit `not_reviewed` and unknown review state;
- field independence across the fixture cases;
- unknown dates serialized as `null`;
- `unknown_fields` audit;
- `checked_sources` scoping and coverage;
- repo/kind scoping of numeric `seen`;
- UTC-instant review history sorting (`10:00+02:00` vs `09:00Z`);
- duplicate snapshots merged into history (`t3,t2,t2`);
- latest candidate snapshot supplying `current_head` in either input order;
- conflicting candidate heads at the same latest observation time becoming
  `unknown`;
- a latest snapshot without a head becoming `reviewed_head_unknown` in either
  input order while preserving history;
- an untimed latest snapshot without a head not being hidden behind an earlier
  timed head, in either input order;
- candidate `updated` not being treated as observation time;
- unrelated digest/index dates not leaking into another key's
  `earliest_known`;
- validator recomputation of `head_match` for the current review and history;
- `change="unknown"` accepted;
- `include_seen_only`, CLI output, fixed `migrated_utc`, and byte
  repeatability;
- validator negative cases.

## Limits and next step

- This is a proposal and synthetic migration fixture, not a writer change.
  Integrating it would require the queue writer to record explicit
  first-observation, current-head, and review records; legacy records would
  still migrate with unknown dates.
- The JSON Schema is descriptive; the offline tests use `validate_record()`
  because no `jsonschema` package is installed in this workspace.
- No live state, crawler, database, service, timer, model, or GPU was touched.
- A future step could add a `--from-upstream` adapter that reads a snapshot
  copy, but that would be a separate offline input adapter and is not needed
  to validate the schema.

## Verified vs inferred

- **Verified:** schema parses; 55 tests pass; migration output has separate
  `earliest_known`, `first_observed`, `current_head`, `prior_mention`, and
  `reviewed_revision` objects; unknown dates are `null`; `seen`/`updated` are
  not copied into first observed; digest publication time is not copied into
  review time; a digest mention with an artifact revision alone leaves
  `reviewed_revision` unknown; H1 review survives H2 current head; duplicate
  snapshots merge; latest candidate snapshot is selected before head lookup in
  either input order; a latest snapshot without a head or a conflicting latest
  tie becomes unknown and preserves review history; an untimed no-head snapshot
  is treated as potentially latest; `updated` is not used as
  observation time; unrelated digest/index dates do not leak into
  `earliest_known`; mutating `current_head` alone on a `reviewed` record is
  rejected; fixed `migrated_utc` yields byte-identical output.
- **Inferred:** this schema would let a queue report distinguish the concepts
  without overloading `change` or `prior_discovery`; not yet wired into the
  live writer.
