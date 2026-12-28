"""Offline regression tests for the R37 provenance schema and migration fixture."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from r37_provenance import (
    SCHEMA_VERSION,
    migrate_bundle,
    migrate_file,
    validate_record,
)

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "r37_fixture.json"
SCHEMA = HERE / "r37_schema.json"
MIGRATED_UTC = "2026-12-28T19:20:00Z"
REPO = "example/repo"


def load_bundle():
    return json.loads(FIXTURE.read_text())


def migrate_fixture():
    return migrate_bundle(load_bundle(), migrated_utc=MIGRATED_UTC)


def by_key(records):
    return {record["key"]: record for record in records}


def minimal_bundle(candidates, seen=None, repo=REPO):
    return {
        "repo": repo,
        "migrated_utc": MIGRATED_UTC,
        "upstream": {
            "repo": repo,
            "checked_utc": "2026-12-28T19:10:27Z",
            "scanned": len(candidates),
            "seen": seen or {},
            "candidates": candidates,
        },
    }


def candidate(number, repo=REPO, kind="pull", **extra):
    endpoint = "pull" if kind == "pull" else "issues"
    item = {
        "url": f"https://github.com/{repo}/{endpoint}/{number}",
        "title": f"Synthetic {kind} {number}",
        "priority": 1,
        "state": "open",
        "change": "unchanged",
    }
    item.update(extra)
    return item


class R37MigrationTests(unittest.TestCase):
    def test_fixture_migrates_nine_records(self):
        records = migrate_fixture()
        self.assertEqual(len(records), 9)
        self.assertEqual(
            [record["key"] for record in records],
            [f"pr:{REPO}#{number}" for number in range(101, 110)],
        )
        for record in records:
            self.assertEqual(record["schema_version"], SCHEMA_VERSION)
            self.assertEqual(validate_record(record), [])

    def test_schema_has_new_r73_fields(self):
        schema = json.loads(SCHEMA.read_text())
        required = set(schema["required"])
        for field in (
            "coverage",
            "earliest_known",
            "first_observed",
            "current_head",
            "prior_mention",
            "reviewed_revision",
            "crawler_snapshot",
        ):
            self.assertIn(field, required)
        statuses = set(schema["$defs"]["reviewed_revision"]["properties"]["status"]["enum"])
        self.assertIn("reviewed_stale", statuses)
        self.assertIn("reviewed_head_unknown", statuses)
        change_enum = schema["$defs"]["crawler_snapshot"]["properties"]["change"]["enum"]
        self.assertIn("unknown", change_enum)

    def test_first_observed_unknown_not_inferred_from_seen_or_updated(self):
        record = by_key(migrate_fixture())[f"pr:{REPO}#101"]
        first = record["first_observed"]
        self.assertEqual(first["status"], "unknown")
        self.assertIsNone(first["utc"])
        self.assertEqual(first["source"], "legacy_migration")
        self.assertEqual(
            record["crawler_snapshot"]["latest_updated_utc"],
            "2026-12-28T17:18:09Z",
        )
        self.assertNotEqual(first["utc"], record["crawler_snapshot"]["latest_updated_utc"])

    def test_earliest_known_is_separate_from_first_observed(self):
        records = by_key(migrate_fixture())
        r101 = records[f"pr:{REPO}#101"]
        self.assertEqual(r101["earliest_known"]["status"], "known")
        self.assertEqual(r101["earliest_known"]["utc"], "2026-12-28T17:18:09Z")
        self.assertEqual(r101["earliest_known"]["source"], "crawler_snapshot")
        self.assertEqual(r101["first_observed"]["status"], "unknown")
        r102 = records[f"pr:{REPO}#102"]
        self.assertEqual(r102["earliest_known"]["utc"], "2026-12-28T18:05:00Z")
        self.assertEqual(r102["first_observed"]["utc"], "2026-12-28T18:05:00Z")
        # Digest publication time is not used as first_observed or reviewed_utc.
        r103 = records[f"pr:{REPO}#103"]
        self.assertEqual(r103["first_observed"]["status"], "unknown")
        self.assertEqual(r103["earliest_known"]["utc"], "2026-12-28T18:20:00Z")

    def test_first_observed_explicit_known(self):
        record = by_key(migrate_fixture())[f"pr:{REPO}#102"]
        self.assertEqual(record["first_observed"]["status"], "known")
        self.assertEqual(record["first_observed"]["utc"], "2026-12-28T18:05:00Z")
        self.assertEqual(record["first_observed"]["source"], "crawler_poll")

    def test_current_head_separate_from_reviewed_revision(self):
        record = by_key(migrate_fixture())[f"pr:{REPO}#107"]
        self.assertEqual(record["current_head"]["status"], "known")
        self.assertEqual(record["current_head"]["revision"], "head2")
        review = record["reviewed_revision"]
        self.assertEqual(review["status"], "reviewed_stale")
        self.assertEqual(review["revision"], "head1")
        self.assertFalse(review["head_match"])
        self.assertEqual(len(review["history"]), 1)
        self.assertEqual(review["history"][0]["revision"], "head1")
        self.assertFalse(review["history"][0]["head_match"])

    def test_reviewed_exact_head_match(self):
        record = by_key(migrate_fixture())[f"pr:{REPO}#102"]
        review = record["reviewed_revision"]
        self.assertEqual(review["status"], "reviewed")
        self.assertEqual(review["revision"], "def456")
        self.assertEqual(review["revision_kind"], "pr_head_sha")
        self.assertTrue(review["head_match"])
        self.assertEqual(review["reviewed_utc"], "2026-12-28T18:10:00Z")
        self.assertEqual(review["reviewer"], "reviewer-a")
        self.assertEqual(
            review["review_ref"],
            "fleet/research/signal-pipeline-20261228/REPORT.md#L10",
        )

    def test_reviewed_head_unknown(self):
        record = by_key(migrate_fixture())[f"pr:{REPO}#108"]
        review = record["reviewed_revision"]
        self.assertEqual(review["status"], "reviewed_head_unknown")
        self.assertEqual(review["revision"], "head3")
        self.assertIsNone(review["head_match"])
        self.assertEqual(record["current_head"]["status"], "unknown")

    def test_reviewed_revision_unknown_when_explicit_review_lacks_revision(self):
        record = by_key(migrate_fixture())[f"pr:{REPO}#109"]
        review = record["reviewed_revision"]
        self.assertEqual(review["status"], "reviewed_revision_unknown")
        self.assertIsNone(review["revision"])
        self.assertEqual(review["revision_kind"], "unknown")
        self.assertEqual(review["reviewed_utc"], "2026-12-28T18:20:00Z")
        self.assertEqual(
            review["review_ref"],
            "fleet/research/signal-pipeline-20261228/REPORT.md#L60",
        )
        self.assertIsNone(review["head_match"])

    def test_review_unknown_when_only_digest_mention_with_artifact_revision(self):
        record = by_key(migrate_fixture())[f"pr:{REPO}#106"]
        review = record["reviewed_revision"]
        self.assertEqual(review["status"], "unknown")
        self.assertIsNone(review["revision"])
        self.assertIsNone(review["reviewed_utc"])
        self.assertIsNone(review["review_ref"])
        self.assertEqual(review["history"], [])
        digest_mentions = [
            source
            for source in record["prior_mention"]["sources"]
            if source["source"] == "triage_digest"
        ]
        self.assertEqual(len(digest_mentions), 1)
        self.assertEqual(digest_mentions[0]["revision"], "def789")
        self.assertEqual(record["crawler_snapshot"]["change"], "unknown")

    def test_not_reviewed_explicit(self):
        record = by_key(migrate_fixture())[f"pr:{REPO}#105"]
        review = record["reviewed_revision"]
        self.assertEqual(review["status"], "not_reviewed")
        self.assertIsNone(review["revision"])
        self.assertIsNone(review["reviewed_utc"])

    def test_review_unknown_when_no_record(self):
        record = by_key(migrate_fixture())[f"pr:{REPO}#104"]
        review = record["reviewed_revision"]
        self.assertEqual(review["status"], "unknown")
        self.assertIsNone(review["revision"])
        self.assertIsNone(review["reviewed_utc"])
        self.assertIsNone(review["review_ref"])

    def test_prior_mention_present_with_sources_and_unknown_first_mention(self):
        record = by_key(migrate_fixture())[f"pr:{REPO}#101"]
        prior = record["prior_mention"]
        self.assertEqual(prior["status"], "present")
        self.assertTrue(prior["present"])
        self.assertEqual(
            sorted(source["source"] for source in prior["sources"]),
            ["idea_index", "legacy_state", "triage_digest"],
        )
        self.assertEqual(prior["first_mentioned_utc"], "2026-12-28T18:20:00Z")
        self.assertNotEqual(prior["first_mentioned_utc"], "2026-12-28T18:52:46Z")

    def test_prior_mention_absent_from_checked_sources(self):
        record = by_key(migrate_fixture())[f"pr:{REPO}#102"]
        prior = record["prior_mention"]
        self.assertEqual(prior["status"], "absent")
        self.assertFalse(prior["present"])
        self.assertEqual(prior["sources"], [])
        self.assertEqual(
            prior["checked_sources"],
            ["legacy_state", "triage_digest", "idea_index", "social_queue"],
        )
        self.assertIsNone(prior["first_mentioned_utc"])

    def test_prior_mention_unknown_when_no_sources_supplied(self):
        bundle = minimal_bundle([candidate(201, updated="2026-12-28T18:00:00Z")])
        record = migrate_bundle(bundle, migrated_utc=MIGRATED_UTC)[0]
        prior = record["prior_mention"]
        self.assertEqual(prior["status"], "unknown")
        self.assertIsNone(prior["present"])
        self.assertEqual(prior["checked_sources"], [])
        self.assertIsNone(prior["first_mentioned_utc"])
        self.assertIn("prior_mention.present", record["migration"]["unknown_fields"])

    def test_coverage_lists_sources_and_completeness(self):
        record = by_key(migrate_fixture())[f"pr:{REPO}#102"]
        coverage = record["coverage"]
        self.assertFalse(coverage["complete"])
        self.assertEqual(
            [source["source"] for source in coverage["sources"]],
            ["legacy_state", "triage_digest", "idea_index", "social_queue"],
        )
        self.assertEqual(
            [source["source"] for source in coverage["sources"]],
            record["prior_mention"]["checked_sources"],
        )

    def test_checked_sources_are_scoped(self):
        bundle = load_bundle()
        bundle.pop("triage_digest", None)
        bundle.pop("idea_index", None)
        bundle.pop("social_queue", None)
        records = by_key(migrate_bundle(bundle, migrated_utc=MIGRATED_UTC))
        r102 = records[f"pr:{REPO}#102"]
        self.assertEqual(r102["prior_mention"]["status"], "absent")
        self.assertEqual(r102["prior_mention"]["checked_sources"], ["legacy_state"])

    def test_include_seen_only(self):
        bundle = load_bundle()
        bundle["upstream"]["seen"]["110"] = "2026-12-28T18:45:00Z"
        records = migrate_bundle(
            bundle, migrated_utc=MIGRATED_UTC, include_seen_only=True
        )
        r110 = by_key(records)[f"pr:{REPO}#110"]
        self.assertIsNone(r110["queue"]["title"])
        self.assertEqual(
            r110["crawler_snapshot"]["latest_updated_utc"],
            "2026-12-28T18:45:00Z",
        )
        self.assertEqual(r110["first_observed"]["status"], "unknown")

    def test_duplicate_snapshots_merged_into_history(self):
        bundle = minimal_bundle(
            [
                candidate(
                    201,
                    title="t3",
                    updated="2026-12-28T18:00:00Z",
                    observed_utc="2026-12-28T18:03:00Z",
                    change="updated",
                ),
                candidate(
                    201,
                    title="t2",
                    updated="2026-12-28T17:00:00Z",
                    observed_utc="2026-12-28T18:02:00Z",
                    change="first_seen",
                ),
                candidate(
                    201,
                    title="t2b",
                    updated="2026-12-28T17:00:00Z",
                    observed_utc="2026-12-28T18:02:00Z",
                    change="unchanged",
                ),
            ]
        )
        records = migrate_bundle(bundle, migrated_utc=MIGRATED_UTC)
        self.assertEqual(len(records), 1)
        record = records[0]
        snapshot = record["crawler_snapshot"]
        self.assertEqual(len(snapshot["history"]), 3)
        self.assertEqual(
            [entry["observed_utc"] for entry in snapshot["history"]],
            [
                "2026-12-28T18:02:00Z",
                "2026-12-28T18:02:00Z",
                "2026-12-28T18:03:00Z",
            ],
        )
        self.assertEqual(snapshot["latest_updated_utc"], "2026-12-28T18:00:00Z")
        self.assertEqual(snapshot["change"], "updated")
        self.assertEqual(record["queue"]["title"], "t3")
        self.assertEqual(record["earliest_known"]["utc"], "2026-12-28T17:00:00Z")
        self.assertTrue(
            any("duplicate snapshots merged" in note for note in record["migration"]["notes"])
        )

    def test_seen_scoped_by_repo_and_kind(self):
        bundle = minimal_bundle(
            [
                candidate(7, repo="example/b", title="B pull 7"),
                candidate(7, repo="example/a", kind="issue", title="A issue 7"),
                candidate(7, repo="example/a", title="A pull 7"),
            ],
            seen={"7": "2026-12-28T17:00:00Z"},
            repo="example/a",
        )
        records = by_key(migrate_bundle(bundle, migrated_utc=MIGRATED_UTC))
        self.assertEqual(
            records["pr:example/a#7"]["crawler_snapshot"]["latest_updated_utc"],
            "2026-12-28T17:00:00Z",
        )
        self.assertIsNone(
            records["pr:example/b#7"]["crawler_snapshot"]["latest_updated_utc"]
        )
        self.assertIsNone(
            records["issue:example/a#7"]["crawler_snapshot"]["latest_updated_utc"]
        )

    def test_review_history_sorted_by_utc_instant(self):
        bundle = minimal_bundle(
            [candidate(301, updated="2026-12-28T18:00:00Z")],
            seen={"301": "2026-12-28T18:00:00Z"},
        )
        bundle["current_head"] = {
            f"pr:{REPO}#301": {
                "revision": "H2",
                "revision_kind": "pr_head_sha",
                "observed_utc": "2026-12-28T18:30:00Z",
                "source": "explicit_record",
            }
        }
        bundle["review_records"] = [
            {
                "key": f"pr:{REPO}#301",
                "status": "reviewed",
                "revision": "H1",
                "revision_kind": "pr_head_sha",
                "reviewed_utc": "2026-12-28T10:00:00+02:00",
                "review_ref": "synthetic#L1",
                "evidence": "earlier UTC instant",
            },
            {
                "key": f"pr:{REPO}#301",
                "status": "reviewed",
                "revision": "H2",
                "revision_kind": "pr_head_sha",
                "reviewed_utc": "2026-12-28T09:00:00Z",
                "review_ref": "synthetic#L2",
                "evidence": "later UTC instant",
            },
        ]
        record = migrate_bundle(bundle, migrated_utc=MIGRATED_UTC)[0]
        review = record["reviewed_revision"]
        self.assertEqual(review["status"], "reviewed")
        self.assertEqual(review["revision"], "H2")
        self.assertEqual(review["reviewed_utc"], "2026-12-28T09:00:00Z")
        self.assertEqual([entry["revision"] for entry in review["history"]], ["H1", "H2"])

    def test_head_match_requires_exact_revision_and_kind(self):
        bundle = minimal_bundle(
            [candidate(302, updated="2026-12-28T18:00:00Z")],
            seen={"302": "2026-12-28T18:00:00Z"},
        )
        bundle["current_head"] = {
            f"pr:{REPO}#302": {
                "revision": "same-value",
                "revision_kind": "pr_updated_at",
                "source": "explicit_record",
            }
        }
        bundle["review_records"] = [
            {
                "key": f"pr:{REPO}#302",
                "status": "reviewed",
                "revision": "same-value",
                "revision_kind": "pr_head_sha",
                "reviewed_utc": "2026-12-28T18:10:00Z",
                "review_ref": "synthetic#L3",
                "evidence": "same string, different revision kind",
            }
        ]
        record = migrate_bundle(bundle, migrated_utc=MIGRATED_UTC)[0]
        self.assertEqual(record["reviewed_revision"]["status"], "reviewed_stale")
        self.assertFalse(record["reviewed_revision"]["head_match"])

    def test_current_head_uses_latest_candidate_snapshot_in_both_orders(self):
        snapshots = [
            candidate(
                102,
                head_sha="def456",
                observed_utc="2026-12-28T18:10:00Z",
            ),
            candidate(
                102,
                head_sha="new",
                observed_utc="2026-12-28T18:15:00Z",
            ),
        ]
        review = {
            "key": f"pr:{REPO}#102",
            "status": "reviewed",
            "revision": "def456",
            "revision_kind": "pr_head_sha",
            "reviewed_utc": "2026-12-28T18:10:00Z",
            "review_ref": "synthetic#L1",
            "evidence": "review of the older snapshot",
        }
        for order in (snapshots, list(reversed(snapshots))):
            bundle = minimal_bundle(order)
            bundle["review_records"] = [copy.deepcopy(review)]
            record = migrate_bundle(bundle, migrated_utc=MIGRATED_UTC)[0]
            self.assertEqual(record["current_head"]["status"], "known")
            self.assertEqual(record["current_head"]["revision"], "new")
            self.assertEqual(record["reviewed_revision"]["status"], "reviewed_stale")
            self.assertFalse(record["reviewed_revision"]["head_match"])

    def test_conflicting_candidate_heads_at_same_time_are_unknown(self):
        bundle = minimal_bundle(
            [
                candidate(
                    102,
                    head_sha="H1",
                    observed_utc="2026-12-28T18:15:00Z",
                ),
                candidate(
                    102,
                    head_sha="H2",
                    observed_utc="2026-12-28T18:15:00Z",
                ),
            ]
        )
        bundle["review_records"] = [
            {
                "key": f"pr:{REPO}#102",
                "status": "reviewed",
                "revision": "H1",
                "revision_kind": "pr_head_sha",
                "reviewed_utc": "2026-12-28T18:10:00Z",
                "review_ref": "synthetic#L2",
                "evidence": "review while the latest snapshot is ambiguous",
            }
        ]
        record = migrate_bundle(bundle, migrated_utc=MIGRATED_UTC)[0]
        self.assertEqual(record["current_head"]["status"], "unknown")
        self.assertEqual(record["reviewed_revision"]["status"], "reviewed_head_unknown")
        self.assertIsNone(record["reviewed_revision"]["head_match"])

    def test_latest_snapshot_without_head_makes_current_head_unknown_in_both_orders(self):
        snapshots = [
            candidate(
                102,
                head_sha="def456",
                observed_utc="2026-12-28T18:10:00Z",
            ),
            candidate(
                102,
                observed_utc="2026-12-28T18:15:00Z",
                change="updated",
            ),
        ]
        review = {
            "key": f"pr:{REPO}#102",
            "status": "reviewed",
            "revision": "def456",
            "revision_kind": "pr_head_sha",
            "reviewed_utc": "2026-12-28T18:10:00Z",
            "review_ref": "synthetic#L3",
            "evidence": "review of def456 before the changed snapshot",
        }
        for order in (snapshots, list(reversed(snapshots))):
            bundle = minimal_bundle(order)
            bundle["review_records"] = [copy.deepcopy(review)]
            record = migrate_bundle(bundle, migrated_utc=MIGRATED_UTC)[0]
            self.assertEqual(record["current_head"]["status"], "unknown")
            self.assertEqual(
                record["reviewed_revision"]["status"], "reviewed_head_unknown"
            )
            self.assertEqual(record["reviewed_revision"]["revision"], "def456")
            self.assertIsNone(record["reviewed_revision"]["head_match"])
            self.assertEqual(len(record["reviewed_revision"]["history"]), 1)
            self.assertEqual(
                record["reviewed_revision"]["history"][0]["revision"], "def456"
            )
            self.assertIsNone(
                record["reviewed_revision"]["history"][0]["head_match"]
            )
            self.assertEqual(validate_record(record), [])

    def test_untimed_head_agreement_and_conflict_in_both_orders(self):
        when = "2026-12-28T18:10:00Z"
        for head in ("H1", "H2"):
            snapshots = [candidate(102, head_sha="H1", observed_utc=when),
                         candidate(102, head_sha=head)]
            for order in (snapshots, snapshots[::-1]):
                bundle = minimal_bundle(order)
                bundle["upstream"].pop("checked_utc", None)
                record = migrate_bundle(bundle, migrated_utc=MIGRATED_UTC)[0]
                current = record["current_head"]
                self.assertEqual(current["status"], "known" if head == "H1" else "unknown")
                self.assertEqual(current["observed_utc"], when if head == "H1" else None)
                self.assertEqual(validate_record(record), [])

    def test_untimed_latest_snapshot_without_head_is_not_hidden_by_timed_head(self):
        snapshots = [
            candidate(
                102,
                head_sha="H1",
                observed_utc="2026-12-28T18:10:00Z",
            ),
            candidate(
                102,
                updated="2026-12-28T18:15:00Z",
                change="updated",
            ),
        ]
        review = {
            "key": f"pr:{REPO}#102",
            "status": "reviewed",
            "revision": "H1",
            "revision_kind": "pr_head_sha",
            "reviewed_utc": "2026-12-28T18:10:00Z",
            "review_ref": "synthetic#L5",
            "evidence": "review of H1 before the untimed changed snapshot",
        }
        for order in (snapshots, list(reversed(snapshots))):
            bundle = minimal_bundle(order)
            bundle["upstream"].pop("checked_utc", None)
            bundle["review_records"] = [copy.deepcopy(review)]
            record = migrate_bundle(bundle, migrated_utc=MIGRATED_UTC)[0]
            self.assertEqual(record["current_head"]["status"], "unknown")
            self.assertEqual(
                record["reviewed_revision"]["status"], "reviewed_head_unknown"
            )
            self.assertEqual(record["reviewed_revision"]["revision"], "H1")
            self.assertEqual(len(record["reviewed_revision"]["history"]), 1)
            self.assertEqual(
                record["reviewed_revision"]["history"][0]["revision"], "H1"
            )
            self.assertEqual(validate_record(record), [])

    def test_updated_is_not_observation_time_for_current_head(self):
        bundle = minimal_bundle(
            [
                candidate(
                    102,
                    head_sha="H1",
                    updated="2026-12-28T18:10:00Z",
                ),
                candidate(
                    102,
                    head_sha="H2",
                    updated="2026-12-28T18:15:00Z",
                ),
            ]
        )
        bundle["review_records"] = [
            {
                "key": f"pr:{REPO}#102",
                "status": "reviewed",
                "revision": "H1",
                "revision_kind": "pr_head_sha",
                "reviewed_utc": "2026-12-28T18:10:00Z",
                "review_ref": "synthetic#L4",
                "evidence": "review while only upstream updated differs",
            }
        ]
        record = migrate_bundle(bundle, migrated_utc=MIGRATED_UTC)[0]
        self.assertEqual(record["current_head"]["status"], "unknown")
        self.assertEqual(record["reviewed_revision"]["status"], "reviewed_head_unknown")

    def test_earliest_known_ignores_unrelated_digest_and_index_dates(self):
        earlier = "2026-12-28T18:00:00Z"
        later = "2026-12-28T18:30:00Z"
        bundle = minimal_bundle(
            [
                candidate(401, updated=later, observed_utc=later),
                candidate(402, updated=later, observed_utc=later),
            ]
        )
        bundle["triage_digest"] = {
            "path": "fleet/research/signal-pipeline-20261228/REPORT.md",
            "revision": "synthetic",
            "published_utc": earlier,
            "entries": [
                {
                    "key": f"pr:{REPO}#401",
                    "line": 1,
                    "evidence": "only 401 is mentioned",
                }
            ],
        }
        bundle["idea_index"] = {
            "path": "fleet/research/IDEA-INDEX.md",
            "revision": "synthetic",
            "observed_utc": earlier,
            "entries": [
                {
                    "key": f"pr:{REPO}#401",
                    "line": 2,
                    "evidence": "only 401 is mentioned",
                }
            ],
        }
        records = by_key(migrate_bundle(bundle, migrated_utc=MIGRATED_UTC))
        self.assertEqual(
            records[f"pr:{REPO}#401"]["earliest_known"]["utc"], earlier
        )
        self.assertEqual(
            records[f"pr:{REPO}#402"]["earliest_known"]["utc"], later
        )

    def test_explicit_review_requires_evidence(self):
        bundle = minimal_bundle(
            [candidate(303, updated="2026-12-28T18:00:00Z")],
            seen={"303": "2026-12-28T18:00:00Z"},
        )
        bundle["review_records"] = [
            {
                "key": f"pr:{REPO}#303",
                "status": "reviewed",
                "revision": "H1",
                "revision_kind": "pr_head_sha",
                "reviewed_utc": "2026-12-28T18:10:00Z",
                "review_ref": "synthetic#L4",
            }
        ]
        with self.assertRaisesRegex(ValueError, "requires non-empty evidence"):
            migrate_bundle(bundle, migrated_utc=MIGRATED_UTC)

    def test_explicit_review_requires_revision_kind(self):
        bundle = minimal_bundle(
            [candidate(304, updated="2026-12-28T18:00:00Z")],
            seen={"304": "2026-12-28T18:00:00Z"},
        )
        bundle["review_records"] = [
            {
                "key": f"pr:{REPO}#304",
                "status": "reviewed",
                "revision": "H1",
                "reviewed_utc": "2026-12-28T18:10:00Z",
                "review_ref": "synthetic#L5",
                "evidence": "missing kind",
            }
        ]
        with self.assertRaisesRegex(ValueError, "requires revision_kind"):
            migrate_bundle(bundle, migrated_utc=MIGRATED_UTC)

    def test_explicit_review_without_revision_becomes_revision_unknown(self):
        bundle = minimal_bundle(
            [candidate(305, updated="2026-12-28T18:00:00Z")],
            seen={"305": "2026-12-28T18:00:00Z"},
        )
        bundle["review_records"] = [
            {
                "key": f"pr:{REPO}#305",
                "status": "reviewed",
                "reviewed_utc": "2026-12-28T18:10:00Z",
                "review_ref": "synthetic#L6",
                "evidence": "review without revision",
            }
        ]
        record = migrate_bundle(bundle, migrated_utc=MIGRATED_UTC)[0]
        self.assertEqual(
            record["reviewed_revision"]["status"], "reviewed_revision_unknown"
        )

    def test_fields_are_independent(self):
        records = by_key(migrate_fixture())
        r101 = records[f"pr:{REPO}#101"]
        self.assertEqual(r101["first_observed"]["status"], "unknown")
        self.assertEqual(r101["prior_mention"]["status"], "present")
        self.assertEqual(r101["reviewed_revision"]["status"], "unknown")
        r102 = records[f"pr:{REPO}#102"]
        self.assertEqual(r102["first_observed"]["status"], "known")
        self.assertEqual(r102["prior_mention"]["status"], "absent")
        self.assertEqual(r102["reviewed_revision"]["status"], "reviewed")
        r103 = records[f"pr:{REPO}#103"]
        self.assertEqual(r103["first_observed"]["status"], "unknown")
        self.assertEqual(r103["prior_mention"]["status"], "present")
        self.assertEqual(r103["reviewed_revision"]["status"], "reviewed")
        r104 = records[f"pr:{REPO}#104"]
        self.assertEqual(r104["first_observed"]["status"], "unknown")
        self.assertEqual(r104["prior_mention"]["status"], "absent")
        self.assertEqual(r104["reviewed_revision"]["status"], "unknown")

    def test_unknown_dates_are_null_not_strings(self):
        records = migrate_fixture()
        for record in records:
            for path in (
                ("earliest_known", "utc"),
                ("first_observed", "utc"),
                ("current_head", "observed_utc"),
                ("prior_mention", "first_mentioned_utc"),
                ("reviewed_revision", "reviewed_utc"),
                ("crawler_snapshot", "latest_updated_utc"),
            ):
                value = record[path[0]][path[1]]
                if value is not None:
                    self.assertIsInstance(value, str)
                    self.assertNotIn(value.lower(), {"unknown", "n/a", "none", ""})
        r101 = by_key(records)[f"pr:{REPO}#101"]
        self.assertIsNone(r101["first_observed"]["utc"])
        self.assertIsNone(r101["reviewed_revision"]["reviewed_utc"])

    def test_unknown_fields_audit(self):
        records = by_key(migrate_fixture())
        self.assertEqual(
            set(records[f"pr:{REPO}#101"]["migration"]["unknown_fields"]),
            {
                "first_observed.utc",
                "current_head.revision",
                "reviewed_revision.revision",
                "reviewed_revision.reviewed_utc",
                "reviewed_revision.review_ref",
            },
        )
        self.assertEqual(
            set(records[f"pr:{REPO}#102"]["migration"]["unknown_fields"]),
            {"prior_mention.first_mentioned_utc"},
        )
        self.assertIn(
            "reviewed_revision.revision",
            records[f"pr:{REPO}#106"]["migration"]["unknown_fields"],
        )
        self.assertNotIn(
            "reviewed_revision.revision",
            records[f"pr:{REPO}#107"]["migration"]["unknown_fields"],
        )

    def test_migrated_utc_defaults_to_bundle_fixed_value(self):
        records = migrate_bundle(load_bundle())
        for record in records:
            self.assertEqual(record["migration"]["migrated_utc"], MIGRATED_UTC)

    def test_migrate_file_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "out.json"
            result = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "r37_provenance.py"),
                    "--input",
                    str(FIXTURE),
                    "--output",
                    str(output),
                    "--migrated-utc",
                    MIGRATED_UTC,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.stdout, "")
            records = json.loads(output.read_text())
            self.assertEqual(len(records), 9)
            self.assertEqual(records[0]["migration"]["migrated_utc"], MIGRATED_UTC)

    def test_byte_repeatability_with_fixed_migrated_utc(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first.json"
            second = Path(tmp) / "second.json"
            migrate_file(FIXTURE, first, migrated_utc=MIGRATED_UTC)
            migrate_file(FIXTURE, second, migrated_utc=MIGRATED_UTC)
            self.assertEqual(first.read_bytes(), second.read_bytes())


class R37ValidationTests(unittest.TestCase):
    def test_validate_record_accepts_fixture(self):
        for record in migrate_fixture():
            self.assertEqual(validate_record(record), [])

    def test_validate_record_rejects_first_known_with_null_utc(self):
        record = copy.deepcopy(migrate_fixture()[0])
        record["first_observed"].update({"status": "known", "utc": None})
        errors = validate_record(record)
        self.assertTrue(any("first_observed known requires utc" in error for error in errors))

    def test_validate_record_rejects_prior_present_without_sources(self):
        record = copy.deepcopy(migrate_fixture()[0])
        record["prior_mention"].update({"status": "present", "present": True, "sources": []})
        errors = validate_record(record)
        self.assertTrue(any("prior_mention present requires" in error for error in errors))

    def test_validate_record_rejects_absent_with_empty_checked_sources(self):
        record = copy.deepcopy(migrate_fixture()[3])
        record["prior_mention"].update(
            {
                "status": "absent",
                "present": False,
                "sources": [],
                "checked_sources": [],
            }
        )
        errors = validate_record(record)
        self.assertTrue(
            any("absent requires non-empty checked_sources" in error for error in errors)
        )

    def test_validate_record_rejects_reviewed_with_empty_revision(self):
        record = copy.deepcopy(migrate_fixture()[1])
        record["reviewed_revision"].update(
            {"status": "reviewed", "revision": "", "head_match": True}
        )
        errors = validate_record(record)
        self.assertTrue(any("reviewed status requires revision" in error for error in errors))

    def test_validate_record_rejects_reviewed_with_unknown_kind(self):
        record = copy.deepcopy(migrate_fixture()[1])
        record["reviewed_revision"].update(
            {"status": "reviewed", "revision_kind": "unknown", "head_match": True}
        )
        errors = validate_record(record)
        self.assertTrue(
            any("reviewed status requires known revision_kind" in error for error in errors)
        )

    def test_validate_record_rejects_reviewed_without_evidence(self):
        record = copy.deepcopy(migrate_fixture()[1])
        record["reviewed_revision"].update({"evidence": None})
        errors = validate_record(record)
        self.assertTrue(any("reviewed status requires evidence" in error for error in errors))

    def test_validate_record_rejects_reviewed_without_review_ref(self):
        record = copy.deepcopy(migrate_fixture()[1])
        record["reviewed_revision"].update({"review_ref": None})
        errors = validate_record(record)
        self.assertTrue(any("reviewed status requires review_ref" in error for error in errors))

    def test_validate_record_rejects_reviewed_head_match_false(self):
        record = copy.deepcopy(migrate_fixture()[1])
        record["reviewed_revision"].update({"head_match": False})
        errors = validate_record(record)
        self.assertTrue(
            any("reviewed status requires head_match=true" in error for error in errors)
        )

    def test_validate_record_rejects_stale_head_match_true(self):
        record = copy.deepcopy(migrate_fixture()[6])
        record["reviewed_revision"].update({"head_match": True})
        errors = validate_record(record)
        self.assertTrue(
            any("reviewed_stale requires head_match=false" in error for error in errors)
        )

    def test_validate_record_recomputes_head_match_from_current_head(self):
        record = copy.deepcopy(by_key(migrate_fixture())[f"pr:{REPO}#102"])
        record["current_head"]["revision"] = "mutated-head"
        errors = validate_record(record)
        self.assertTrue(
            any(
                "reviewed_revision.head_match does not match current_head" in error
                for error in errors
            )
        )

    def test_validate_record_recomputes_history_head_match(self):
        record = copy.deepcopy(by_key(migrate_fixture())[f"pr:{REPO}#102"])
        record["reviewed_revision"]["history"][0]["head_match"] = False
        errors = validate_record(record)
        self.assertTrue(
            any(
                "review history head_match does not match current_head" in error
                for error in errors
            )
        )

    def test_validate_record_rejects_unknown_review_with_revision(self):
        record = copy.deepcopy(migrate_fixture()[3])
        record["reviewed_revision"].update({"revision": "H1"})
        errors = validate_record(record)
        self.assertTrue(any("unknown review requires null revision" in error for error in errors))

    def test_validate_record_rejects_invalid_change(self):
        record = copy.deepcopy(migrate_fixture()[0])
        record["crawler_snapshot"]["change"] = "bogus"
        errors = validate_record(record)
        self.assertTrue(any("crawler_snapshot.change invalid" in error for error in errors))

    def test_validate_record_accepts_change_unknown(self):
        record = by_key(migrate_fixture())[f"pr:{REPO}#106"]
        self.assertEqual(record["crawler_snapshot"]["change"], "unknown")
        self.assertEqual(validate_record(record), [])

    def test_validate_record_rejects_unknown_date_string(self):
        record = copy.deepcopy(migrate_fixture()[0])
        record["first_observed"]["utc"] = "unknown"
        errors = validate_record(record)
        self.assertTrue(any("invalid RFC3339" in error for error in errors))

    def test_validate_record_rejects_extra_top_level_field(self):
        record = copy.deepcopy(migrate_fixture()[0])
        record["extra"] = True
        errors = validate_record(record)
        self.assertTrue(any("top-level keys" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
