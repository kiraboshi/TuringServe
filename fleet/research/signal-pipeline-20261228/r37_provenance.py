"""R37 offline provenance schema and migration fixture.

This module migrates a synthetic legacy queue bundle into records that keep
earliest known timestamp, true first observation, current head, prior mention,
and reviewed revision as separate fields. It is offline and stdlib-only: no
network, no live state, no service changes. Unknown historical values stay
null; they are never inferred from GitHub updated_at, snapshot deltas, scan
times, or digest publication times. A mention with an artifact revision is not
review evidence.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = "queue-provenance-v1"
KEY_RE = re.compile(r"^(pr|issue):([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)#([1-9][0-9]*)$")
URL_RE = re.compile(
    r"^https://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/(pull|issues)/([1-9][0-9]*)/?$"
)
MENTION_SOURCES = {
    "legacy_state",
    "triage_digest",
    "idea_index",
    "social_queue",
    "explicit_record",
    "other",
}
REVIEW_STATUSES = {
    "reviewed",
    "reviewed_stale",
    "reviewed_head_unknown",
    "reviewed_revision_unknown",
    "not_reviewed",
    "unknown",
}
REVISION_KINDS = {
    "pr_head_sha",
    "pr_updated_at",
    "digest_commit",
    "index_revision",
    "unknown",
}
HEAD_KINDS = {"pr_head_sha", "pr_updated_at"}
CHANGE_VALUES = {None, "first_seen", "updated", "unchanged", "unknown"}
STATE_VALUES = {None, "open", "closed"}


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc(value, field: str):
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field}: expected RFC3339 timestamp or null")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field}: invalid RFC3339 timestamp {value!r}") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{field}: timestamp must include a UTC offset")
    return parsed.astimezone(timezone.utc)


def _check_utc(value, field: str):
    _parse_utc(value, field)
    return value


def _sort_key_instant(value, index=0):
    instant = _parse_utc(value, "timestamp")
    if instant is None:
        return (1, datetime.max.replace(tzinfo=timezone.utc), index)
    return (0, instant, index)


def _nullable_string(value):
    return value is None or isinstance(value, str)


def _nonempty_string(value):
    return isinstance(value, str) and bool(value.strip())


def _parse_key(key: str):
    if not isinstance(key, str):
        raise ValueError("key must be a string")
    match = KEY_RE.match(key)
    if not match:
        raise ValueError(f"invalid key {key!r}; expected pr:repo#n or issue:repo#n")
    kind = "pull" if match.group(1) == "pr" else "issue"
    return kind, match.group(2), int(match.group(3))


def _key_from_url(url: str):
    if not isinstance(url, str):
        raise ValueError("url must be a string")
    match = URL_RE.match(url)
    if not match:
        raise ValueError(f"unsupported GitHub URL {url!r}")
    repo, endpoint, number = match.groups()
    kind = "pull" if endpoint == "pull" else "issue"
    prefix = "pr" if kind == "pull" else "issue"
    return f"{prefix}:{repo}#{number}", kind, repo, int(number)


def _candidate_identity(candidate: dict, default_repo=None):
    if "key" in candidate:
        key = candidate["key"]
        kind, repo, number = _parse_key(key)
        return key, kind, repo, number
    if candidate.get("url"):
        return _key_from_url(candidate["url"])
    repo = candidate.get("repo") or default_repo
    number = candidate.get("number")
    kind = candidate.get("kind", "pull")
    if not repo or type(number) is not int or number <= 0:
        raise ValueError("candidate needs key, url, or repo+number")
    if kind not in ("pull", "issue"):
        raise ValueError(f"invalid candidate kind {kind!r}")
    prefix = "pr" if kind == "pull" else "issue"
    return f"{prefix}:{repo}#{number}", kind, repo, number


def _entry_identity(entry: dict, default_repo=None):
    if "key" in entry:
        key = entry["key"]
        kind, repo, number = _parse_key(key)
        return key, kind, repo, number
    if entry.get("url"):
        return _key_from_url(entry["url"])
    repo = entry.get("repo") or default_repo
    number = entry.get("number")
    kind = entry.get("kind", "pull")
    if not repo or type(number) is not int or number <= 0:
        raise ValueError("mention entry needs key, url, or repo+number")
    if kind not in ("pull", "issue"):
        raise ValueError(f"invalid mention kind {kind!r}")
    prefix = "pr" if kind == "pull" else "issue"
    return f"{prefix}:{repo}#{number}", kind, repo, number


def _legacy_keys(legacy_state):
    if legacy_state is None:
        return None
    if isinstance(legacy_state, list):
        return set(legacy_state)
    if not isinstance(legacy_state, dict):
        raise ValueError("legacy_state must be an object or list")
    keys = legacy_state.get("seen_keys", [])
    if isinstance(keys, dict):
        return set(keys)
    if isinstance(keys, list):
        return set(keys)
    raise ValueError("legacy_state.seen_keys must be a list or object")


def _section_entries(section):
    if section is None:
        return None
    if isinstance(section, list):
        return section
    if not isinstance(section, dict):
        raise ValueError("section must be an object or list")
    entries = section.get("entries", [])
    if not isinstance(entries, list):
        raise ValueError("section.entries must be a list")
    return entries


def _section_revision(section):
    if not isinstance(section, dict):
        return None
    return section.get("revision") or section.get("commit") or section.get("ref")


def _section_observed(section):
    if not isinstance(section, dict):
        return None
    return (
        section.get("published_utc")
        or section.get("observed_utc")
        or section.get("checked_utc")
    )


def _section_ref(section, fallback: str):
    if isinstance(section, dict):
        return section.get("path") or section.get("ref") or fallback
    return fallback


def _line_ref(section, entry, fallback: str):
    path = entry.get("path")
    if path is None and isinstance(section, dict):
        path = section.get("path") or section.get("ref")
    path = path or fallback
    line = entry.get("line")
    return f"{path}#L{line}" if line is not None else path


def _coverage_source(source, ref, revision, checked_utc, scope):
    if source not in MENTION_SOURCES:
        source = "other"
    return {
        "source": source,
        "ref": ref,
        "revision": revision,
        "checked_utc": _check_utc(checked_utc, "coverage.checked_utc"),
        "scope": scope,
    }


def _build_coverage(bundle):
    sections = []
    legacy_state = bundle.get("legacy_state")
    if legacy_state is not None:
        scope = "seen_keys only; no per-key timestamp"
        if isinstance(legacy_state, dict) and legacy_state.get("last_run_iso"):
            scope += f"; last_run_iso={legacy_state['last_run_iso']}"
        sections.append(
            _coverage_source(
                "legacy_state",
                "fleet/research/state.json#seen_keys",
                None,
                None,
                scope,
            )
        )
    digest = bundle.get("triage_digest")
    if digest is not None:
        sections.append(
            _coverage_source(
                "triage_digest",
                _section_ref(digest, "triage_digest"),
                _section_revision(digest),
                _section_observed(digest),
                "entries only; mention is not review evidence",
            )
        )
    idea_index = bundle.get("idea_index")
    if idea_index is not None:
        sections.append(
            _coverage_source(
                "idea_index",
                _section_ref(idea_index, "IDEA-INDEX.md"),
                _section_revision(idea_index),
                _section_observed(idea_index),
                "entries only; mention is not review evidence",
            )
        )
    social_queue = bundle.get("social_queue")
    if social_queue is not None:
        sections.append(
            _coverage_source(
                "social_queue",
                _section_ref(social_queue, "social_queue"),
                _section_revision(social_queue),
                _section_observed(social_queue),
                "entries only",
            )
        )
    explicit_prior = bundle.get("prior_mentions") or {}
    if explicit_prior:
        sections.append(
            _coverage_source(
                "explicit_record",
                "bundle.prior_mentions",
                None,
                None,
                "explicit entries only",
            )
        )

    explicit_checked = bundle.get("checked_sources")
    if explicit_checked is not None:
        if not isinstance(explicit_checked, list) or any(
            not isinstance(item, str) for item in explicit_checked
        ):
            raise ValueError("checked_sources must be a list of strings")
        names = list(dict.fromkeys(explicit_checked))
    else:
        names = list(dict.fromkeys(source["source"] for source in sections))

    by_name = {source["source"]: source for source in sections}
    sources = []
    for name in names:
        if name in by_name:
            sources.append(by_name[name])
        else:
            sources.append(
                _coverage_source(
                    name,
                    None,
                    None,
                    None,
                    "declared by bundle.checked_sources",
                )
            )
    complete = bundle.get("coverage_complete", False)
    if not isinstance(complete, bool):
        raise ValueError("coverage_complete must be a boolean")
    note = bundle.get("coverage_note") or "absent means absent from these sources only"
    return {"sources": sources, "complete": complete, "note": note}, names


def _mention_source(source, ref, revision, observed_utc, evidence):
    if source not in MENTION_SOURCES:
        source = "other"
    return {
        "source": source,
        "ref": ref,
        "revision": revision,
        "observed_utc": _check_utc(observed_utc, "mention_source.observed_utc"),
        "evidence": evidence,
    }


def _collect_mentions(key, bundle, candidate, checked_names):
    explicit = bundle.get("prior_mentions") or {}
    if not isinstance(explicit, dict):
        raise ValueError("prior_mentions must be an object keyed by artifact key")
    sources = []
    for item in explicit.get(key, []):
        if not isinstance(item, dict):
            raise ValueError("prior_mentions entries must be objects")
        sources.append(
            _mention_source(
                item.get("source", "explicit_record"),
                item.get("ref"),
                item.get("revision"),
                item.get("observed_utc"),
                item.get("evidence"),
            )
        )

    legacy_state = bundle.get("legacy_state")
    legacy_keys = _legacy_keys(legacy_state)
    if legacy_keys is not None and key in legacy_keys:
        sources.append(
            _mention_source(
                "legacy_state",
                "fleet/research/state.json#seen_keys",
                None,
                None,
                "key present in legacy seen_keys; no per-key timestamp",
            )
        )
    elif legacy_keys is None and candidate.get("prior_discovery") is True:
        sources.append(
            _mention_source(
                "legacy_state",
                "upstream.candidate.prior_discovery",
                None,
                None,
                "candidate flag true; legacy index was not supplied",
            )
        )

    digest = bundle.get("triage_digest")
    digest_entries = _section_entries(digest)
    if digest_entries is not None:
        for entry in digest_entries:
            if _entry_identity(entry, bundle.get("repo"))[0] == key:
                sources.append(
                    _mention_source(
                        "triage_digest",
                        _line_ref(digest, entry, "triage_digest"),
                        entry.get("artifact_revision")
                        or entry.get("revision")
                        or _section_revision(digest),
                        entry.get("observed_utc") or _section_observed(digest),
                        entry.get("evidence") or "key present in triage digest",
                    )
                )

    idea_index = bundle.get("idea_index")
    index_entries = _section_entries(idea_index)
    if index_entries is not None:
        for entry in index_entries:
            if _entry_identity(entry, bundle.get("repo"))[0] == key:
                sources.append(
                    _mention_source(
                        "idea_index",
                        _line_ref(idea_index, entry, "IDEA-INDEX.md"),
                        entry.get("revision") or _section_revision(idea_index),
                        entry.get("observed_utc") or _section_observed(idea_index),
                        entry.get("evidence") or "key present in idea index",
                    )
                )

    social_queue = bundle.get("social_queue")
    social_entries = _section_entries(social_queue)
    if social_entries is not None:
        for entry in social_entries:
            if _entry_identity(entry, bundle.get("repo"))[0] == key:
                sources.append(
                    _mention_source(
                        "social_queue",
                        _line_ref(social_queue, entry, "social_queue"),
                        entry.get("revision") or _section_revision(social_queue),
                        entry.get("observed_utc") or _section_observed(social_queue),
                        entry.get("evidence") or "key present in social queue",
                    )
                )

    if sources:
        status = "present"
        present = True
        evidence = "found in " + ", ".join(sorted({item["source"] for item in sources}))
    elif checked_names:
        status = "absent"
        present = False
        evidence = "not found in supplied checked_sources: " + ", ".join(checked_names)
    else:
        status = "unknown"
        present = None
        evidence = "no prior-mention sources supplied"

    explicit_first_mentioned = bundle.get("first_mentioned_utc") or {}
    if not isinstance(explicit_first_mentioned, dict):
        raise ValueError("first_mentioned_utc must be an object keyed by artifact key")
    first_mentioned = _check_utc(
        explicit_first_mentioned.get(key), "prior_mention.first_mentioned_utc"
    )

    return {
        "status": status,
        "present": present,
        "sources": sources,
        "checked_sources": checked_names,
        "first_mentioned_utc": first_mentioned,
        "evidence": evidence,
    }


def _normalize_review(record: dict):
    if not isinstance(record, dict):
        raise ValueError("review record must be an object")
    status = record.get("status", "reviewed")
    if status not in REVIEW_STATUSES:
        raise ValueError(f"invalid review status {status!r}")
    revision = record.get("revision") or record.get("artifact_revision")
    revision_kind = (
        record.get("revision_kind")
        or record.get("artifact_revision_kind")
        or "unknown"
    )
    if revision_kind not in REVISION_KINDS:
        raise ValueError(f"invalid revision kind {revision_kind!r}")
    reviewed_utc = _check_utc(record.get("reviewed_utc"), "reviewed_revision.reviewed_utc")
    review_ref = record.get("review_ref") or record.get("ref")
    reviewer = record.get("reviewer")
    evidence = record.get("evidence")
    if status == "reviewed" and not revision:
        status = "reviewed_revision_unknown"
    if status in ("reviewed", "reviewed_revision_unknown"):
        if not _nonempty_string(evidence):
            raise ValueError("explicit review record requires non-empty evidence")
        if not _nonempty_string(review_ref):
            raise ValueError("explicit review record requires non-empty review_ref")
        if status == "reviewed" and revision_kind == "unknown":
            raise ValueError("explicit review record with revision requires revision_kind")
    if status == "not_reviewed":
        if not _nonempty_string(evidence):
            raise ValueError("not_reviewed record requires non-empty evidence")
        revision = None
        revision_kind = "unknown"
    elif status != "reviewed":
        revision = None
        revision_kind = "unknown"
    return {
        "status": status,
        "revision": revision,
        "revision_kind": revision_kind if revision else "unknown",
        "reviewed_utc": reviewed_utc,
        "review_ref": review_ref,
        "reviewer": reviewer,
        "evidence": evidence,
    }


def _head_match(entry, current_head):
    if entry["revision"] is None:
        return None
    if current_head["status"] != "known":
        return None
    return (
        entry["revision"] == current_head["revision"]
        and entry["revision_kind"] == current_head["revision_kind"]
    )


def _recompute_head_match(revision, revision_kind, current_head):
    if not _nonempty_string(revision):
        return None
    if not isinstance(current_head, dict) or current_head.get("status") != "known":
        return None
    return (
        revision == current_head.get("revision")
        and revision_kind == current_head.get("revision_kind")
    )


def _collect_review(key, bundle, current_head):
    records = bundle.get("review_records") or []
    if not isinstance(records, list):
        raise ValueError("review_records must be a list")
    matching = []
    for record in records:
        if _entry_identity(record, bundle.get("repo"))[0] == key:
            matching.append(_normalize_review(record))

    history_entries = [
        record
        for record in matching
        if record["status"] in ("reviewed", "reviewed_revision_unknown")
    ]
    indexed = list(enumerate(history_entries))
    indexed.sort(key=lambda pair: _sort_key_instant(pair[1]["reviewed_utc"], pair[0]))
    history = [
        {
            "revision": entry["revision"],
            "revision_kind": entry["revision_kind"],
            "reviewed_utc": entry["reviewed_utc"],
            "review_ref": entry["review_ref"],
            "reviewer": entry["reviewer"],
            "evidence": entry["evidence"],
            "head_match": _head_match(entry, current_head),
        }
        for _, entry in indexed
    ]

    if history_entries:
        latest = indexed[-1][1]
        head_match = _head_match(latest, current_head)
        if latest["revision"] is None:
            status = "reviewed_revision_unknown"
            head_match = None
        elif current_head["status"] != "known":
            status = "reviewed_head_unknown"
            head_match = None
        elif head_match is True:
            status = "reviewed"
        else:
            status = "reviewed_stale"
        return {
            "status": status,
            "revision": latest["revision"],
            "revision_kind": latest["revision_kind"],
            "reviewed_utc": latest["reviewed_utc"],
            "review_ref": latest["review_ref"],
            "reviewer": latest["reviewer"],
            "evidence": latest["evidence"],
            "head_match": head_match,
            "history": history,
        }

    if matching:
        not_reviewed = [record for record in matching if record["status"] == "not_reviewed"]
        if not_reviewed:
            latest = not_reviewed[-1]
            return {
                "status": "not_reviewed",
                "revision": None,
                "revision_kind": "unknown",
                "reviewed_utc": latest["reviewed_utc"],
                "review_ref": latest["review_ref"],
                "reviewer": latest["reviewer"],
                "evidence": latest["evidence"],
                "head_match": None,
                "history": [],
            }

    not_reviewed = bundle.get("not_reviewed") or []
    if not isinstance(not_reviewed, list):
        raise ValueError("not_reviewed must be a list")
    if key in not_reviewed:
        return {
            "status": "not_reviewed",
            "revision": None,
            "revision_kind": "unknown",
            "reviewed_utc": None,
            "review_ref": None,
            "reviewer": None,
            "evidence": "explicitly recorded as not reviewed",
            "head_match": None,
            "history": [],
        }

    return {
        "status": "unknown",
        "revision": None,
        "revision_kind": "unknown",
        "reviewed_utc": None,
        "review_ref": None,
        "reviewer": None,
        "evidence": "no explicit review record supplied; mentions are not review evidence",
        "head_match": None,
        "history": [],
    }


def _first_observed(key, bundle, candidate):
    explicit = bundle.get("first_observed") or {}
    if not isinstance(explicit, dict):
        raise ValueError("first_observed must be an object keyed by artifact key")
    item = explicit.get(key)
    if item is None and candidate is not None:
        item = candidate.get("first_observed")
        if item is None and candidate.get("first_observed_utc") is not None:
            item = {"utc": candidate["first_observed_utc"], "source": "explicit_record"}
    if isinstance(item, str):
        item = {"utc": item, "source": "explicit_record"}
    if item is not None:
        if not isinstance(item, dict):
            raise ValueError("first_observed entry must be an object or timestamp")
        utc = _check_utc(item.get("utc"), "first_observed.utc")
        source = item.get("source") or ("explicit_record" if utc else "unknown")
        if source not in ("crawler_poll", "explicit_record", "legacy_migration", "unknown"):
            raise ValueError(f"invalid first_observed source {source!r}")
        return {
            "status": "known" if utc else "unknown",
            "utc": utc,
            "source": source,
            "evidence": item.get("evidence"),
        }
    return {
        "status": "unknown",
        "utc": None,
        "source": "legacy_migration",
        "evidence": "legacy upstream snapshot has no first-sighting field; seen stores latest GitHub updated_at",
    }


def _candidate_head_observation(candidate, upstream):
    revision = candidate.get("head_sha") or candidate.get("head_revision")
    kind = candidate.get("head_revision_kind") or "pr_head_sha"
    if revision and kind not in HEAD_KINDS:
        raise ValueError(f"invalid candidate head revision kind {kind!r}")
    return {
        "revision": revision,
        "revision_kind": kind if revision else "unknown",
        "observed_utc": candidate.get("observed_utc")
        or upstream.get("checked_utc"),
        "source": "crawler_snapshot",
        "evidence": "candidate head_sha/head_revision"
        if revision
        else "candidate snapshot has no head revision",
    }


def _latest_candidate_head(candidates, upstream):
    observations = []
    for index, candidate in enumerate(candidates):
        observation = _candidate_head_observation(candidate, upstream)
        if observation is not None:
            observations.append((index, observation))
    if not observations:
        return None

    timed = [
        (index, observation)
        for index, observation in observations
        if observation["observed_utc"] is not None
    ]
    untimed = [
        (index, observation)
        for index, observation in observations
        if observation["observed_utc"] is None
    ]
    if timed:
        latest_instant = max(
            _parse_utc(observation["observed_utc"], "candidate head observed_utc")
            for _, observation in timed
        )
        latest = [
            (index, observation)
            for index, observation in timed
            if _parse_utc(
                observation["observed_utc"], "candidate head observed_utc"
            )
            == latest_instant
        ]
        # An untimed snapshot cannot be ordered against timed ones. Treat it as
        # potentially latest so a missing or conflicting head is never hidden
        # behind an earlier timed snapshot.
        latest.extend(untimed)
    else:
        latest = observations

    if any(observation["revision"] is None for _, observation in latest):
        return {
            "status": "unknown",
            "revision": None,
            "revision_kind": "unknown",
            "observed_utc": None,
            "source": "crawler_snapshot",
            "evidence": "latest candidate snapshot has no head revision",
        }

    distinct = {
        (observation["revision"], observation["revision_kind"])
        for _, observation in latest
    }
    if len(distinct) > 1:
        return {
            "status": "unknown",
            "revision": None,
            "revision_kind": "unknown",
            "observed_utc": None,
            "source": "crawler_snapshot",
            "evidence": "conflicting candidate heads at the latest observation time",
        }

    # Equal heads agree. Preserve the latest documented observation even
    # when the final input row lacks a timestamp.
    chosen = max((obs for _, obs in latest), key=lambda obs: obs["observed_utc"] or "")
    return {
        "status": "known",
        "revision": chosen["revision"],
        "revision_kind": chosen["revision_kind"],
        "observed_utc": chosen["observed_utc"],
        "source": "crawler_snapshot",
        "evidence": "candidate head_sha/head_revision",
    }


def _current_head(key, bundle, candidates, upstream):
    explicit = bundle.get("current_head") or {}
    if not isinstance(explicit, dict):
        raise ValueError("current_head must be an object keyed by artifact key")
    item = explicit.get(key)
    if item is None:
        candidate_head = _latest_candidate_head(candidates, upstream)
        if candidate_head is not None:
            return candidate_head
    if item is None:
        return {
            "status": "unknown",
            "revision": None,
            "revision_kind": "unknown",
            "observed_utc": None,
            "source": "unknown",
            "evidence": "no current head supplied",
        }
    if isinstance(item, str):
        item = {
            "revision": item,
            "revision_kind": "pr_head_sha",
            "source": "explicit_record",
        }
    if not isinstance(item, dict):
        raise ValueError("current_head entry must be an object or revision string")
    revision = item.get("revision") or item.get("head_sha") or item.get("head_revision")
    kind = item.get("revision_kind") or item.get("head_revision_kind") or "unknown"
    if kind not in ("pr_head_sha", "pr_updated_at", "unknown"):
        raise ValueError(f"invalid current_head revision kind {kind!r}")
    observed_utc = _check_utc(item.get("observed_utc"), "current_head.observed_utc")
    source = item.get("source") or ("explicit_record" if revision else "unknown")
    if source not in ("crawler_snapshot", "explicit_record", "unknown"):
        raise ValueError(f"invalid current_head source {source!r}")
    if revision:
        if kind == "unknown":
            raise ValueError("current_head with revision requires revision_kind")
        return {
            "status": "known",
            "revision": revision,
            "revision_kind": kind,
            "observed_utc": observed_utc,
            "source": source,
            "evidence": item.get("evidence"),
        }
    return {
        "status": "unknown",
        "revision": None,
        "revision_kind": "unknown",
        "observed_utc": observed_utc,
        "source": source,
        "evidence": item.get("evidence") or "no current head revision supplied",
    }


def _scoped_seen(seen, key, kind, repo, number, default_repo):
    if not isinstance(seen, dict):
        return None
    if key in seen:
        return seen[key]
    if kind == "pull" and default_repo and repo == default_repo and str(number) in seen:
        return seen[str(number)]
    return None


def _crawler_snapshot(
    candidates, seen, key, kind, repo, number, default_repo, upstream
):
    history = []
    if candidates:
        for candidate in candidates:
            seen_value = _scoped_seen(seen, key, kind, repo, number, default_repo)
            latest = candidate.get("updated") or seen_value
            observed = candidate.get("observed_utc") or upstream.get("checked_utc")
            change = candidate.get("change")
            state = candidate.get("state")
            if change not in CHANGE_VALUES:
                raise ValueError(f"invalid crawler change {change!r}")
            if state not in STATE_VALUES:
                raise ValueError(f"invalid crawler state {state!r}")
            history.append(
                {
                    "observed_utc": _check_utc(
                        observed, "crawler_snapshot.observed_utc"
                    ),
                    "latest_updated_utc": _check_utc(
                        latest, "crawler_snapshot.latest_updated_utc"
                    ),
                    "change": change,
                    "state": state,
                }
            )
    else:
        seen_value = _scoped_seen(seen, key, kind, repo, number, default_repo)
        history.append(
            {
                "observed_utc": None,
                "latest_updated_utc": _check_utc(
                    seen_value, "crawler_snapshot.latest_updated_utc"
                ),
                "change": None,
                "state": None,
            }
        )

    indexed = list(enumerate(history))
    indexed.sort(
        key=lambda pair: _sort_key_instant(
            pair[1]["observed_utc"] or pair[1]["latest_updated_utc"], pair[0]
        )
    )
    ordered = [entry for _, entry in indexed]
    latest = ordered[-1]
    return {
        "latest_updated_utc": latest["latest_updated_utc"],
        "change": latest["change"],
        "state": latest["state"],
        "note": "snapshot delta only; not first observed or review",
        "history": ordered,
    }


def _earliest_known(
    bundle, first_observed, current_head, crawler_snapshot, prior_mention, review
):
    candidates = []

    def add(value, source, evidence, priority):
        if value is not None:
            candidates.append(
                (_parse_utc(value, "earliest_known"), value, source, evidence, priority)
            )

    if first_observed["utc"]:
        add(first_observed["utc"], "first_observed", "first_observed.utc", 0)
    if current_head["observed_utc"]:
        add(
            current_head["observed_utc"],
            "explicit_record"
            if current_head["source"] == "explicit_record"
            else "crawler_snapshot",
            "current_head.observed_utc",
            1,
        )
    for entry in crawler_snapshot["history"]:
        if entry["latest_updated_utc"]:
            add(
                entry["latest_updated_utc"],
                "crawler_snapshot",
                "crawler_snapshot.history.latest_updated_utc",
                2,
            )
        if entry["observed_utc"]:
            add(
                entry["observed_utc"],
                "crawler_snapshot",
                "crawler_snapshot.history.observed_utc",
                3,
            )
    mention_sources = {source["source"] for source in prior_mention["sources"]}
    digest = bundle.get("triage_digest")
    if (
        isinstance(digest, dict)
        and digest.get("published_utc")
        and "triage_digest" in mention_sources
    ):
        add(digest["published_utc"], "triage_digest", "triage_digest.published_utc", 4)
    idea_index = bundle.get("idea_index")
    if (
        isinstance(idea_index, dict)
        and idea_index.get("observed_utc")
        and "idea_index" in mention_sources
    ):
        add(idea_index["observed_utc"], "idea_index", "idea_index.observed_utc", 5)
    if review["reviewed_utc"]:
        add(review["reviewed_utc"], "review", "reviewed_revision.reviewed_utc", 6)
    for source in prior_mention["sources"]:
        if source["observed_utc"]:
            add(
                source["observed_utc"],
                "prior_mention",
                "prior_mention.sources.observed_utc",
                7,
            )
    if not candidates:
        return {
            "status": "unknown",
            "utc": None,
            "source": "unknown",
            "evidence": "no supplied timestamp",
        }
    candidates.sort(key=lambda item: (item[0], item[4], item[2], item[3]))
    _, value, source, evidence, _ = candidates[0]
    return {
        "status": "known",
        "utc": value,
        "source": source,
        "evidence": f"earliest known timestamp from {evidence}",
    }


def _merge_candidates(candidates):
    if not candidates:
        return {}
    indexed = list(enumerate(candidates))
    indexed.sort(
        key=lambda pair: _sort_key_instant(
            pair[1].get("observed_utc") or pair[1].get("updated"), pair[0]
        )
    )
    ordered = [candidate for _, candidate in indexed]
    merged = {}
    for field in ("title", "priority", "url", "updated", "state", "change"):
        for candidate in reversed(ordered):
            if candidate.get(field) is not None:
                merged[field] = candidate[field]
                break
    for field in (
        "head_sha",
        "head_revision",
        "head_revision_kind",
        "first_observed",
        "first_observed_utc",
    ):
        for candidate in reversed(ordered):
            if candidate.get(field) is not None:
                merged[field] = candidate[field]
                break
    merged["prior_discovery"] = any(
        candidate.get("prior_discovery") is True for candidate in candidates
    )
    return merged


def _unknown_fields(record):
    unknown = []
    if record["earliest_known"]["status"] == "unknown":
        unknown.append("earliest_known.utc")
    if record["first_observed"]["status"] == "unknown":
        unknown.append("first_observed.utc")
    if record["current_head"]["status"] == "unknown":
        unknown.append("current_head.revision")
    if record["prior_mention"]["status"] == "unknown":
        unknown.append("prior_mention.present")
    if record["prior_mention"]["first_mentioned_utc"] is None:
        unknown.append("prior_mention.first_mentioned_utc")
    if record["reviewed_revision"]["revision"] is None:
        unknown.append("reviewed_revision.revision")
    if record["reviewed_revision"]["reviewed_utc"] is None:
        unknown.append("reviewed_revision.reviewed_utc")
    if record["reviewed_revision"]["review_ref"] is None:
        unknown.append("reviewed_revision.review_ref")
    snapshot = record["crawler_snapshot"]
    if snapshot["latest_updated_utc"] is None:
        unknown.append("crawler_snapshot.latest_updated_utc")
    if snapshot["change"] is None:
        unknown.append("crawler_snapshot.change")
    if snapshot["state"] is None:
        unknown.append("crawler_snapshot.state")
    return unknown


def _migration_notes(record, bundle):
    notes = []
    if record["first_observed"]["status"] == "unknown":
        notes.append(
            "first_observed.utc left null; not inferred from seen, updated, or checked_utc"
        )
    if (
        record["earliest_known"]["status"] == "known"
        and record["first_observed"]["status"] == "unknown"
    ):
        notes.append(
            "earliest_known is separate from first_observed; it is not a first-sighting claim"
        )
    if record["prior_mention"]["status"] == "absent":
        notes.append("prior_mention absent means absent from supplied checked_sources only")
    elif record["prior_mention"]["status"] == "unknown":
        notes.append("no prior-mention sources supplied")
    if record["reviewed_revision"]["status"] == "unknown":
        notes.append("mentions are not review evidence; no explicit review record supplied")
    elif record["reviewed_revision"]["status"] == "reviewed_revision_unknown":
        notes.append("explicit review record does not record artifact revision")
    elif record["reviewed_revision"]["status"] == "reviewed_stale":
        notes.append("latest explicit review is for an older head; history preserves it")
    elif record["reviewed_revision"]["status"] == "reviewed_head_unknown":
        notes.append("current head unknown; exact head match cannot be verified")
    if bundle.get("legacy_state") is not None:
        notes.append("legacy seen_keys has no per-key timestamp")
    if bundle.get("triage_digest") is not None:
        notes.append(
            "digest publication time is not used as reviewed_utc or first_mentioned_utc"
        )
    if bundle.get("_duplicate_snapshots"):
        notes.append("duplicate snapshots merged into crawler_snapshot.history")
    return list(dict.fromkeys(notes))


def migrate_bundle(bundle, migrated_utc=None, include_seen_only=False):
    if not isinstance(bundle, dict):
        raise ValueError("bundle must be an object")
    upstream = bundle.get("upstream") or {}
    if not isinstance(upstream, dict):
        raise ValueError("upstream must be an object")
    candidates = upstream.get("candidates") or []
    if not isinstance(candidates, list):
        raise ValueError("upstream.candidates must be a list")
    seen = upstream.get("seen") or {}
    if not isinstance(seen, dict):
        raise ValueError("upstream.seen must be an object")
    default_repo = upstream.get("repo") or bundle.get("repo")
    migrated = (
        _check_utc(migrated_utc, "migration.migrated_utc")
        or _check_utc(bundle.get("migrated_utc"), "migration.migrated_utc")
        or _now_utc()
    )

    candidates_by_key = {}
    candidate_order = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("candidate must be an object")
        key, kind, repo, number = _candidate_identity(candidate, default_repo)
        if key not in candidates_by_key:
            candidates_by_key[key] = []
            candidate_order.append(key)
        candidates_by_key[key].append(candidate)

    if include_seen_only:
        for raw_key, stamp in seen.items():
            if not isinstance(raw_key, str):
                continue
            if KEY_RE.match(raw_key):
                key = raw_key
                kind, repo, number = _parse_key(key)
            elif raw_key.isdigit():
                if not default_repo:
                    raise ValueError(
                        "include_seen_only numeric seen requires upstream.repo or bundle.repo"
                    )
                key = f"pr:{default_repo}#{raw_key}"
                kind, repo, number = _parse_key(key)
            else:
                continue
            if key not in candidates_by_key:
                candidates_by_key[key] = []
                candidate_order.append(key)

    duplicate_keys = [
        key for key, items in candidates_by_key.items() if len(items) > 1
    ]
    notes_bundle = dict(bundle)
    notes_bundle["_duplicate_snapshots"] = bool(duplicate_keys)
    coverage, checked_names = _build_coverage(bundle)
    records = []
    for key in candidate_order:
        kind, repo, number = _parse_key(key)
        key_candidates = candidates_by_key[key]
        merged = _merge_candidates(key_candidates)
        first_observed = _first_observed(key, bundle, merged)
        current_head = _current_head(key, bundle, key_candidates, upstream)
        prior_mention = _collect_mentions(key, bundle, merged, checked_names)
        reviewed_revision = _collect_review(key, bundle, current_head)
        crawler_snapshot = _crawler_snapshot(
            key_candidates,
            seen,
            key,
            kind,
            repo,
            number,
            default_repo,
            upstream,
        )
        earliest_known = _earliest_known(
            bundle,
            first_observed,
            current_head,
            crawler_snapshot,
            prior_mention,
            reviewed_revision,
        )
        record = {
            "schema_version": SCHEMA_VERSION,
            "key": key,
            "repo": repo,
            "kind": kind,
            "number": number,
            "queue": {
                "title": merged.get("title"),
                "priority": merged.get("priority"),
                "url": merged.get("url"),
            },
            "coverage": coverage,
            "earliest_known": earliest_known,
            "first_observed": first_observed,
            "current_head": current_head,
            "prior_mention": prior_mention,
            "reviewed_revision": reviewed_revision,
            "crawler_snapshot": crawler_snapshot,
            "migration": {
                "migrated_utc": migrated,
                "from_schema": "upstream-v0",
                "source_snapshot": {
                    "checked_utc": _check_utc(
                        upstream.get("checked_utc"), "upstream.checked_utc"
                    ),
                    "scanned": upstream.get("scanned"),
                },
                "unknown_fields": [],
                "notes": [],
            },
        }
        record["migration"]["unknown_fields"] = _unknown_fields(record)
        record["migration"]["notes"] = _migration_notes(record, notes_bundle)
        errors = validate_record(record)
        if errors:
            raise ValueError(f"invalid migrated record {key}: " + "; ".join(errors))
        records.append(record)

    records.sort(key=lambda item: item["key"])
    return records


def validate_record(record):
    errors = []
    if not isinstance(record, dict):
        return ["record must be an object"]
    required = {
        "schema_version",
        "key",
        "repo",
        "kind",
        "number",
        "queue",
        "coverage",
        "earliest_known",
        "first_observed",
        "current_head",
        "prior_mention",
        "reviewed_revision",
        "crawler_snapshot",
        "migration",
    }
    if set(record) != required:
        errors.append(f"top-level keys must be exactly {sorted(required)}")
        return errors
    if record["schema_version"] != SCHEMA_VERSION:
        errors.append("schema_version mismatch")
    try:
        kind, repo, number = _parse_key(record["key"])
    except ValueError as exc:
        errors.append(str(exc))
        kind = repo = number = None
    if record["kind"] != kind:
        errors.append("kind does not match key")
    if record["repo"] != repo:
        errors.append("repo does not match key")
    if type(record["number"]) is not int or record["number"] != number:
        errors.append("number does not match key")

    queue = record["queue"]
    if not isinstance(queue, dict) or set(queue) != {"title", "priority", "url"}:
        errors.append("queue must have title, priority, url")
    else:
        if not _nullable_string(queue["title"]):
            errors.append("queue.title must be string or null")
        if queue["priority"] is not None and (
            type(queue["priority"]) is not int or queue["priority"] < 0
        ):
            errors.append("queue.priority must be non-negative int or null")
        if not _nullable_string(queue["url"]):
            errors.append("queue.url must be string or null")

    coverage = record["coverage"]
    if not isinstance(coverage, dict) or set(coverage) != {
        "sources",
        "complete",
        "note",
    }:
        errors.append("coverage shape mismatch")
    else:
        if not isinstance(coverage["sources"], list):
            errors.append("coverage.sources must be a list")
        else:
            for source in coverage["sources"]:
                if not isinstance(source, dict) or set(source) != {
                    "source",
                    "ref",
                    "revision",
                    "checked_utc",
                    "scope",
                }:
                    errors.append("coverage source shape mismatch")
                    continue
                if source["source"] not in MENTION_SOURCES:
                    errors.append("coverage source invalid")
                for field in ("ref", "revision", "scope"):
                    if not _nullable_string(source[field]):
                        errors.append(f"coverage {field} must be string or null")
                try:
                    _check_utc(source["checked_utc"], "coverage.checked_utc")
                except ValueError as exc:
                    errors.append(str(exc))
        if not isinstance(coverage["complete"], bool):
            errors.append("coverage.complete must be boolean")
        if not _nullable_string(coverage["note"]):
            errors.append("coverage.note must be string or null")

    earliest = record["earliest_known"]
    if not isinstance(earliest, dict) or set(earliest) != {
        "status",
        "utc",
        "source",
        "evidence",
    }:
        errors.append("earliest_known shape mismatch")
    else:
        if earliest["status"] not in ("known", "unknown"):
            errors.append("earliest_known.status invalid")
        try:
            _check_utc(earliest["utc"], "earliest_known.utc")
        except ValueError as exc:
            errors.append(str(exc))
        if earliest["status"] == "known" and earliest["utc"] is None:
            errors.append("earliest_known known requires utc")
        if earliest["status"] == "unknown" and earliest["utc"] is not None:
            errors.append("earliest_known unknown requires null utc")
        if earliest["source"] not in (
            "first_observed",
            "crawler_snapshot",
            "legacy_seen",
            "triage_digest",
            "idea_index",
            "review",
            "prior_mention",
            "explicit_record",
            "unknown",
        ):
            errors.append("earliest_known.source invalid")
        if not _nullable_string(earliest["evidence"]):
            errors.append("earliest_known.evidence must be string or null")

    first = record["first_observed"]
    if not isinstance(first, dict) or set(first) != {"status", "utc", "source", "evidence"}:
        errors.append("first_observed shape mismatch")
    else:
        if first["status"] not in ("known", "unknown"):
            errors.append("first_observed.status invalid")
        try:
            _check_utc(first["utc"], "first_observed.utc")
        except ValueError as exc:
            errors.append(str(exc))
        if first["status"] == "known" and first["utc"] is None:
            errors.append("first_observed known requires utc")
        if first["status"] == "unknown" and first["utc"] is not None:
            errors.append("first_observed unknown requires null utc")
        if first["source"] not in (
            "crawler_poll",
            "explicit_record",
            "legacy_migration",
            "unknown",
        ):
            errors.append("first_observed.source invalid")
        if not _nullable_string(first["evidence"]):
            errors.append("first_observed.evidence must be string or null")

    head = record["current_head"]
    if not isinstance(head, dict) or set(head) != {
        "status",
        "revision",
        "revision_kind",
        "observed_utc",
        "source",
        "evidence",
    }:
        errors.append("current_head shape mismatch")
    else:
        if head["status"] not in ("known", "unknown"):
            errors.append("current_head.status invalid")
        if head["revision_kind"] not in ("pr_head_sha", "pr_updated_at", "unknown"):
            errors.append("current_head.revision_kind invalid")
        if head["status"] == "known":
            if not _nonempty_string(head["revision"]):
                errors.append("current_head known requires revision")
            if head["revision_kind"] not in HEAD_KINDS:
                errors.append("current_head known requires pr_head_sha or pr_updated_at")
        else:
            if head["revision"] is not None:
                errors.append("current_head unknown requires null revision")
            if head["revision_kind"] != "unknown":
                errors.append("current_head unknown requires revision_kind unknown")
        try:
            _check_utc(head["observed_utc"], "current_head.observed_utc")
        except ValueError as exc:
            errors.append(str(exc))
        if head["source"] not in ("crawler_snapshot", "explicit_record", "unknown"):
            errors.append("current_head.source invalid")
        if not _nullable_string(head["evidence"]):
            errors.append("current_head.evidence must be string or null")

    prior = record["prior_mention"]
    if not isinstance(prior, dict) or set(prior) != {
        "status",
        "present",
        "sources",
        "checked_sources",
        "first_mentioned_utc",
        "evidence",
    }:
        errors.append("prior_mention shape mismatch")
    else:
        if prior["status"] not in ("present", "absent", "unknown"):
            errors.append("prior_mention.status invalid")
        if prior["status"] == "present":
            if prior["present"] is not True or not prior["sources"]:
                errors.append("prior_mention present requires present=true and sources")
        elif prior["status"] == "absent":
            if prior["present"] is not False or prior["sources"]:
                errors.append("prior_mention absent requires present=false and no sources")
            if not prior["checked_sources"]:
                errors.append("prior_mention absent requires non-empty checked_sources")
        elif prior["present"] is not None:
            errors.append("prior_mention unknown requires present=null")
        if not isinstance(prior["sources"], list):
            errors.append("prior_mention.sources must be a list")
        else:
            for source in prior["sources"]:
                if not isinstance(source, dict) or set(source) != {
                    "source",
                    "ref",
                    "revision",
                    "observed_utc",
                    "evidence",
                }:
                    errors.append("mention source shape mismatch")
                    continue
                if source["source"] not in MENTION_SOURCES:
                    errors.append("mention source invalid")
                for field in ("ref", "revision", "evidence"):
                    if not _nullable_string(source[field]):
                        errors.append(f"mention {field} must be string or null")
                try:
                    _check_utc(source["observed_utc"], "mention.observed_utc")
                except ValueError as exc:
                    errors.append(str(exc))
        if not isinstance(prior["checked_sources"], list) or any(
            not isinstance(item, str) for item in prior["checked_sources"]
        ) or len(set(prior["checked_sources"])) != len(prior["checked_sources"]):
            errors.append("checked_sources must be a unique list of strings")
        try:
            _check_utc(prior["first_mentioned_utc"], "prior_mention.first_mentioned_utc")
        except ValueError as exc:
            errors.append(str(exc))
        if not _nullable_string(prior["evidence"]):
            errors.append("prior_mention.evidence must be string or null")

    review = record["reviewed_revision"]
    if not isinstance(review, dict) or set(review) != {
        "status",
        "revision",
        "revision_kind",
        "reviewed_utc",
        "review_ref",
        "reviewer",
        "evidence",
        "head_match",
        "history",
    }:
        errors.append("reviewed_revision shape mismatch")
    else:
        if review["status"] not in REVIEW_STATUSES:
            errors.append("reviewed_revision.status invalid")
        if review["revision_kind"] not in REVISION_KINDS:
            errors.append("reviewed_revision.revision_kind invalid")
        if not _nullable_string(review["revision"]):
            errors.append("reviewed_revision.revision must be string or null")
        if not _nullable_string(review["review_ref"]):
            errors.append("reviewed_revision.review_ref must be string or null")
        if not _nullable_string(review["reviewer"]):
            errors.append("reviewed_revision.reviewer must be string or null")
        if not _nullable_string(review["evidence"]):
            errors.append("reviewed_revision.evidence must be string or null")
        if review["head_match"] not in (None, True, False):
            errors.append("reviewed_revision.head_match must be bool or null")
        try:
            _check_utc(review["reviewed_utc"], "reviewed_revision.reviewed_utc")
        except ValueError as exc:
            errors.append(str(exc))

        status = review["status"]
        if status == "reviewed":
            if not _nonempty_string(review["revision"]):
                errors.append("reviewed status requires revision")
            if review["revision_kind"] == "unknown":
                errors.append("reviewed status requires known revision_kind")
            if not _nonempty_string(review["review_ref"]):
                errors.append("reviewed status requires review_ref")
            if not _nonempty_string(review["evidence"]):
                errors.append("reviewed status requires evidence")
            if review["head_match"] is not True:
                errors.append("reviewed status requires head_match=true")
        elif status == "reviewed_stale":
            if not _nonempty_string(review["revision"]):
                errors.append("reviewed_stale requires revision")
            if review["revision_kind"] == "unknown":
                errors.append("reviewed_stale requires known revision_kind")
            if not _nonempty_string(review["review_ref"]):
                errors.append("reviewed_stale requires review_ref")
            if not _nonempty_string(review["evidence"]):
                errors.append("reviewed_stale requires evidence")
            if review["head_match"] is not False:
                errors.append("reviewed_stale requires head_match=false")
        elif status == "reviewed_head_unknown":
            if not _nonempty_string(review["revision"]):
                errors.append("reviewed_head_unknown requires revision")
            if review["revision_kind"] == "unknown":
                errors.append("reviewed_head_unknown requires known revision_kind")
            if not _nonempty_string(review["review_ref"]):
                errors.append("reviewed_head_unknown requires review_ref")
            if not _nonempty_string(review["evidence"]):
                errors.append("reviewed_head_unknown requires evidence")
            if review["head_match"] is not None:
                errors.append("reviewed_head_unknown requires head_match=null")
        elif status == "reviewed_revision_unknown":
            if review["revision"] is not None:
                errors.append("reviewed_revision_unknown requires null revision")
            if review["revision_kind"] != "unknown":
                errors.append("reviewed_revision_unknown requires revision_kind unknown")
            if not _nonempty_string(review["review_ref"]):
                errors.append("reviewed_revision_unknown requires review_ref")
            if not _nonempty_string(review["evidence"]):
                errors.append("reviewed_revision_unknown requires evidence")
            if review["head_match"] is not None:
                errors.append("reviewed_revision_unknown requires head_match=null")
        elif status == "not_reviewed":
            if review["revision"] is not None:
                errors.append("not_reviewed requires null revision")
            if review["revision_kind"] != "unknown":
                errors.append("not_reviewed requires revision_kind unknown")
            if not _nonempty_string(review["evidence"]):
                errors.append("not_reviewed requires evidence")
            if review["head_match"] is not None:
                errors.append("not_reviewed requires head_match=null")
        elif status == "unknown":
            if review["revision"] is not None:
                errors.append("unknown review requires null revision")
            if review["revision_kind"] != "unknown":
                errors.append("unknown review requires revision_kind unknown")
            if review["head_match"] is not None:
                errors.append("unknown review requires head_match=null")

        if isinstance(head, dict):
            expected_head_match = _recompute_head_match(
                review["revision"], review["revision_kind"], head
            )
            if review["head_match"] != expected_head_match:
                errors.append(
                    "reviewed_revision.head_match does not match current_head"
                )

        if not isinstance(review["history"], list):
            errors.append("reviewed_revision.history must be a list")
        else:
            for entry in review["history"]:
                if not isinstance(entry, dict) or set(entry) != {
                    "revision",
                    "revision_kind",
                    "reviewed_utc",
                    "review_ref",
                    "reviewer",
                    "evidence",
                    "head_match",
                }:
                    errors.append("review history entry shape mismatch")
                    continue
                if not _nullable_string(entry["revision"]):
                    errors.append("review history revision must be string or null")
                if entry["revision_kind"] not in REVISION_KINDS:
                    errors.append("review history revision_kind invalid")
                if entry["revision"] is not None and entry["revision_kind"] == "unknown":
                    errors.append("review history with revision requires known kind")
                if entry["revision"] is None and entry["revision_kind"] != "unknown":
                    errors.append("review history without revision requires kind unknown")
                for field in ("review_ref", "reviewer", "evidence"):
                    if not _nullable_string(entry[field]):
                        errors.append(f"review history {field} must be string or null")
                if entry["head_match"] not in (None, True, False):
                    errors.append("review history head_match must be bool or null")
                try:
                    _check_utc(entry["reviewed_utc"], "review history reviewed_utc")
                except ValueError as exc:
                    errors.append(str(exc))
                if isinstance(head, dict):
                    expected_entry_match = _recompute_head_match(
                        entry["revision"], entry["revision_kind"], head
                    )
                    if entry["head_match"] != expected_entry_match:
                        errors.append(
                            "review history head_match does not match current_head"
                        )

    snapshot = record["crawler_snapshot"]
    if not isinstance(snapshot, dict) or set(snapshot) != {
        "latest_updated_utc",
        "change",
        "state",
        "note",
        "history",
    }:
        errors.append("crawler_snapshot shape mismatch")
    else:
        try:
            _check_utc(snapshot["latest_updated_utc"], "crawler_snapshot.latest_updated_utc")
        except ValueError as exc:
            errors.append(str(exc))
        if snapshot["change"] not in CHANGE_VALUES:
            errors.append("crawler_snapshot.change invalid")
        if snapshot["state"] not in STATE_VALUES:
            errors.append("crawler_snapshot.state invalid")
        if not _nullable_string(snapshot["note"]):
            errors.append("crawler_snapshot.note must be string or null")
        if not isinstance(snapshot["history"], list):
            errors.append("crawler_snapshot.history must be a list")
        else:
            for entry in snapshot["history"]:
                if not isinstance(entry, dict) or set(entry) != {
                    "observed_utc",
                    "latest_updated_utc",
                    "change",
                    "state",
                }:
                    errors.append("snapshot history entry shape mismatch")
                    continue
                try:
                    _check_utc(entry["observed_utc"], "snapshot history observed_utc")
                    _check_utc(
                        entry["latest_updated_utc"],
                        "snapshot history latest_updated_utc",
                    )
                except ValueError as exc:
                    errors.append(str(exc))
                if entry["change"] not in CHANGE_VALUES:
                    errors.append("snapshot history change invalid")
                if entry["state"] not in STATE_VALUES:
                    errors.append("snapshot history state invalid")

    migration = record["migration"]
    if not isinstance(migration, dict) or set(migration) != {
        "migrated_utc",
        "from_schema",
        "source_snapshot",
        "unknown_fields",
        "notes",
    }:
        errors.append("migration shape mismatch")
    else:
        try:
            _check_utc(migration["migrated_utc"], "migration.migrated_utc")
        except ValueError as exc:
            errors.append(str(exc))
        if not isinstance(migration["from_schema"], str):
            errors.append("migration.from_schema must be a string")
        source_snapshot = migration["source_snapshot"]
        if not isinstance(source_snapshot, dict) or set(source_snapshot) != {
            "checked_utc",
            "scanned",
        }:
            errors.append("migration.source_snapshot shape mismatch")
        else:
            try:
                _check_utc(source_snapshot["checked_utc"], "source_snapshot.checked_utc")
            except ValueError as exc:
                errors.append(str(exc))
            if source_snapshot["scanned"] is not None and (
                type(source_snapshot["scanned"]) is not int
                or source_snapshot["scanned"] < 0
            ):
                errors.append("source_snapshot.scanned must be non-negative int or null")
        if not isinstance(migration["unknown_fields"], list) or any(
            not isinstance(field, str) for field in migration["unknown_fields"]
        ) or len(set(migration["unknown_fields"])) != len(migration["unknown_fields"]):
            errors.append("migration.unknown_fields must be a unique list of strings")
        if not isinstance(migration["notes"], list) or any(
            not isinstance(note, str) for note in migration["notes"]
        ):
            errors.append("migration.notes must be a list of strings")
    return errors


def migrate_file(input_path, output_path=None, migrated_utc=None, include_seen_only=False):
    bundle = json.loads(Path(input_path).read_text())
    records = migrate_bundle(
        bundle, migrated_utc=migrated_utc, include_seen_only=include_seen_only
    )
    text = json.dumps(records, indent=2, sort_keys=False) + "\n"
    if output_path:
        Path(output_path).write_text(text)
    else:
        sys.stdout.write(text)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="synthetic legacy bundle JSON")
    parser.add_argument("--output", help="write migrated records here (default stdout)")
    parser.add_argument("--migrated-utc", help="fixed migration timestamp for fixtures")
    parser.add_argument(
        "--include-seen-only",
        action="store_true",
        help="also emit records for seen keys absent from candidates",
    )
    args = parser.parse_args(argv)
    migrate_file(
        args.input,
        args.output,
        migrated_utc=args.migrated_utc,
        include_seen_only=args.include_seen_only,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
