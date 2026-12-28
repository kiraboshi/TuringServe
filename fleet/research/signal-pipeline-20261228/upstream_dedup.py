"""Offline dedup check for upstream GitHub PRs.

Checks a candidate PR against a published triage Markdown log and one or more
research indexes (state.json or Markdown). No network, database, or live
service access. Matching is repo-scoped, kind-scoped, and exact-number.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


# Recognize standalone references and common Markdown link destinations.
# A URL or key embedded in another URL's query is not a separate citation.
START = r"(?<![^\s(\[<*`])"
END = r"(?=$|[\s)\]>*`]|[.,;](?=$|\s))"
GITHUB_URL_RE = re.compile(
    START + r"(?:https?://)?github\.com/"
    r"(?P<repo>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/"
    r"(?P<kind>pull|issues)/(?P<number>[0-9]+)"
    r"(?:/(?:files|checks|commits(?:/[a-f0-9]{7,64})?))?/?"
    r"(?:[?#][^\s)\]>,;]*)?" + END,
    re.IGNORECASE,
)

# Bare "#123" is ignored. Unprefixed repo references default to pull requests.
KEY_OR_REPO_RE = re.compile(
    START + r"(?:(?P<prefix>pr|issue):)?"
    r"(?P<repo>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)"
    r"#(?P<number>[0-9]+)" + END,
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Candidate:
    repo: str
    number: int
    kind: str  # "pull" or "issue"


@dataclass(frozen=True)
class Ref:
    repo: str
    number: int
    kind: str
    source: str  # "triage" or "index"
    path: str
    line: int | None = None
    url: str | None = None
    key: str | None = None

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "path": self.path,
            "line": self.line,
            "url": self.url,
            "key": self.key,
            "repo": self.repo,
            "number": self.number,
            "kind": self.kind,
        }


def _kind_from_url(value: str) -> str:
    return "issue" if value.lower() == "issues" else "pull"


def parse_candidate(value: str, repo: str | None = None, kind: str | None = None) -> Candidate:
    """Parse a candidate from a URL, explicit key, repo#number, or bare number."""
    text = value.strip().rstrip(".,;")
    if not text:
        raise ValueError("empty candidate")

    detected_repo: str | None = None
    detected_number: int | None = None
    detected_kind: str | None = None

    url_match = GITHUB_URL_RE.fullmatch(text)
    if url_match:
        detected_repo = url_match.group("repo")
        detected_number = int(url_match.group("number"))
        detected_kind = _kind_from_url(url_match.group("kind"))
    else:
        key_match = KEY_OR_REPO_RE.fullmatch(text)
        if key_match:
            detected_repo = key_match.group("repo")
            detected_number = int(key_match.group("number"))
            prefix = (key_match.group("prefix") or "").lower()
            detected_kind = "issue" if prefix == "issue" else "pull" if prefix == "pr" else None
        elif re.fullmatch(r"#?\d+", text):
            if not repo:
                raise ValueError("bare candidate number requires --repo")
            detected_repo = repo
            detected_number = int(text.lstrip("#"))
            detected_kind = None
        else:
            raise ValueError(f"unrecognized candidate: {value!r}")

    if detected_number is None or detected_number <= 0:
        raise ValueError(f"invalid candidate number: {value!r}")
    if not detected_repo or "/" not in detected_repo:
        raise ValueError(f"invalid candidate repo: {value!r}")

    if kind is not None:
        kind = kind.lower()
        if kind not in ("pull", "issue"):
            raise ValueError(f"invalid kind: {kind!r}")
        if detected_kind is not None and detected_kind != kind:
            raise ValueError(
                f"candidate kind {detected_kind!r} conflicts with requested kind {kind!r}"
            )
        detected_kind = kind

    return Candidate(
        repo=detected_repo.lower(),
        number=detected_number,
        kind=detected_kind or "pull",
    )


def extract_refs(text: str, source: str, path: str) -> list[Ref]:
    """Extract GitHub pull/issue references from Markdown-like text."""
    refs: list[Ref] = []
    seen: set[tuple[str, int, str, int]] = set()

    for line_no, line in enumerate(text.splitlines(), 1):
        for match in GITHUB_URL_RE.finditer(line):
            repo = match.group("repo").lower()
            number = int(match.group("number"))
            if number <= 0:
                continue
            kind = _kind_from_url(match.group("kind"))
            dedupe = (repo, number, kind, line_no)
            if dedupe in seen:
                continue
            seen.add(dedupe)
            refs.append(
                Ref(
                    repo=repo,
                    number=number,
                    kind=kind,
                    source=source,
                    path=path,
                    line=line_no,
                    url=match.group(0).rstrip(".,;"),
                )
            )

        for match in KEY_OR_REPO_RE.finditer(line):
            repo = match.group("repo").lower()
            number = int(match.group("number"))
            if number <= 0:
                continue
            kind = "issue" if (match.group("prefix") or "").lower() == "issue" else "pull"
            dedupe = (repo, number, kind, line_no)
            if dedupe in seen:
                continue
            seen.add(dedupe)
            refs.append(
                Ref(
                    repo=repo,
                    number=number,
                    kind=kind,
                    source=source,
                    path=path,
                    line=line_no,
                    key=match.group(0),
                )
            )

    return refs


def load_triage(path: str | Path) -> list[Ref]:
    """Load references from a published triage Markdown file."""
    path = Path(path)
    return extract_refs(path.read_text(encoding="utf-8"), source="triage", path=str(path))


def load_index(path: str | Path) -> list[Ref]:
    """Load references from a JSON state index or a Markdown index."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json" or text.lstrip().startswith("{"):
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a JSON object")
        keys = data.get("seen_keys")
        if not isinstance(keys, (list, dict)):
            raise ValueError(f"{path}: seen_keys must be a list or object")
        if isinstance(keys, dict):
            keys = list(keys.keys())

        refs: list[Ref] = []
        for key in keys:
            if not isinstance(key, str):
                continue
            match = KEY_OR_REPO_RE.fullmatch(key.strip())
            if not match:
                continue
            number = int(match.group("number"))
            if number <= 0:
                continue
            kind = "issue" if (match.group("prefix") or "").lower() == "issue" else "pull"
            refs.append(
                Ref(
                    repo=match.group("repo").lower(),
                    number=number,
                    kind=kind,
                    source="index",
                    path=str(path),
                    key=key,
                )
            )
        return refs

    return extract_refs(text, source="index", path=str(path))


def _matches(ref: Ref, candidate: Candidate) -> bool:
    return (
        ref.repo == candidate.repo
        and ref.number == candidate.number
        and ref.kind == candidate.kind
    )


def check_candidate(
    candidate: Candidate,
    triage_paths: Sequence[str | Path] = (),
    index_paths: Sequence[str | Path] = (),
) -> dict:
    """Return whether a candidate is covered by any triage log or index."""
    triage_hits: list[dict] = []
    for path in triage_paths:
        for ref in load_triage(path):
            if _matches(ref, candidate):
                triage_hits.append(ref.to_dict())

    index_hits: list[dict] = []
    for path in index_paths:
        for ref in load_index(path):
            if _matches(ref, candidate):
                index_hits.append(ref.to_dict())

    covered_by = []
    if triage_hits:
        covered_by.append("triage")
    if index_hits:
        covered_by.append("index")

    return {
        "candidate": {
            "repo": candidate.repo,
            "number": candidate.number,
            "kind": candidate.kind,
        },
        "covered": bool(covered_by),
        "covered_by": covered_by,
        "triage_hits": triage_hits,
        "index_hits": index_hits,
    }


def _format_human(result: dict) -> str:
    candidate = result["candidate"]
    label = f"{candidate['repo']}#{candidate['number']} ({candidate['kind']})"
    if not result["covered"]:
        return f"{label}: not covered"

    lines = [f"{label}: covered"]
    for hit in result["triage_hits"]:
        where = f"{hit['path']}:{hit['line']}" if hit["line"] else hit["path"]
        target = hit.get("url") or hit.get("key") or ""
        lines.append(f"  triage: {where} {target}".rstrip())
    for hit in result["index_hits"]:
        where = f"{hit['path']}:{hit['line']}" if hit["line"] else hit["path"]
        target = hit.get("key") or hit.get("url") or ""
        lines.append(f"  index: {where} {target}".rstrip())
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline dedup check against a triage log and research index."
    )
    parser.add_argument(
        "--triage",
        action="append",
        default=[],
        metavar="PATH",
        help="published triage Markdown (repeatable)",
    )
    parser.add_argument(
        "--index",
        action="append",
        default=[],
        metavar="PATH",
        help="state.json or Markdown index (repeatable)",
    )
    parser.add_argument(
        "--kind",
        choices=("pull", "issue"),
        default=None,
        help="override candidate kind (default: pull, or URL/key kind)",
    )
    parser.add_argument(
        "--repo",
        help="owner/repo for bare candidate numbers",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit JSON instead of a human-readable summary",
    )
    parser.add_argument(
        "candidates",
        nargs="+",
        metavar="CANDIDATE",
        help="repo#number, GitHub PR/issue URL, pr:repo#number, or bare number with --repo",
    )
    args = parser.parse_args(argv)

    if not args.triage and not args.index:
        parser.error("at least one --triage or --index is required")

    try:
        candidates = [
            parse_candidate(value, repo=args.repo, kind=args.kind)
            for value in args.candidates
        ]
        results = [
            check_candidate(candidate, args.triage, args.index)
            for candidate in candidates
        ]
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        payload = results[0] if len(results) == 1 else results
        print(json.dumps(payload, indent=2))
    else:
        for result in results:
            print(_format_human(result))

    return 0 if all(result["covered"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
