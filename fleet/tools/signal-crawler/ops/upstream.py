"""Bounded public PR discovery. Titles are untrusted data, never commands."""
import json
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.error import HTTPError
from datetime import datetime, timezone
from urllib.request import Request, urlopen

REPO = "ggml-org/llama.cpp"
URL = f"https://api.github.com/repos/{REPO}/pulls?state=all&sort=updated&direction=desc&per_page=30"
RULES = [(5, r"\b(qwen[- ]?4|sm_?75|turing)\b"),
         (3, r"\b(moe|mmvq|offload|speculative|prefill|kv.cache|expert|cuda|graph)\b"),
         (1, r"\b(server|slot|cache|quantize|gguf)\b")]


def summarize(rows, previous, legacy=None):
    if not isinstance(rows, list) or not 0 < len(rows) <= 30:
        raise ValueError("expected one nonempty page")
    seen = dict(previous)
    items = []
    ids = set()
    for row in rows:
        number = row["number"]
        if type(number) is not int or number <= 0 or number in ids:
            raise ValueError("invalid or duplicate PR number")
        ids.add(number)
        title = " ".join(row["title"].split())
        title = "".join(c for c in title if c.isprintable())[:180]
        stamp = row["updated_at"]
        datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")
        key = str(number)
        prior = previous.get(key)
        if prior and prior > stamp:
            raise ValueError("stale upstream response")
        seen[key] = stamp
        priority = sum(weight for weight, pattern in RULES if re.search(pattern, title, re.I))
        # Build latency is separate from inference latency. Retain for review.
        if priority and re.search(r"\b(?:build|compile|compilation)[ -]times?\b", title, re.I):
            priority = 1
        if priority:
            items.append(dict(url=f"https://github.com/{REPO}/pull/{number}", title=title,
                              priority=priority, updated=stamp, state=row["state"],
                              prior_discovery=None if legacy is None else f"pr:{REPO}#{number}" in legacy,
                              change="first_seen" if not prior else "updated" if prior != stamp else "unchanged"))
    items.sort(key=lambda i: (i["priority"], i["updated"]), reverse=True)
    return dict(seen=dict(sorted(seen.items(), key=lambda x:x[1], reverse=True)[:2000]),
                scanned=len(rows), candidates=items)


def main():
    state = Path(os.environ.get("XDG_STATE_HOME", Path.home()/".local/state"))/"signal-review"
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    attempt = dict(attempted_utc=datetime.now(timezone.utc).isoformat(),
                   checked_utc=None, retry_at=None, outcome="running")

    def publish():
        with tempfile.NamedTemporaryFile(mode="w", dir=state, delete=False) as tmp:
            json.dump(attempt, tmp)
        os.replace(tmp.name, state/"upstream-attempt.json")

    publish()
    try:
        attempt["outcome"] = refresh(state, attempt)
    except Exception:
        attempt["outcome"] = "error"
        raise
    finally:
        publish()


def refresh(state, attempt):
    path = state/"upstream.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    attempt["checked_utc"] = old.get("checked_utc")
    pause = state/"upstream-retry-at"
    now = time.time()
    retry = float(pause.read_text()) if pause.exists() else 0
    outcome = "backoff"
    if retry <= now:
        try:
            with urlopen(Request(URL, headers={"User-Agent":"TuringServe-research"}), timeout=15) as response:
                rows = json.loads(response.read(4_000_000))
        except HTTPError as error:
            if error.code not in (403, 429) or error.headers.get("X-RateLimit-Remaining") != "0":
                raise
            retry = int(error.headers.get("X-RateLimit-Reset", "0")) + 1
            if retry <= time.time():
                raise
            with tempfile.NamedTemporaryFile(mode="w", dir=state, delete=False) as tmp:
                tmp.write(str(retry))
            os.replace(tmp.name, pause)
            outcome = "rate_limited"
    if retry > now:
        print("GitHub quota exhausted. Next eligible check", datetime.fromtimestamp(retry, timezone.utc),
              "Last upstream snapshot", old.get("checked_utc", "unavailable"))
        attempt["retry_at"] = retry
        return outcome
    legacy_path = Path.home()/"Documents/deepseek-harness/default-workspace/fleet/research/state.json"
    legacy = None
    if legacy_path.exists():
        keys = json.loads(legacy_path.read_text())["seen_keys"]
        if not isinstance(keys, (list, dict)):
            raise ValueError("invalid legacy discovery index")
        legacy = set(keys)
    report = summarize(rows, old.get("seen", {}), legacy)
    report["checked_utc"] = datetime.now(timezone.utc).isoformat()
    with tempfile.NamedTemporaryFile(mode="w", dir=state, delete=False) as tmp:
        json.dump(report, tmp, indent=2)
    os.replace(tmp.name, path)
    attempt["checked_utc"] = report["checked_utc"]
    pause.unlink(missing_ok=True)
    print(report["scanned"], "PRs scanned,", len(report["candidates"]), "topic matches")
    return "success"


if __name__ == "__main__":
    main()
