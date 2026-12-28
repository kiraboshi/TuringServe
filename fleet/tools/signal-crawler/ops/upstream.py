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


def read_current(state, expected_invocation):
    """Accept only the expected successful poll from the single writer."""
    status = state/"upstream-attempt.json"
    for _ in range(3):
        before = status.read_bytes()
        report = json.loads((state/"upstream.json").read_bytes())
        if before != status.read_bytes():
            continue
        attempt = json.loads(before)
        if (expected_invocation and attempt.get("invocation_id") == expected_invocation
                and attempt.get("outcome") == "success" and report.get("checked_utc")
                and attempt.get("checked_utc") == report["checked_utc"]):
            return report
        break
    raise ValueError("no confirmed snapshot for expected poll")


def main():
    invocation = os.environ.get("INVOCATION_ID", "").strip()
    if not invocation:
        raise ValueError("set a unique INVOCATION_ID before polling")
    state = Path(os.environ.get("XDG_STATE_HOME", Path.home()/".local/state"))/"signal-review"
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = state/"upstream.json"
    status = state/"upstream-attempt.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    prior = json.loads(status.read_text()) if status.exists() else {}
    # Carry the last accepted index through interrupted or unsuccessful polls.
    if "committed_seen" in prior:
        baseline = prior["committed_seen"]
    elif (prior.get("outcome") == "success" and prior.get("checked_utc")
          and prior["checked_utc"] == old.get("checked_utc")):
        baseline = old["seen"]
    else:
        # An interrupted legacy writer may have replaced the snapshot.
        baseline = None if path.exists() or status.exists() else {}
    attempt = dict(invocation_id=invocation,
                   committed_seen=baseline, attempted_utc=datetime.now(timezone.utc).isoformat(),
                   checked_utc=old.get("checked_utc"), retry_at=None, outcome="running")

    def publish():
        with tempfile.NamedTemporaryFile(mode="w", dir=state, delete=False) as tmp:
            json.dump(attempt, tmp)
        os.replace(tmp.name, status)

    publish()
    try:
        attempt["outcome"] = refresh(state, attempt)
        if attempt["outcome"] == "success":
            del attempt["committed_seen"]
    except Exception:
        attempt["outcome"] = "error"
        raise
    finally:
        publish()


def refresh(state, attempt):
    path = state/"upstream.json"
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
              "Last upstream snapshot", attempt["checked_utc"] or "unavailable")
        attempt["retry_at"] = retry
        return outcome
    legacy_path = Path.home()/"Documents/deepseek-harness/default-workspace/fleet/research/state.json"
    legacy = None
    if legacy_path.exists():
        keys = json.loads(legacy_path.read_text())["seen_keys"]
        if not isinstance(keys, (list, dict)):
            raise ValueError("invalid legacy discovery index")
        legacy = set(keys)
    baseline = attempt["committed_seen"]
    report = summarize(rows, baseline or {}, legacy)
    if baseline is None:
        for candidate in report["candidates"]:
            candidate["change"] = "unknown"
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
