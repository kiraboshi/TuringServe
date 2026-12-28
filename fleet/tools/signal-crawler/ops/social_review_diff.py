"""Compare ranked queue snapshots. Queue entry does not imply discovery."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

FIELDS = "url topic_priority linked_posts earliest_live_utc latest_observation_utc live_age".split()


def parse(text):
    lines = text.strip().splitlines()
    header, = [i for i, line in enumerate(lines)
               if [v.strip() for v in line.split("|")] == FIELDS]
    rows = []
    for line in lines[header+2:-1]:
        row = dict(zip(FIELDS, (v.strip() for v in line.split("|")), strict=True))
        if not row["url"].startswith(("https://github.com/", "https://arxiv.org/abs/")):
            raise ValueError("invalid URL")
        for key in ("topic_priority", "linked_posts"):
            row[key] = int(row[key])
        rows.append(row)
    n = len(rows)
    if (lines[-1] != ("(1 row)" if n == 1 else f"({n} rows)") or n > 40
            or len({r["url"] for r in rows}) != n):
        raise ValueError("incomplete or duplicate queue")
    return rows


def compare(rows, previous, stamp):
    old = {r["url"] for r in previous["all"]} if previous else set()
    history = previous["recent_hashes"] if previous else []
    current = [hashlib.sha256(r["url"].encode()).hexdigest() for r in rows]
    result = []
    for row, key in zip(rows, current):
        status = ("baseline" if previous is None else "continuing" if row["url"] in old
                  else "resurfaced" if key in history else "entered")
        result.append(dict(row, queue_change=status))
    return dict(generated_utc=stamp, total=len(rows), all=result,
                recent_hashes=list(dict.fromkeys(current + history))[:400],
                counts={s: sum(r["queue_change"] == s for r in result)
                        for s in ("baseline", "continuing", "resurfaced", "entered")})


def update(source, target):
    text = source.read_text()
    rows = parse(text)
    stamp = text.splitlines()[2].strip()
    previous = json.loads(target.read_text()) if target.exists() else None
    if previous and previous["generated_utc"] == stamp:
        return
    report = compare(rows, previous, stamp)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_text(json.dumps(report, indent=2) + "\n")
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    source = Path(sys.argv[1])
    update(source, source.with_name("social-queue.json"))
