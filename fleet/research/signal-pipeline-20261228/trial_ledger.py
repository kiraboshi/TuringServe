"""Offline verifier for round S only. Open claims, immediate eligibility, verifier V."""
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Event:
    uid: str
    time: int
    task: str
    actor: str
    kind: str
    ref: str
    seconds: int | None = None
    size: int | None = None


def fixture():
    def cost(x):
        return None if x in ("", "null") else int(x)
    for line in Path(__file__).with_name("trial-ledger.md").read_text().splitlines():
        if line.startswith("| e"):
            uid, t, task, actor, kind, ref, sec, size = map(str.strip, line[1:-1].split("|"))
            yield Event(uid, int(t), task, actor, kind, ref, cost(sec), cost(size))


def verify(events):
    by_task = defaultdict(list)
    seen = {}
    for e in events:
        if e.uid in seen:
            if seen[e.uid] != e:
                raise ValueError("conflicting event ID")
            continue
        if not e.uid or not e.task or type(e.time) is not int or e.time < 0:
            raise ValueError("invalid event")
        seen[e.uid] = e
        if e.time <= 60:
            by_task[e.task].append(e)

    result = dict(offered=len(by_task), reported=0, accepted=0, corrections=0,
                  competing=0, duplicate_work=0, seconds_known=0, seconds_missing=0,
                  bytes_known=0, bytes_missing=0, review=[], timings={})
    for task, rows in by_task.items():
        rows.sort(key=lambda e: e.time)
        offer = rows[0]
        if offer.kind != "OFFER" or offer.actor != "V" or offer.ref:
            raise ValueError("missing offer")
        claims = [e for e in rows if e.kind == "CLAIM"]
        actors = {e.actor for e in claims}
        if not actors <= {"A", "B"} or any(e.ref != offer.uid for e in claims):
            raise ValueError("invalid claim")
        result["competing"] += max(0, len(actors)-1)
        result["reported"] += any(e.kind == "REPORT" for e in rows)
        result["timings"][task] = dict(pickup=None, initial=None, acceptance=None)
        if not claims or len({e.actor for e in claims if e.time == claims[0].time}) != 1:
            result["review"].append(task)
            continue
        winner = claims[0]
        timings = result["timings"][task]
        timings["pickup"] = winner.time - offer.time
        current = winner
        for e in rows[1:]:
            if e.kind == "CLAIM":
                continue
            if e.kind == "DUPLICATE_WORK":
                claim = seen.get(e.ref)
                if (claim not in claims or claim.actor != e.actor or claim.time > e.time
                        or e.actor == winner.actor):
                    raise ValueError("unverified competing work")
                result["duplicate_work"] += 1
                for key, value in (("seconds", e.seconds), ("bytes", e.size)):
                    if value is None:
                        result[key+"_missing"] += 1
                    elif type(value) is int and value >= 0:
                        result[key+"_known"] += value
                    else:
                        raise ValueError("invalid cost")
                continue
            if e.time < current.time or e.ref != current.uid:
                raise ValueError("stale or unrelated reference")
            if e.kind == "REPORT" and e.actor == winner.actor and current.kind in ("CLAIM", "CORRECT"):
                if current == winner:
                    timings["initial"] = e.time - winner.time
            elif e.kind in ("CORRECT", "ACCEPT") and e.actor == "V" and current.kind == "REPORT":
                if e.kind == "CORRECT":
                    result["corrections"] += 1
                else:
                    timings["acceptance"] = e.time - offer.time
                    result["accepted"] += 1
            else:
                raise ValueError("invalid transition or actor")
            current = e
    result["pending"] = result["offered"] - result["accepted"]
    result["per_staffed_hour"] = result["accepted"] * 3600 / 180
    return result


if __name__ == "__main__":
    print(json.dumps(verify(fixture()), indent=2))
