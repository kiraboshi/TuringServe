"""Aggregate process read_bytes envelopes. No request or file attribution."""
import argparse
import json
import re
from pathlib import Path

from projection_pressure import summarize
from review_decode_screen import load_jsonl, number


def envelopes(samples, rows):
    warm = rows[0]
    start = warm["wall"]
    end = start + (warm["end_s"] - warm["start_s"])
    if not start < end <= rows[1]["wall"]:
        raise ValueError("bad warmup interval")
    points = []
    pid = None
    for sample in samples:
        for key, value in sample["proc"].items():
            if not re.fullmatch(r"[1-9][0-9]*/io", key):
                continue
            if not value or (pid is not None and key != pid):
                raise ValueError("missing or changed process")
            pid = key
            matches = re.findall(r"^read_bytes: (\d+)$", value, re.M)
            if len(matches) != 1:
                raise ValueError("missing or ambiguous read_bytes")
            t, count = sample["wall"], int(matches[0])
            if not number(t) or (points and (t <= points[-1][0] or count < points[-1][1])):
                raise ValueError("nonmonotonic sample")
            points.append((t, count))
    before = [p for p in points if p[0] < start]
    inside = [p for p in points if start <= p[0] < end]
    after = [p for p in points if p[0] >= end]
    if len(before) < 2 or not after:
        raise ValueError("missing sample bracket")
    lo, hi = before[-1], after[0]
    return dict(startup_samples=len(before), startup_bytes=lo[1]-before[0][1],
                startup_seconds=lo[0]-before[0][0],
                startup_max_gap_s=max(b[0]-a[0] for a, b in zip(before, before[1:])),
                warmup_samples=len(inside), bracket_bytes=hi[1]-lo[1],
                bracket_lead_s=start-lo[0], bracket_lag_s=hi[0]-end,
                overlaps_next=hi[0] > rows[1]["wall"],
                interior_bytes=inside[-1][1]-inside[0][1] if len(inside) >= 2 else None)


def eligible(arm):
    return (arm["gates"] == ["pass"] and arm["warmup"] == "pass"
            and bool(arm["measured"]) and all(x == "pass" for x in arm["measured"]))


def collect(root):
    pairs, evidence = [], {}
    for series in ("timed", "cross", "inc", "slot"):
        arms = summarize(root, series)["arms"]
        for a, b in (arms[:2], arms[2:]):
            if eligible(a) and eligible(b):
                pairs.append([a["arm"], b["arm"]])
        for arm in arms:
            path = root/"night"/arm["arm"]
            evidence[arm["arm"]] = envelopes(load_jsonl(path/"samples"), load_jsonl(path/"results"))
    return dict(strict_adjacent_pairs=pairs, envelopes=evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(collect(parser.parse_args().root), indent=2))
