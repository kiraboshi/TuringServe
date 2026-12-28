"""Offline comparison of project2 OFF and ON captures. No timing verdicts."""
import argparse
import json
from pathlib import Path

from review_io import counters, require
from validate_capture import intervals, load_capture, review

COMMON = ("width", "unique", "bytes", "reads", "cached", "misses", "bypass",
          "direct", "naps_total", "inline_ids", "pairs")


def compare(off, on):
    # Both arms must independently match the same fixed prompt, answer hashes,
    # generated counts, cache policy and complete request boundaries.
    reports = {name: review(*capture, trace=name == "ON")
               for name, capture in (("OFF", off), ("ON", on))}
    first = None
    counts = {}
    spans = [intervals(capture[0]) for capture in (off, on)]
    for i, name in enumerate(("warmup", "measured")):
        a, b = ([counters(line) for line in arm[i] if line.startswith("q4-io ")] for arm in spans)
        require(len(a) == len(b) == (16 if i == 0 else 384), "unaligned steps")
        different = 0
        for step, (left, right) in enumerate(zip(a, b)):
            delta = {key: {"OFF": left[key], "ON": right[key]}
                     for key in COMMON if left[key] != right[key]}
            if delta:
                different += 1
                if first is None:
                    first = dict(request=name, step=step, phase="decode" if step else "prefill",
                                 differences=delta)
        counts[name] = dict(steps=len(a), differing_steps=different)
    return dict(fixture_match=True, common_counters_match=first is None, requests=counts,
                first_divergence=first, pressure={arm: r["pressure"] for arm, r in reports.items()},
                pressure_eligible=all(r["pressure_eligible"] for r in reports.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("off", type=Path)
    parser.add_argument("on", type=Path)
    args = parser.parse_args()
    try:
        require(args.off.resolve() != args.on.resolve(), "expected distinct evidence directories")
        result = compare(load_capture(args.off), load_capture(args.on))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["common_counters_match"] and result["pressure_eligible"] else 1)
