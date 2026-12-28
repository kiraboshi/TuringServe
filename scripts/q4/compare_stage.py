"""Offline comparison of project2 OFF and ON captures. No timing verdicts."""
import argparse
import json
import os
from contextlib import ExitStack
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


def compare_directories(off, on):
    require(not off.samefile(on), "expected distinct evidence directories")
    with ExitStack() as handles:
        seen = set()

        def read(path):
            require(path.is_file(), "expected regular evidence file")
            stream = handles.enter_context(path.open())
            # Check the actual open file, following aliases and retaining its inode.
            info = os.fstat(stream.fileno())
            identity = (info.st_dev, info.st_ino)
            require(identity not in seen, f"shared evidence file: {path.name}")
            seen.add(identity)
            return stream.read()

        return compare(load_capture(off, read), load_capture(on, read))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("off", type=Path)
    parser.add_argument("on", type=Path)
    args = parser.parse_args()
    try:
        result = compare_directories(args.off, args.on)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["common_counters_match"] and result["pressure_eligible"] else 1)
