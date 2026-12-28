"""Compare equal-length ends of the project2 single-slot Q4_IO archive."""
import argparse
import json
from pathlib import Path
from statistics import mean, quantiles

from review_io import counters, require, review


def distribution(values):
    q1, median, q3 = quantiles(values, n=4, method="inclusive")
    return dict(mean=mean(values), q1=q1, median=median, q3=q3)


def compare(rows, width):
    require(2 <= width <= len(rows)//2, "windows too short or overlapping")
    for row in rows:
        require(all(row.get(k) == v for k, v in
                    dict(reads=40, pairs=40, inline_ids=120, bypass=0).items()),
                "unexpected route or pair counts")
        require(row.get("direct") == row["bytes"] and {"wait_us", "stage_us"} <= row.keys(),
                "need pinned-source bytes and both timers")
    def describe(window):
        return {name: distribution([row[key]/scale for row in window])
                for name, key, scale in (("misses", "misses", 1), ("MiB", "bytes", 2**20),
                                         ("wait_ms", "wait_us", 1000), ("stage_us", "stage_us", 1))}
    return dict(early=describe(rows[:width]), late=describe(rows[-width:]))


def analyze(log, width):
    tasks = review(log)
    require([t["predicted"] for t in tasks] == [16, 384], "expected warmup and one response")
    rows = [counters(line) for line in log.splitlines() if "q4-io " in line]
    require(all("naps_total" in r for r in rows[16:]) and
            all(b["naps_total"] - a["naps_total"] == 40 for a, b in zip(rows[16:], rows[17:])),
            "expected 40 nap requests per step")
    return compare(rows[17:], width)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--width", type=int, default=96)
    args = parser.parse_args()
    print(json.dumps(analyze(args.log.read_text(), args.width), indent=2))
