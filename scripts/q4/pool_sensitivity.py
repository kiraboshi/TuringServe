"""Local equal-byte capacity sensitivity on the historical route-1 trace."""
import argparse
import json
from itertools import combinations
from math import gcd
from pathlib import Path

from replay_routes import SIZES, load, replay

STOCK = (7280, 2184, 1456)


def candidates():
    yield STOCK
    for i, j in combinations(range(3), 2):
        unit = gcd(SIZES[i], SIZES[j])
        for scale in (-2, -1, 1, 2):
            counts = list(STOCK)
            counts[i] += scale*(SIZES[j]//unit)
            counts[j] -= scale*(SIZES[i]//unit)
            yield tuple(counts)


def select(rows):
    screen = []
    for counts in candidates():
        task = replay(rows, counts, through_first=True)[1]
        screen.append(dict(slots=counts, task19_bytes=task["decode_bytes"]))
    best = min(screen, key=lambda r: (r["task19_bytes"], r["slots"] != STOCK, r["slots"]))
    return dict(task19=screen, frozen=best["slots"])


def score(rows, frozen):
    return {key: replay(rows, counts)[1:] for key, counts in
            (("stock", STOCK), ("selected", frozen))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--frozen", type=Path, help="score a previously saved selection")
    args = parser.parse_args()
    rows = load(args.log)
    replay(rows, (5820, 1746, 1164), verify=True)
    result = select(rows)
    if args.frozen:
        if json.loads(args.frozen.read_text()) != json.loads(json.dumps(result)):
            parser.error("selection differs from frozen task 19 screen")
        result.update(score(rows, result["frozen"]))
    print(json.dumps(result, indent=2))
