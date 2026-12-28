"""Join the synthetic boundary trial to a single-slot log and check raw and inferred offsets."""
import argparse
import json
import re
from pathlib import Path

from boundary_screen import PADS, changed, check, digest, prompts
from verify_task_log import parse_log, verify


def enrich(rows, log):
    launches, created, restored, problems = parse_log(log)
    if problems or len(launches) != 10 or len(rows) != 9:
        raise ValueError("expected warmup and nine launches without parser errors")
    lines = Path(log).read_text().splitlines()
    for task, row in zip(launches[1:], rows):
        events = [line for line in lines if f"| task {task} |" in line]
        checks = re.findall(r"Checking checkpoint with \[(\d+), (\d+)\] against (\d+)\.", "\n".join(events))
        values = dict(task=task, created=created.get(task, []), restored=restored.get(task, []),
                      comparisons=[list(map(int, c)) for c in checks],
                      full_replay=any("forcing full prompt re-processing" in s for s in events))
        for key, value in values.items():
            if row.setdefault(key, value) != value:
                raise ValueError(f"task {task} mismatched {key}")
    if verify(log, rows, expected_tasks=9)["issues"]:
        raise ValueError("invalid launch order")


def score(rows):
    if len(rows) != 9:
        raise ValueError("incomplete boundary sweep")
    summary = []
    base = len(rows[-1]["ids"])
    for j, pad in enumerate(PADS):
        original, edited, old, new = prompts(pad)
        group = rows[3*j:3*j+3]
        truth, seed, test = group
        offset = changed(seed["ids"], truth["ids"])
        if test["ids"] != truth["ids"] or len(test["ids"]) != base+pad:
            raise ValueError("edited sequence or padding mismatch")
        for i, row in enumerate(group):
            if (row["index"] != i or row["pad"] != pad or row["reuse"] is not (i == 2)
                    or row["prompt_sha256"] != digest(original if i == 1 else edited)
                    or row["edit_offset"] != offset or row["match"] is not True):
                raise ValueError("fixture mismatch")
            check(row, old if i == 1 else new, truth if i else None)
            count = row["timings"]["cache_n"]
            if row["restored"] != ([count] if count else []):
                raise ValueError("restoration disagrees with timing")
        (lo, hi, threshold), = test["comparisons"]
        snapshot = hi + 1
        inferred = threshold + 1
        if lo != hi or seed["created"] != [snapshot] or threshold <= 0:
            raise ValueError("unexpected checkpoint comparison")
        if count not in (0, snapshot) or count > inferred or test["full_replay"] != (count == 0):
            raise ValueError("unexpected checkpoint decision")
        summary.append(dict(pad=pad, snapshot=snapshot, inferred_prefix=inferred,
                            relative=inferred-snapshot, restored=count, raw_offset=offset))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.results.read_text().splitlines()]
    if args.log:
        enrich(rows, args.log)
    print(json.dumps(score(rows), indent=2))
    if args.export:
        with args.export.open("x") as out:
            for row in rows:
                print(json.dumps(row), file=out)
