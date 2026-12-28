"""Summarize single-slot Qwen4 q4-io logs with one prefill row per request."""
import argparse
import json
import re
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def counters(line):
    row = {}
    for field in line.split("q4-io ", 1)[1].split():
        key, _, value = field.partition("=")
        require(key not in row and value.isdecimal(), "malformed q4-io field")
        row[key] = int(value)
    require({"width", "unique", "cached", "misses", "bytes", "bypass"} <= row.keys(),
            "missing counters")
    return row


def size_counts(misses, payload):
    # Eight routes for each of 80 gate/up, 24 IQ3_S and 16 IQ4_XS matrices.
    # Relative to the smallest matrix, each larger one adds 12 or 38 blocks.
    extra, remainder = divmod(payload - 401408*misses, 4096)
    if remainder or extra < 0:
        return
    for large in range(min(misses, 16*8) + 1):
        medium, rest = divmod(extra - 38*large, 12)
        small = misses - medium - large
        if not rest and 0 <= medium <= 24*8 and 0 <= small <= 80*8:
            yield small, medium, large


def feasible_payload(misses, payload):
    return next(size_counts(misses, payload), None) is not None


def class_bounds(steps):
    """Sum marginal extrema per step. Different extrema need not coexist."""
    low, high, unique = [0]*3, [0]*3, 0
    for row in steps:
        options = list(size_counts(row["misses"], row["bytes"]))
        require(options, "no feasible class counts")
        unique += len(options) == 1
        for i, values in enumerate(zip(*options)):
            low[i] += min(values)
            high[i] += max(values)
    return dict(unique_steps=unique, minimum=low, maximum=high)


def summarize(task, rows, predicted, bounds=False):
    require(predicted >= 2 and len(rows) == predicted, "incomplete or extra steps")
    # In these logs the final down projection can have width 1 even in prefill.
    require(rows[0]["unique"] > 320 and rows[0]["cached"] < 120, "ambiguous prefill")
    steps = rows[1:]
    for r in steps:
        require((r["width"], r["unique"], r["cached"]) == (1, 320, 120),
                "expected 40 layers, eight distinct routes and three cached matrices each")
        m = r["misses"]
        require(r["bypass"] <= m <= 960, "invalid miss count")
        require(feasible_payload(m, r["bytes"]),
                "unexpected expert payload")
        if "direct" in r:
            require(r["direct"] <= r["bytes"], "direct exceeds total")
    total = sum(r["bytes"] for r in steps)
    missed = sum(r["misses"] for r in steps)
    direct = sum(r["direct"] for r in steps) if all("direct" in r for r in steps) else None
    result = dict(direct_bytes=direct, task=task, predicted=predicted, steps=len(steps), lookups=960*len(steps),
                misses=missed, bypass=sum(r["bypass"] for r in steps), payload_bytes=total,
                bytes_per_miss=total/missed if missed else None,
                bytes_per_step=total/len(steps))
    if bounds:
        result["class_bounds"] = class_bounds(steps)
    return result


def review(log, bounds=False):
    models = re.findall(r"loading model '([^']+)'", log)
    require(len(models) == 1 and Path(models[0]).name ==
            "Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf", "unexpected model")
    require(re.findall(r"initializing slots, n_slots = (\d+)", log) == ["1"]
            and "no implementations specified for speculative decoding" in log,
            "need one single-slot run without speculation")
    results = []
    task, predicted, rows = None, None, []
    for line in log.splitlines():
        if "q4-io " in line:
            require(task is not None and predicted is None, "unassigned counters")
            rows.append(counters(line))
            continue
        match = re.search(r"id\s+(\d+) \| task (\d+) \|\s+(.*)", line)
        if not match:
            require("processing task," not in line and "stop processing:" not in line,
                    "ambiguous task boundary")
            continue
        slot, tid, event = match.groups()
        if event.startswith("processing task"):
            require(slot == "0" and task is None and "is_child = 0" in event, "overlap")
            task, rows, predicted = tid, [], None
        elif event.startswith(("eval time", "stop processing")):
            require(slot == "0" and tid == task, "task mismatch")
            if event.startswith("eval time"):
                count = re.search(r"/\s*(\d+) tokens", event)
                require(predicted is None and count, "missing or duplicate timing")
                predicted = int(count[1])
            else:
                require(predicted is not None and event.endswith("truncated = 0"),
                        "truncated or missing timing")
                results.append(summarize(int(task), rows, predicted, bounds))
                task = None
    require(task is None and results, "unfinished or empty log")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--bounds", action="store_true", help="include per-size miss bounds")
    args = parser.parse_args()
    try:
        print(json.dumps(review(args.log.read_text(), args.bounds), indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))
