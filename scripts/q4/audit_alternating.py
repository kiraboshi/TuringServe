"""Audit a prefix of the isolated SM75 series using local audit.jsonl files only."""
import argparse
import json
import math
from pathlib import Path

from alternating import ARMS, check, plan
from renderer_parity import PINS, require


def pressure(row, arm, stage):
    dt = row["seconds"]
    require(type(dt) in (int, float) and math.isfinite(dt) and dt > 0, "invalid duration")
    window = row["event"] == "pressure"
    require(not window or dt >= 5, "short pressure window")
    failed = []
    values = {}
    for resource, limit in (("memory", 10000), ("io", 20000)):
        delta = row[resource if window else resource + "_some_us"]
        require(type(delta) is int and delta >= 0, "invalid pressure delta")
        values[resource + "_us"] = delta
        if delta >= limit * dt:
            failed.append(resource)
    if failed:
        return dict(arm=arm, stage=stage, failed=failed, seconds=dt, **values)
    return None


def audit_arm(arm, rows, refs):
    require(rows and all(math.isfinite(r["t"]) and r["t"] >= 0 for r in rows), "bad timestamps")
    require(all(a["t"] <= b["t"] for a, b in zip(rows, rows[1:])), "time reversal")
    samples = [r for r in rows if r["event"] == "sample"]
    require(samples and samples[0]["free_mb"] > 7000 and samples[0]["cpu"] < 79
            and samples[0]["gpu"] < 65, "startup guard")
    for s in samples:
        require(s["ac"] == 1 and s["other"] == 0 and not s["slow"]
                and s["cpu"] < 94 and s["gpu"] < 83
                and s["throttle"] == samples[0]["throttle"], "runtime guard")
    events = iter(r for r in rows if r["event"] != "sample")

    def take(kind, **fields):
        r = next(events, None)
        require(r and r["event"] == kind and all(r[k] == v for k, v in fields.items()),
                "missing or inconsistent " + kind)
        return r

    def verified():
        return take("verified", auth=True, lab=False, warmup=False, thinking=0, project=0,
                    listener="127.0.0.1:1248")["inodes"]

    def request(number, path):
        take("request", number=number, path="/" + path)
        take("status", number=number, status=200)

    take("hashes")
    stop = pressure(take("pressure"), arm, "pre_start")
    count = 0
    if not stop:
        mappings = verified()
        stop = pressure(take("pressure"), arm, "post_ready")
        for i, (key, cache) in enumerate(plan(arm)):
            if stop:
                break
            request(3*i + 1, "apply-template")
            request(3*i + 2, "tokenize")
            rendered, tokens = PINS[key]
            take("pins", index=i, fixture=key, cache=cache, rendered=rendered,
                 tokens=tokens, n=570 if key else 33)
            request(3*i + 3, "v1/chat/completions")
            row = take("result", rendered_sha256=rendered)
            check(row, arm, i, refs)
            count += 1
            stop = pressure(row, arm, f"request_{i}")
            if stop:
                break
            take("lineage")
            if arm.startswith("cold"):
                refs[key] = row
            elif i == 0:
                stop = pressure(take("pressure"), arm, "after_warmup")
        if not stop:
            if not arm.startswith("cold"):
                take("survival")
            require(verified() == mappings, "mapping drift")
        take("cleanup", calls=3*count, code=0, launches=count, stops=count,
             clear=True, key_removed=True)
    require(next(events, None) is None, "unexpected activity after stop")
    return count, stop


def audit(series):
    require(series and list(series) == list(ARMS[:len(series)]), "nonconsecutive arms")
    refs = {}
    total = comparisons = 0
    stop = None
    for arm, rows in series.items():
        require(not stop, "later arm after failure")
        count, stop = audit_arm(arm, rows, refs)
        total += count
        if not arm.startswith("cold"):
            comparisons += max(0, count - 2)
    require(stop or len(series) == len(ARMS), "unexplained incomplete series")
    return dict(status="pressure_stop" if stop else "records_complete", stop=stop,
                generations=total, pin_checks=2*total, cold_references=len(refs),
                table_turns_in_comparison_arms=comparisons, latency_verdict="unassessed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    try:
        series = {}
        for arm in ARMS:
            if (root / arm).exists():
                with (root / arm / "audit.jsonl").open() as f:
                    series[arm] = [json.loads(line) for line in f]
        print(json.dumps(audit(series), sort_keys=True))
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        parser.error("incomplete, unsupported or inconsistent series evidence")
