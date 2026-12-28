"""Offline client latency for the original trace-off cross-prompt series only."""
import argparse
import json
from pathlib import Path

from cross_project import ARMS, check
from projection_pressure import classify, interval
from review_decode_screen import load_jsonl, number
from review_io import require
from rotated_project import NAMES, check_timing


def summarize(root):
    rows, clean, report = {}, {}, []
    seen = set()
    last = 0
    for arm in ARMS:
        path = root / ("cross" + arm)
        for name in ("results", "env", "preflight.jsonl"):
            info = (path/name).stat()
            key = info.st_dev, info.st_ino
            require(key not in seen, "shared archive file")
            seen.add(key)
        env = (path/"env").read_text().splitlines()
        mode = "0" if arm.startswith("A") else "2"
        keys = ("TURINGSERVE_Q4_PROJECT=", "TURINGSERVE_Q4_IO=", "TURINGSERVE_Q4_STAGE_TRACE=")
        require([s for s in env if s.startswith(keys)] == [keys[0]+mode], "wrong mode or tracing")
        gates = [classify(p["memory_pct"], p["io_pct"]) for p in load_jsonl(path/"preflight.jsonl")]
        require(gates and gates[-1] == "pass" and "pass" not in gates[:-1], "preflight sequence")
        records = load_jsonl(path/"results")
        require(len(records) == 4, "expected one warmup and three responses")
        clean[arm] = len(gates) == 1
        rows[arm] = []
        previous = 0
        for i, row in enumerate(records):
            check(row, i, previous)
            decode = check_timing(row, previous)
            previous = row["end_s"]
            duration = previous - row["start_s"]
            require(row["wall"] > last, "archive launch order")
            last = row["wall"]
            passed = interval(duration, row["memory_some_us"], row["io_some_us"]) == "pass"
            clean[arm] &= passed
            if i:
                prompt = row["timings"].get("prompt_ms")
                require(number(prompt) and 0 < prompt <= 1000*duration + 0.001, "invalid prompt timing")
                rows[arm].append(dict(ttft_ms=row["ttft_ms"], prompt_ms=prompt,
                                      residual_ms=row["ttft_ms"]-prompt, wall_ms=1000*duration,
                                      decode_ms=decode, passed=passed))
    # Savings are stock minus mode 2 even when mode 2 launched first.
    for order, a, b in (("AB", "A1", "B1"), ("BA", "A2", "B2")):
        for name, x, y in zip(NAMES, rows[a], rows[b]):
            report.append(dict(order=order, fixture=name, measured_pass=x["passed"] and y["passed"],
                               strict_pair_pass=clean[a] and clean[b],
                               saved_ms={k: x[k]-y[k] for k in (
                                   "ttft_ms", "prompt_ms", "residual_ms", "wall_ms", "decode_ms")},
                               wall_reduction_pct=100*(1-y["wall_ms"]/x["wall_ms"])))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(summarize(parser.parse_args().root), indent=2))
