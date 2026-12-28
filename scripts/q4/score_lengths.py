"""Validate a cold/always-on length sweep and expose the unrelated-control floor."""
import argparse
import json
import math
from pathlib import Path

from length_screen import cases, digest


def score(rows):
    if len(rows) != 24:
        raise ValueError("expected 24 requests")
    summary = []
    previous = 0
    for offset, size in enumerate((16, 48, 80)):
        group = rows[8*offset:8*offset+8]
        for j, row in enumerate(group):
            i = j % 4
            prompt, answer = list(cases(size))[i]
            if (row["size"] != size or row["index"] != i or row["reuse"] is not (j >= 4)
                    or row["match"] is not True or row["answer"].strip() != answer
                    or row["text_sha256"] != digest(row["answer"])
                    or row["prompt_sha256"] != digest(prompt)
                    or row["finish"] != "stop" or row["done"] is not True):
                raise ValueError(f"invalid fixture or stream at size {size} request {j}")
            cold = group[i]
            t = row["timings"]
            c = t["cache_n"]
            if (any(type(t[k]) is not int for k in ("cache_n", "prompt_n", "predicted_n"))
                    or c < 0 or t["prompt_n"] <= 0 or t["predicted_n"] <= 0
                    or (j <= 4 and c != 0)
                    or c+t["prompt_n"] != cold["timings"]["prompt_n"]
                    or t["predicted_n"] != cold["timings"]["predicted_n"]
                    or row["text_sha256"] != cold["text_sha256"]):
                raise ValueError("count or parity mismatch")
            if "restored" in row and row["restored"] != ([c] if c else []):
                raise ValueError("logged restoration disagrees with cache count")
            if not (previous <= row["start_s"] < row["end_s"] < math.inf
                    and 0 < row["ttft_ms"] < math.inf
                    and min(row["memory_some_us"], row["io_some_us"]) >= 0):
                raise ValueError("invalid request timing")
            previous = row["end_s"]
        floor = group[7]["timings"]["cache_n"]
        for i in (1, 2):
            cached = group[i+4]["timings"]["cache_n"]
            summary.append(dict(size=size, index=i, cached=cached, unrelated=floor,
                                above_control=cached > floor, cold_ms=group[i]["ttft_ms"],
                                reuse_ms=group[i+4]["ttft_ms"]))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    with parser.parse_args().results.open() as stream:
        print(json.dumps(score([json.loads(line) for line in stream]), indent=2))
