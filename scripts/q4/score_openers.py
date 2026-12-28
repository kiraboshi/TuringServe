"""Check matched opener histories, text parity, and actual checkpoint restores."""
import argparse
import json
from pathlib import Path

from length_screen import cases, digest


def score(rows, reverse=False):
    if len(rows) != 30:
        raise ValueError("expected 30 requests including six resets")
    reference = {}
    output = []
    last = 0
    for j, row in enumerate(rows):
        size = (16, 48, 80)[j//10]
        enabled = (j % 10 >= 5) != ((size == 48) != reverse)
        i = j % 5 - 1
        prompt, answer = list(cases(size))[i]
        reuse = i > 0 or (i == 0 and enabled)
        if (row["size"] != size or row["opener"] is not enabled
                or row["index"] != i or row["reuse"] is not reuse
                or row["prompt_sha256"] != digest(prompt)
                or row["answer"].strip() != answer or row["match"] is not True
                or row["text_sha256"] != digest(row["answer"])
                or row["finish"] != "stop" or row["done"] is not True):
            raise ValueError(f"invalid fixture at row {j}")
        t = row["timings"]
        c = t["cache_n"]
        if (c < 0 or t["prompt_n"] <= 0 or t["predicted_n"] <= 0
                or (not reuse and c) or row["ttft_ms"] <= 0
                or not last <= row["start_s"] < row["end_s"]
                or ("restored" in row and row["restored"] != ([c] if c else []))):
            raise ValueError(f"invalid counters at row {j}")
        last = row["end_s"]
        signature = (row["text_sha256"], c+t["prompt_n"], t["predicted_n"])
        if reference.setdefault(prompt, signature) != signature:
            raise ValueError(f"parity mismatch at row {j}")
        if i == 3:
            arm = rows[j-4:j+1]
            output.append(dict(size=size, opener=enabled,
                               cached=[r["timings"]["cache_n"] for r in arm],
                               ttft_ms=[round(r["ttft_ms"]) for r in arm]))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    with args.results.open() as stream:
        print(json.dumps(score([json.loads(line) for line in stream], args.reverse)))
