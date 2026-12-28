"""Probe one-token edits around the final 128-token prefill chunk."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen

from edit_screen import fixture, tokens
from prefix_screen import boundary, digest, pressure_delta, query

KEY = 37
PADS = (2, 1, 0)


def prompts(pad):
    original, edited, old, new = fixture(48, KEY)
    for i in range(40, 40+pad):
        label = f"Item {i} = "
        original = original.replace(label, label+" ")
        edited = edited.replace(label, label+" ")
    return original, edited, old, new


def changed(a, b):
    diff = [i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]]
    if len(a) != len(b) or len(diff) != 1:
        raise ValueError("expected one changed raw token")
    return diff[0]


def check(row, answer, truth=None):
    t = row["timings"]
    if row["answer"] != answer or row["text_sha256"] != digest(answer):
        raise ValueError("incorrect or stale answer")
    if row["finish"] != "stop" or row["done"] is not True:
        raise ValueError("incomplete stream")
    if t["prompt_n"] <= 0 or t["cache_n"] < 0 or t["predicted_n"] <= 0:
        raise ValueError("invalid counts")
    if not row["reuse"] and t["cache_n"]:
        raise ValueError("unexpected cache hit")
    if truth:
        ref = truth["timings"]
        if t["prompt_n"] + t["cache_n"] != ref["prompt_n"]:
            raise ValueError("different rendered lengths")
        if row["reuse"]:
            if (row["prompt_sha256"] != truth["prompt_sha256"]
                    or t["predicted_n"] != ref["predicted_n"]):
                raise ValueError("uncached truth mismatch")
            if t["cache_n"] > row["edit_offset"] + ref["prompt_n"] - len(row["ids"]):
                raise ValueError("restore exceeds even the maximum template allowance")


def run(port, output):
    with urlopen(f"http://127.0.0.1:{port}/slots", timeout=5) as r:
        slots = json.load(r)
        if len(slots) != 1 or slots[0]["is_processing"]:
            raise ValueError("need one idle slot")
    origin = boundary()[0]
    base = len(tokens(port, prompts(0)[0]))
    for pad in PADS:
        original, edited, old, new = prompts(pad)
        a, b = tokens(port, original), tokens(port, edited)
        offset = changed(a, b)
        if len(a) != base + pad:
            raise ValueError(f"padding {pad} added {len(a)-base} tokens")
        truth = None
        for i, (prompt, answer) in enumerate([(edited, new), (original, old), (edited, new)]):
            start = boundary()
            row = query(port, i, i == 2, prompt, answer)
            end = boundary()
            _, (mem, io) = pressure_delta(start, end)
            row.pop("time")
            row.update(pad=pad, ids=a if i == 1 else b, edit_offset=offset,
                       start_s=start[0]-origin, end_s=end[0]-origin,
                       memory_some_us=mem, io_some_us=io)
            print(json.dumps(row), file=output, flush=True)
            check(row, answer, truth)
            if i == 0:
                truth = row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    with args.output.open("x") as stream:
        run(args.port, stream)
