"""Detect stale answers when a fixed-length table edit crosses a snapshot boundary."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen

from prefix_screen import boundary, digest, post, pressure_delta, query


def fixture(size, key):
    table = "".join(f"Item {i:02d} = {1000+i*37}\n" for i in range(size))
    original = "Look up the following entries. Reply with just the four digits.\n" + table
    original += f"Item {key:02d} ="
    old = str(1000+key*37)
    new = "8" + old[1:]
    return original, original.replace(f"= {old}\n", f"= {new}\n"), old, new


def tokens(port, prompt):
    with post(port, "tokenize", {"content": prompt, "add_special": False}) as response:
        return json.load(response)["tokens"]


def check(row, expected, truth=None):
    t = row["timings"]
    if (row["answer"] != expected or row["text_sha256"] != digest(expected)
            or row["finish"] != "stop" or row["done"] is not True):
        raise ValueError(f"wrong or stale answer for item {row['key']}")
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
                    or row["text_sha256"] != truth["text_sha256"]
                    or t["predicted_n"] != ref["predicted_n"]):
                raise ValueError("uncached truth mismatch")
            if t["cache_n"] > row["edit_offset"]:
                raise ValueError("restore exceeds conservative raw edit offset")


def run(port, output):
    with urlopen(f"http://127.0.0.1:{port}/slots", timeout=5) as response:
        slots = json.load(response)
        if len(slots) != 1 or slots[0]["is_processing"]:
            raise ValueError("need one idle slot")
    origin = boundary()[0]
    for size, key in [(48, 5), (48, 45), (80, 77), (80, 5)]:
        original, edited, old, new = fixture(size, key)
        a, b = tokens(port, original), tokens(port, edited)
        changes = [i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]]
        if len(a) != len(b) or len(changes) != 1:
            raise ValueError("expected one changed raw token")
        truth = None
        for index, (prompt, answer) in enumerate([(edited, new), (original, old), (edited, new)]):
            start = boundary()
            row = query(port, index, index == 2, prompt, answer)
            end = boundary()
            _, (mem, io) = pressure_delta(start, end)
            row.pop("time")
            row.update(size=size, key=key, raw_tokens=len(a), edit_offset=changes[0],
                       start_s=start[0]-origin, end_s=end[0]-origin,
                       memory_some_us=mem, io_some_us=io)
            print(json.dumps(row), file=output, flush=True)
            check(row, answer, truth)
            if index == 0:
                truth = row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    with args.output.open("x") as stream:
        run(args.port, stream)
