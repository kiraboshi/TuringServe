"""Offline request and checkpoint replay for a single 48-row boundary series."""
import argparse
import json
from pathlib import Path

from r114_opener import (ORDER, digest, evidence, fixture as base_fixture,
                         history_check, number, pressure, require, signature)
from boundary_screen import prompts

PADS = {"C": 1, "C-1": 2, "C+1": 0}
KINDS = ("warmup", "opener", "edit", "unrelated", "truth_opener", "truth_edit")


def fixture(case, hint, pos):
    body, answer = base_fixture(48, False, 0)
    body["cache_prompt"] = pos in (1, 2, 3)
    if hint and pos == 1:
        body["shared_prefix_opener"] = True
    if pos not in (0, 3):
        original, edited, old, new = prompts(PADS[case])
        changed = pos in (2, 5)
        body["messages"][0]["content"] = edited if changed else original
        answer = new if changed else old
    return body, answer


def validate(row, case, hint, pos, last):
    body, answer = fixture(case, hint, pos)
    require(row["position"] == pos and row["kind"] == KINDS[pos]
            and row["request_sha256"] == signature(body)
            and row["prompt_sha256"] == signature(body["messages"]), "request parity")
    require(row["text"] == answer and row["text_sha256"] == digest(answer)
            and row["finish"] == "stop" and row["done"] is True
            and row["match"] is True, "answer parity")
    length = 570 + PADS[case]
    boundary = length - 128
    interior = hint and boundary <= 443
    # Saving the edited end evicts framing only after an interior restore.
    cache = (0, 0, boundary if interior else 13, 0 if interior else 13, 0, 0)[pos]
    total = 33 if pos in (0, 3) else length
    e, t = row["evidence"], row["timings"]
    require(e["disk"] == 0 and e["cache"] == int(body["cache_prompt"])
            and e["hint"] == int(pos == 1 and hint) and e["total"] == total
            and e["lcp"] == (0, 16, 443, 16, 16, 443)[pos], "policy or rendered prefix")
    counts = [t[k] for k in ("cache_n", "prompt_n", "predicted_n")]
    require(all(type(x) is int for x in counts)
            and counts == [cache, total - cache, len(answer) + 1], "token counts")
    require(e["restored"] == ([[cache, cache]] if cache else [])
            and cache <= e["lcp"], "restore bound")
    if pos == 1:
        require(e["created"] == [13, boundary if hint else length], "opener saves")
    if pos == 2:
        require(e["created"] == [length], "edit save")
    start, end = row["start_s"], row["end_s"]
    require(all(number(row[k]) for k in ("start_s", "send_s", "end_s", "wall", "ttft_ms"))
            and last < start <= row["send_s"] < end <= 120
            and row["send_s"] - start <= 0.1 and 0 < row["ttft_ms"] <= 1000*(end-start)
            and all(number(t[k]) and t[k] > 0 for k in ("prompt_ms", "predicted_ms")),
            "timing")
    pressure(row, end - start)


def replay(arms, logs, case):
    require(case in PADS and len(arms) == len(logs) == 4, "need one full ABBA")
    sep = " | processing task, is_child = "
    previous_wall = 0
    for arm, log, hint in zip(arms, logs, ORDER):
        rows = arm["rows"]
        require(arm["hint"] is hint and arm["size"] == 48 and len(rows) == 6,
                "arm order or fixture")
        chunks = log.split(sep)
        require(len(chunks) == 7 and log.count("r114 cache=") == 6
                and "r118 direct" not in log, "task count or direct reuse")
        last = 0
        for pos, row in enumerate(rows):
            actual = evidence(sep.join(chunks[:pos+2]), pos)
            require(dict(actual, tail=None) == row["evidence"], "log mismatch")
            validate(row, case, hint, pos, last)
            require(row["wall"] > previous_wall, "replayed or reordered row")
            previous_wall = row["wall"]
            last = row["end_s"]
        history_check(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=PADS)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    dirs = [args.directory / str(i) for i in range(4)]
    replay([json.loads((d / "pending.json").read_text()) for d in dirs],
           [(d / "server.log").read_text() for d in dirs], args.case)
    print(args.case, "24 requests replayed. Guard audit and scoring are separate.")
