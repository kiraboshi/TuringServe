"""Compare cache policies on a frozen code-selection conversation, stopping on first error."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen

from coding_fixture import requests
from prefix_screen import boundary, digest, pressure_delta, query_messages, warmup

POLICIES = ("cold", "always", "cold-opener")
RESET = dict(turn=-1, messages=[dict(role="user", content="Return only the number of minutes in two hours.")],
             cache_prompt=False, expected="120")


def history(messages):
    return json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def validate(row, request, reference=None):
    t = row["timings"]
    expected = request["expected"]
    if (row["answer"] != expected or row["text_sha256"] != digest(expected)
            or row["match"] is not True or row["done"] is not True or row["finish"] != "stop"):
        raise ValueError(f"wrong or incomplete answer at {row['policy']} turn {row['index']}")
    if (row["prompt_sha256"] != digest(history(request["messages"]))
            or row["index"] != request["turn"] or row["reuse"] is not request["cache_prompt"]):
        raise ValueError("history or policy mismatch")
    if (t["cache_n"] < 0 or (not row["reuse"] and t["cache_n"])
            or t["prompt_n"] <= 0 or t["predicted_n"] <= 0):
        raise ValueError("invalid counts")
    if reference is not None:
        ref = reference["timings"]
        if (ref["prompt_n"] != t["prompt_n"] + t["cache_n"]
                or ref["predicted_n"] != t["predicted_n"]):
            raise ValueError("cold reference count mismatch")


def run(port, output, warm_psi=False):
    with urlopen(f"http://127.0.0.1:{port}/slots", timeout=5) as r:
        slots = json.load(r)
        if len(slots) != 1 or slots[0]["is_processing"]:
            raise ValueError("need one idle slot")
    if warm_psi:
        warmup(port)
    origin = boundary()[0]
    cold = {}
    for policy in POLICIES:
        for req in (RESET, *requests(policy)):
            i = req["turn"]
            start = boundary()
            row = query_messages(port, i, req["cache_prompt"], req["messages"],
                                 req["expected"], history(req["messages"]))
            end = boundary()
            _, (mem, io) = pressure_delta(start, end)
            row.pop("time")
            row.update(policy=policy, match=row["answer"] == req["expected"],
                       start_s=start[0]-origin, end_s=end[0]-origin,
                       memory_some_us=mem, io_some_us=io)
            print(json.dumps(row), file=output, flush=True)
            validate(row, req, cold.get(i))
            if policy == "cold":
                cold[i] = row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--warm-psi", action="store_true")
    args = parser.parse_args()
    with args.output.open("x") as stream:
        run(args.port, stream, args.warm_psi)
