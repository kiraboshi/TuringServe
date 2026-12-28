"""Check same-slot reuse across table lengths, including an unrelated final request."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen

from prefix_screen import boundary, digest, pressure_delta, query


def cases(size):
    table = "".join(f"Item {i:02d} = {1000+i*37}\n" for i in range(size))
    prefix = "Look up the following entries. Reply with just the four digits.\n" + table
    keys = (5, 12, 12) if size == 16 else (17, 34, 34)
    for key in keys:
        yield prefix + f"Item {key:02d} =", str(1000+key*37)
    yield "Return only the number of minutes in two hours.", "120"


def run(port, output):
    with urlopen(f"http://127.0.0.1:{port}/slots", timeout=5) as response:
        slots = json.load(response)
        if len(slots) != 1 or slots[0]["is_processing"]:
            raise ValueError("need one idle slot")
    controls = {}
    origin = boundary()[0]
    for size in (16, 48, 80):
        for reuse in (False, True):
            for i, (prompt, expected) in enumerate(cases(size)):
                start = boundary()
                row = query(port, i, reuse, prompt, expected)
                end = boundary()
                _, (mem, io) = pressure_delta(start, end)
                row.pop("time")
                row.update(size=size, start_s=start[0]-origin, end_s=end[0]-origin,
                           memory_some_us=mem, io_some_us=io)
                print(json.dumps(row), file=output, flush=True)
                t = row["timings"]
                cached = t["cache_n"]
                if not row["match"] or row["prompt_sha256"] != digest(prompt):
                    raise ValueError("incorrect lookup")
                if cached < 0 or t["prompt_n"] <= 0 or t["predicted_n"] <= 0:
                    raise ValueError("invalid counts")
                signature = (row["text_sha256"], t["predicted_n"], cached+t["prompt_n"])
                if not reuse:
                    if cached:
                        raise ValueError("cold request used cache")
                    controls[i] = signature
                elif controls[i] != signature:
                    raise ValueError("cold and cached responses differ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    with args.output.open("x") as stream:
        run(args.port, stream)
