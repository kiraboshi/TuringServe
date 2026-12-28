"""Compare opener flags after an identical uncached reset before each arm."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen

from length_screen import cases
from prefix_screen import boundary, pressure_delta, query


def run(port, output, reverse=False):
    with urlopen(f"http://127.0.0.1:{port}/slots", timeout=5) as response:
        slots = json.load(response)
        if len(slots) != 1 or slots[0]["is_processing"]:
            raise ValueError("need one idle slot")
    origin = boundary()[0]
    for size in (16, 48, 80):
        fixture = list(cases(size))
        for enabled in ((True, False) if (size == 48) != reverse else (False, True)):
            for i in (-1, 0, 1, 2, 3):
                prompt, answer = fixture[i]
                start = boundary()
                row = query(port, i, i > 0 or (i == 0 and enabled), prompt, answer)
                end = boundary()
                _, (mem, io) = pressure_delta(start, end)
                row.pop("time")
                row.update(size=size, opener=enabled, start_s=start[0]-origin, end_s=end[0]-origin,
                           memory_some_us=mem, io_some_us=io)
                print(json.dumps(row), file=output, flush=True)
                if not row["match"] or (i == -1 and row["timings"]["cache_n"]):
                    raise ValueError("lookup or reset failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    with args.output.open("x") as stream:
        run(args.port, stream, args.reverse)
