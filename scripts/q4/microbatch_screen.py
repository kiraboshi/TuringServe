"""Single-slot, cold Qwen4 prefill measurements for an externally configured server."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen

from length_screen import cases
from prefix_screen import boundary, digest, pressure_delta, query, warmup


def validate(row, size):
    prompt, answer = list(cases(size))[1]
    t = row["timings"]
    if (row["prompt_sha256"] != digest(prompt) or row["answer"] != answer
            or row["text_sha256"] != digest(answer) or row["match"] is not True
            or row["finish"] != "stop" or row["done"] is not True
            or row["reuse"] is not False or t["cache_n"] != 0
            or t["prompt_n"] != {48: 570, 80: 922}[size] or t["predicted_n"] != 5
            or not 0 < t["prompt_ms"] < float("inf") or not 0 < row["ttft_ms"] < float("inf")):
        raise ValueError("fixture, prompt cache, stream or timing mismatch")


def run(port, output, warm_psi=False):
    with urlopen(f"http://127.0.0.1:{port}/slots", timeout=5) as response:
        slots = json.load(response)
        if len(slots) != 1 or slots[0]["is_processing"]:
            raise ValueError("need one idle slot")
    if warm_psi:
        warmup(port)
    origin = boundary()[0]
    for index, size in enumerate((48, 80, 80, 48)):
        prompt, answer = list(cases(size))[1]
        start = boundary()
        row = query(port, index, False, prompt, answer)
        end = boundary()
        _, (mem, io) = pressure_delta(start, end)
        row.pop("time")
        row.update(size=size, start_s=start[0]-origin, end_s=end[0]-origin,
                   memory_some_us=mem, io_some_us=io)
        print(json.dumps(row), file=output, flush=True)
        validate(row, size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--warm-psi", action="store_true", help="warm up and gate on Linux PSI")
    args = parser.parse_args()
    with args.output.open("x") as stream:
        run(args.port, stream, args.warm_psi)
