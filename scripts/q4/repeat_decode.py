"""Screen four consecutive uncached responses to one fixed prompt on Linux."""
import argparse
import json
import time
from pathlib import Path
from urllib.request import urlopen

from cold_screen import EXPECTED, MODEL, PROMPTS, digest, parse_stream
from prefix_screen import post


def pressure():
    counters = {}
    for resource in ("memory", "io"):
        for line in Path("/proc/pressure", resource).read_text().splitlines():
            kind = line.split()[0]
            counters[resource+"_"+kind+"_us"] = int(line.split("total=")[1])
    if len(counters) != 4:
        raise ValueError("missing PSI counters")
    return counters


def run(port, output, *, fixtures=(0, 0, 0, 0), counts=(56,), on_row=None):
    with urlopen(f"http://127.0.0.1:{port}/slots", timeout=5) as response:
        slots = json.load(response)
        if len(slots) != 1 or slots[0]["is_processing"]:
            raise ValueError("need one idle slot")
    origin = time.monotonic()
    for position, index in enumerate((0, *fixtures)):
        limit = 384 if position else 16
        payload = dict(model=MODEL, stream=True, temperature=0, seed=42, cache_prompt=False,
                       max_tokens=limit, messages=[dict(role="user", content=PROMPTS[index])])
        before = pressure()
        wall = time.time()
        start = time.monotonic()
        with post(port, "v1/chat/completions", payload) as response:
            row = parse_stream(response, start, limit)
        end = time.monotonic()
        delta = {k: v-before[k] for k, v in pressure().items()}
        match = row["text_sha256"] == EXPECTED[index] if position else None
        row.update(position=position, prompt_sha256=digest(PROMPTS[index]), match=match,
                   wall=wall, start_s=start-origin, end_s=end-origin, **delta)
        print(json.dumps(row), file=output, flush=True)
        if on_row is not None:
            on_row(row)
        if match is False or row["timings"]["prompt_n"] != counts[index] or min(delta.values()) < 0:
            raise ValueError("invalid reference, prompt count or pressure interval")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    with args.output.open("x") as stream:
        run(args.port, stream)
