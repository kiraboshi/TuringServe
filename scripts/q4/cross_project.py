"""Run or compare the predeclared lighthouse, cloud and library ABBA fixtures."""
import argparse
import json
from pathlib import Path

from cold_screen import EXPECTED, PROMPTS, digest
from compare_project import ARMS, compare
from repeat_decode import run as stream
from review_decode_screen import load_jsonl, number

COUNTS = (56, 52, 59)
WARM = "c4801451770149169b44f3b6b85247da7aa5e82af69c86c0c407f0b7e61b68c4"


def check_fixture(row, position, previous):
    index = max(0, position-1)
    t = row["timings"]
    if (row["position"] != position or row["prompt_sha256"] != digest(PROMPTS[index])
            or row["text_sha256"] != (EXPECTED[index] if position else WARM)
            or row["match"] is not (True if position else None)
            or row["done"] is not True or row["finish"] != "length"
            or t["cache_n"] != 0 or t["prompt_n"] != COUNTS[index]
            or t["predicted_n"] != (384 if position else 16)):
        raise ValueError(f"fixture mismatch at position {position}")
    start, end, ms = row["start_s"], row["end_s"], t["predicted_ms"]
    if not (all(map(number, (start, end, ms, row["wall"]))) and
            previous <= start < end and ms > 0):
        raise ValueError("invalid timing")
    return index, start, end, ms, t["predicted_n"]


def check(row, position, previous):
    index, start, end, ms, predicted = check_fixture(row, position, previous)
    counters = [row[f"{r}_{k}_us"] for r in ("memory", "io") for k in ("some", "full")]
    if any(type(v) is not int or v < 0 for v in counters):
        raise ValueError("invalid PSI")
    mem, io = [v/1e4/(end-start) for v in counters[::2]]
    return dict(position=position, fixture=index, ms_per_token=ms/predicted,
                psi_memory_pct=mem, psi_io_pct=io, pressure_excluded=mem > 1 or io > 2)


def run(port, output):
    class Checked:
        position = 0
        previous = 0

        def write(self, data):
            output.write(data)
            if data.strip():
                row = json.loads(data)
                check(row, self.position, self.previous)
                self.position += 1
                self.previous = row["end_s"]

        def flush(self):
            output.flush()

    stream(port, Checked(), fixtures=(0, 1, 2), counts=COUNTS)


def review(path):
    rows = load_jsonl(path/"results")
    samples = load_jsonl(path/"samples")
    if len(rows) != 4:
        raise ValueError("expected warmup plus three requests")
    positions = []
    for i, row in enumerate(rows):
        entry = check(row, i, rows[i-1]["end_s"] if i else 0)
        if i:
            end = row["wall"] + (row["end_s"]-row["start_s"])
            if not any(row["wall"] <= s["wall"] <= end and int(s["clocks"].split()[0]) > 0
                       for s in samples):
                raise ValueError("missing clock sample")
            positions.append(entry)
    return dict(valid=True, positions=positions,
                pressure_excluded_positions=[p["position"] for p in positions if p["pressure_excluded"]])


def collect(paths):
    if len(paths) != 4 or len({p.resolve() for p in paths}) != 4:
        raise ValueError("need four distinct arms")
    arms = {name: review(path)["positions"] for name, path in zip(ARMS, paths)}
    return dict(arms=arms, **compare(arms, cross_prompt=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    client = sub.add_parser("run")
    client.add_argument("--port", type=int, required=True)
    client.add_argument("output", type=Path)
    sub.add_parser("score").add_argument("paths", type=Path, nargs=4)
    args = parser.parse_args()
    if args.mode == "run":
        with args.output.open("x") as out:
            run(args.port, out)
    else:
        print(json.dumps(collect(args.paths), indent=2))
