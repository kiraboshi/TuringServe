"""Compare matched opener policies offline. Keep the independent cold sweep separate."""
import argparse
import json
from pathlib import Path

from review_decode_screen import load_jsonl, number
from review_io import require
from score_lengths import score as lengths
from score_openers import score as openers

GROUPS = {"opener": (0,), "change": (1,), "repeat": (2,), "lookups": (1, 2),
          "table": (0, 1, 2), "unrelated": (3,), "sequence": (0, 1, 2, 3)}


def measure(rows):
    seconds = [r["end_s"] - r["start_s"] for r in rows]
    clean = all(r["memory_some_us"] < 10000*s and r["io_some_us"] < 20000*s
                for r, s in zip(rows, seconds))
    return dict(evaluated=sum(r["timings"]["prompt_n"] for r in rows),
                prefill_ms=sum(r["timings"]["prompt_ms"] for r in rows),
                ttft_ms=sum(r["ttft_ms"] for r in rows), wall_ms=1000*sum(seconds),
                within_bands=clean)


def analyze(sweep, first, reverse):
    lengths(sweep)
    openers(first)
    openers(reverse, reverse=True)
    reference = {}
    for row in sweep + first + reverse:
        t = row["timings"]
        require(all(type(t[k]) is int for k in ("cache_n", "prompt_n", "predicted_n"))
                and row["restored"] == ([t["cache_n"]] if t["cache_n"] else []),
                "invalid counts or restore")
        require(all(number(v) and v > 0 for v in (t["prompt_ms"], row["ttft_ms"], row["end_s"]))
                and number(row["start_s"]), "invalid timing")
        require(all(type(row[k]) is int and row[k] >= 0 for k in ("memory_some_us", "io_some_us")),
                "invalid pressure")
        signature = (t["cache_n"] + t["prompt_n"], t["predicted_n"], row["text_sha256"])
        require(reference.setdefault(row["prompt_sha256"], signature) == signature, "cross-run mismatch")

    output = []
    for size in (16, 48, 80):
        cold = [r for r in sweep if r["size"] == size and not r["reuse"]]
        baseline = {k: measure([cold[i] for i in indices]) for k, indices in GROUPS.items()}
        for order, run in enumerate((first, reverse), 1):
            pair = [r for r in run if r["size"] == size and r["index"] >= 0]
            off, on = ([r for r in pair if r["opener"] is flag] for flag in (False, True))
            groups = {}
            for name, indices in GROUPS.items():
                a, b = (measure([arm[i] for i in indices]) for arm in (off, on))
                saved = {k: b[k] - a[k] for k in ("evaluated", "prefill_ms", "ttft_ms", "wall_ms")}
                groups[name] = dict(off=a, on=b, on_minus_off=saved,
                                    pair_within_bands=a["within_bands"] and b["within_bands"])
            output.append(dict(size=size, order=order, cold_sweep=baseline, matched=groups))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    print(json.dumps(analyze(*(load_jsonl(root / (name + ".jsonl"))
                               for name in ("lengths1", "opener1", "opener2"))), indent=2))
