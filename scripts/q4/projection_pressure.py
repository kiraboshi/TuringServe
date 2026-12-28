"""Offline PSI breakdown for the four archived trace-off series and stopped rotation."""
import argparse
import json
from collections import Counter
from pathlib import Path

from review_decode_screen import load_jsonl, number

SERIES = {"timed": ("0220", 4), "cross": ("0220", 3),
          "inc": ("1221", 3), "slot": ("0110", 3), "rotation": ("2", 0)}


def classify(memory, io):
    if not all(number(v) and v >= 0 for v in (memory, io)):
        raise ValueError("invalid pressure")
    return ("pass", "memory", "io", "both")[int(memory >= 1) + 2*int(io >= 2)]


def interval(seconds, memory, io):
    if not number(seconds) or seconds <= 0 or any(type(v) is not int or v < 0 for v in (memory, io)):
        raise ValueError("invalid interval")
    return classify(memory / (10000*seconds), io / (10000*seconds))


def startup(samples, wall):
    # Approximate envelope includes preflight waits. It is not a gate.
    before = [s for s in samples if s["wall"] < wall]
    first = [s for s in before if "0/io" in s["proc"]][-1]
    last = before[-1]
    def total(sample, key):
        line = sample["proc"]["pressure/"+key].splitlines()[0]
        if not line.startswith("some "):
            raise ValueError("missing PSI some")
        return int(line.split("total=")[1])
    return interval(last["wall"]-first["wall"],
                    *(total(last, k)-total(first, k) for k in ("memory", "io")))


def summarize(root, series):
    modes, measured = SERIES[series]
    counts = {k: Counter() for k in ("startup_envelope", "first_preflight", "all_preflights",
                                      "final_preflight", "warmup", "measured")}
    arms = []
    for suffix, mode in zip(("A1", "B1", "B2", "A2"), modes):
        d = root/"rotation1"/"r1_1" if series == "rotation" else root/"night"/(series+suffix)
        env = (d/"env").read_text().splitlines()
        if [s for s in env if s.startswith("TURINGSERVE_Q4_PROJECT=")] != ["TURINGSERVE_Q4_PROJECT="+mode]:
            raise ValueError("mode mismatch")
        windows = load_jsonl(d/"preflight.jsonl")
        rows = load_jsonl(d/"results")
        if not windows or [r["position"] for r in rows] != list(range(measured+1)):
            raise ValueError("missing or reordered evidence")
        if series == "rotation":
            gates = [interval(w["seconds"], w["memory_some_us"], w["io_some_us"]) for w in windows]
            envelope = "unavailable"
        else:
            gates = [classify(w["memory_pct"], w["io_pct"]) for w in windows]
            envelope = startup(load_jsonl(d/"samples"), rows[0]["wall"])
        if gates[-1] != "pass" or "pass" in gates[:-1]:
            raise ValueError("unexpected preflight sequence")
        outcomes = [interval(r["end_s"]-r["start_s"], r["memory_some_us"], r["io_some_us"]) for r in rows]
        counts["startup_envelope"][envelope] += 1
        counts["first_preflight"][gates[0]] += 1
        counts["all_preflights"].update(gates)
        counts["final_preflight"][gates[-1]] += 1
        counts["warmup"][outcomes[0]] += 1
        counts["measured"].update(outcomes[1:])
        arms.append(dict(arm=d.name, mode=int(mode), startup=envelope, gates=gates,
                         warmup=outcomes[0], measured=outcomes[1:]))
    return dict(counts=counts, arms=arms,
                clean_launches=sum(a["gates"] == ["pass"] and a["warmup"] == "pass"
                                   and all(v == "pass" for v in a["measured"]) for a in arms))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps({k: summarize(args.root, k) for k in SERIES}, indent=2))
