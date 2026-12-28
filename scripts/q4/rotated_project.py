"""Offline scoring only. Requires two ordered blocks of four fresh launches."""
import argparse
import json
from pathlib import Path

from cold_screen import EXPECTED, PROMPTS, digest
from cross_project import COUNTS, WARM
from review_decode_screen import load_jsonl, number

ROTATIONS = ((1, 2, 0), (2, 0, 1))
MODES = (2, 0, 0, 2)
NAMES = ("lighthouse", "cloud", "library")
ARMS = tuple(f"r{block}_{launch}" for block in (1, 2) for launch in range(1, 5))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def pressure(row, seconds):
    require(number(seconds) and seconds > 0, "invalid pressure interval")
    values = {}
    for kind, limit in (("memory", 10000), ("io", 20000)):
        delta = row[kind + "_some_us"]
        require(type(delta) is int and 0 <= delta < limit * seconds, kind + " pressure")
        values[kind + "_pct"] = delta / (10000 * seconds)
    return values


def check_timing(row, previous_end):
    start, end = row["start_s"], row["end_s"]
    ms = row["timings"]["predicted_ms"]
    require(all(number(x) for x in (start, end, row["wall"], ms, row.get("ttft_ms")))
            and previous_end <= start < end and row["wall"] > 0
            and 0 < ms <= 1000*(end-start) + 0.001
            and 0 < row.get("ttft_ms") <= 1000*(end-start), "invalid timing")
    return ms


def validate(row, position, fixture, previous_end):
    t = row["timings"]
    start, end = row["start_s"], row["end_s"]
    require(type(row["position"]) is int and row["position"] == position, "position mismatch")
    require(row["prompt_sha256"] == digest(PROMPTS[fixture])
            and row["text_sha256"] == (EXPECTED[fixture] if position else WARM)
            and row["match"] is (True if position else None)
            and row["finish"] == "length" and row["done"] is True, "fixture mismatch")
    require(all(type(t[k]) is int for k in ("cache_n", "prompt_n", "predicted_n"))
            and t["cache_n"] == 0 and t["prompt_n"] == COUNTS[fixture]
            and t["predicted_n"] == (384 if position else 16), "token count mismatch")
    ms = check_timing(row, previous_end)
    return dict(fixture=NAMES[fixture], position=position, ms_per_token=ms/t["predicted_n"],
                ttft_ms=row["ttft_ms"], wall_ms=1000*(end-start), **pressure(row, end-start))


def score(root):
    arms = {}
    files = set()
    previous_wall = 0
    for i, name in enumerate(ARMS):
        path = root / name
        for filename in ("env", "preflight.jsonl", "results"):
            stat = (path / filename).stat()
            identity = stat.st_dev, stat.st_ino
            require(identity not in files, "duplicate arm evidence")
            files.add(identity)
        mode = MODES[i % 4]
        env = (path / "env").read_text().splitlines()
        for key, expected in (("TURINGSERVE_Q4_PROJECT", mode), ("TURINGSERVE_Q4_POOLS", 1),
                              ("TURINGSERVE_EXPERT_CACHE_MB", 4500)):
            require([s for s in env if s.startswith(key+"=")] == [f"{key}={expected}"], "mode or cap")
        windows = load_jsonl(path / "preflight.jsonl")
        require(len(windows) == 1 and number(windows[0]["seconds"]) and windows[0]["seconds"] >= 5,
                "expected one five-second preflight")
        preflight = pressure(windows[0], windows[0]["seconds"])
        rows = load_jsonl(path / "results")
        require(len(rows) == 4, "incomplete launch")
        entries = []
        for pos, fixture in enumerate((0, *ROTATIONS[i // 4])):
            row = rows[pos]
            entries.append(validate(row, pos, fixture, rows[pos-1]["end_s"] if pos else 0))
            require(row["wall"] >= previous_wall, "overlap or copied launch")
            previous_wall = row["wall"] + (row["end_s"] - row["start_s"])
        arms[name] = dict(mode=mode, preflight=preflight, warmup=entries[0], measured=entries[1:])

    contrasts = []
    for block in (1, 2):
        for candidate, baseline in ((1, 2), (4, 3)):
            a, b = (f"r{block}_{launch}" for launch in (candidate, baseline))
            for x, y in zip(arms[a]["measured"], arms[b]["measured"]):
                contrasts.append(dict(mode2=a, mode0=b, fixture=x["fixture"], position=x["position"],
                                      delta_ms_per_token=x["ms_per_token"]-y["ms_per_token"],
                                      delta_ttft_ms=x["ttft_ms"]-y["ttft_ms"],
                                      delta_wall_ms=x["wall_ms"]-y["wall_ms"]))
    positive = len(contrasts) == 12 and all(c["delta_ms_per_token"] < 0 for c in contrasts)
    return dict(arms=arms, mode2_minus_mode0=contrasts,
                direction="all favor mode 2" if positive else "inconclusive")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(score(args.root), indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        parser.error("invalid or incomplete rotation evidence, no comparison")
