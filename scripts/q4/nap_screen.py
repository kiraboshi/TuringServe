"""Offline only. Score an ordered project2 nap screen, requiring external guard review."""
import argparse
import json
from pathlib import Path

from rotated_project import load_jsonl, number, pressure, require, validate

ORDER = (150, 100, 100, 150)
FIXED = dict(PROJECT=2, CACHE_LAYERS=40, PIN_MB=12900, POOLS=1, SLABS=1, DMA=0, ADMIT=0)


def integer(x):
    return type(x) is int and x >= 0


def check_clock(wall, row, previous):
    start = row["wall"]
    require(number(start) and start > previous
            and abs(start - wall - row["start_s"]) <= 0.01, "wall chronology or clock drift")
    return start + row["end_s"] - row["start_s"]


def score(path):
    arms = load_jsonl(path)
    require(len(arms) == 4, "need complete ABBA")
    results = summarize_prefix(arms)
    contrasts = []
    for i, j in ((1, 0), (2, 3)):
        x, y = results[i], results[j]
        delta = x["cpu_ticks"] - y["cpu_ticks"]
        contrasts.append(dict(cpu_ticks=delta, cpu_increase=delta >= 4,
                              decode_ms=x["decode_ms"]-y["decode_ms"],
                              cpu_ms=x["cpu_ms"]-y["cpu_ms"],
                              by_prompt_ms=[a-b for a,b in zip(x["by_prompt_ms"], y["by_prompt_ms"])]))
    signs = [v for pair in contrasts for v in pair["by_prompt_ms"]]
    verdict = "inconclusive"
    if all(v < 0 for v in signs):
        verdict = "all favor 100"
    elif all(v > 0 for v in signs):
        verdict = "all favor 150"
    return dict(verdict=verdict, per_generated_token=results, delta_100_minus_150=contrasts,
                cpu_tick_ms_per_token=10/1152, external_review_required=True)


def summarize_prefix(arms, *, pending=False):
    """Validate completed arms in order before advancing. No partial verdict."""
    require(1 <= len(arms) <= 4, "invalid prefix length")
    seen, results = set(), []
    last_end = last_wall = 0
    offset = None
    for nap, arm in zip(ORDER, arms):
        expected = {"TURINGSERVE_Q4_"+k: str(v) for k, v in dict(FIXED, NAP_US=nap).items()}
        expected["TURINGSERVE_EXPERT_CACHE_MB"] = "4500"
        require(arm["env"] == expected and arm["slots"] == 10920 and arm["pinned_mib"] == 12656,
                "profile or allocation mismatch")
        require(arm["guards_ok"] is (not pending) and arm["clk_tck"] == 100, "guard or clock mismatch")
        pre = arm["preflight"]
        require(number(pre["seconds"]) and pre["seconds"] >= 5, "short preflight")
        pressure(pre, pre["seconds"])
        rows = arm["rows"]
        require(len(rows) == 4, "incomplete launch")
        origin = arm["origin_s"]
        begin, end, wall = arm["launch_s"], arm["cleanup_s"], arm["origin_wall"]
        require(all(number(x) for x in (origin, begin, end, wall))
                and last_end < begin <= origin - pre["seconds"] < origin < end
                and end - begin <= 180, "launch order or duration")
        if offset is None:
            offset = wall - origin
        require(end - arms[0]["launch_s"] <= 720 and abs(wall-origin-offset) <= 0.05,
                "series duration or clock drift")
        entries = [validate(rows[i], i, fixture, rows[i-1]["end_s"] if i else 0)
                   for i, fixture in enumerate((0, 0, 1, 2))]
        for row in rows:
            require(number(row["send_s"]) and row["start_s"] <= row["send_s"] < row["end_s"]
                    and row["send_s"] - row["start_s"] <= 0.1, "invalid dispatch timestamp")
            last_wall = check_clock(wall, row, last_wall)
        a, b = arm["before"], arm["after"]
        for sample in (a, b):
            require(all(integer(sample[k]) for k in ("pid", "start_ticks", "utime", "stime"))
                    and sample["pid"] > 0 and sample["start_ticks"] > 0, "bad process counters")
            require(number(sample["begin_s"]) and number(sample["end_s"])
                    and sample["begin_s"] < sample["end_s"], "bad stat read")
        identity = a["pid"], a["start_ticks"]
        require(identity == (b["pid"], b["start_ticks"]) and identity not in seen, "process identity")
        seen.add(identity)
        require(rows[0]["end_s"] < a["begin_s"] and a["end_s"] < rows[1]["start_s"]
                and rows[-1]["end_s"] < b["begin_s"]
                and b["end_s"] - rows[-1]["end_s"] <= 0.1
                and rows[1]["send_s"] - a["begin_s"] <= 0.1
                and b["end_s"] <= 120, "CPU coverage or deadline")
        require(origin + b["end_s"] < end, "cleanup order")
        last_end = end
        ticks = [b[k] - a[k] for k in ("utime", "stime")]
        require(min(ticks) >= 0 and sum(ticks) > 0, "counter regression or empty CPU interval")
        times = [entry["ms_per_token"] for entry in entries[1:]]
        results.append(dict(nap_us=nap, decode_ms=sum(times)/3, by_prompt_ms=times,
                            cpu_ticks=sum(ticks), cpu_ms=sum(ticks)*1000/arm["clk_tck"]/1152))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    print(json.dumps(score(parser.parse_args().path), indent=2))
