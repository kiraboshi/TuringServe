"""Offline only. Score a fixed PROJECT=2 opener comparison at 150 us, requiring external guard review."""
import argparse
import json
from pathlib import Path

from rotated_project import load_jsonl, number, pressure, require

from r114_opener import ORDER, KINDS, validate, history_check
FIXED = dict(NAP_US=150, CACHE_LAYERS=40, PIN_MB=12900, POOLS=1, SLABS=1, DMA=0, ADMIT=0)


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
    require(arms[0]["size"]==48,"48 rows only")
    pairs=[]
    for i,j in ((1,0),(2,3)):
        a,b=results[i],results[j]
        pairs.append(dict(secondary_three_s=a["secondary_three_s"]-b["secondary_three_s"],
                          session_s=a["session_s"]-b["session_s"],
            ttft_ms={k:a["ttft_ms"][k]-b["ttft_ms"][k] for k in KINDS},
            wall_s={k:a["wall_s"][k]-b["wall_s"][k] for k in KINDS}))
    verdict="inconclusive"
    if all(p["session_s"]<0 for p in pairs): verdict="hint faster in both orders"
    if all(p["session_s"]>0 for p in pairs): verdict="default faster in both orders"
    return dict(verdict=verdict, size=arms[0]["size"], arms=results,hint_minus_default=pairs)

def summarize_prefix(arms, *, pending=False):
    """Validate completed arms in order before advancing. No partial verdict."""
    require(1 <= len(arms) <= 4, "invalid prefix length")
    seen, results = set(), []
    last_end = last_wall = 0
    offset = None
    for hint, arm in zip(ORDER, arms):
        project=2
        size=arm['size']
        require(arm['hint'] is hint and size==arms[0]['size'],'order or size')
        expected = {"TURINGSERVE_Q4_"+k: str(v) for k, v in dict(FIXED, PROJECT=project).items()}
        expected["TURINGSERVE_Q4_DEMAND_MAP"] = "1"
        expected["TURINGSERVE_EXPERT_CACHE_MB"] = "4500"
        require(arm["env"] == expected and arm["slots"] == 10920 and arm["pinned_mib"] == 12656,
                "profile or allocation mismatch")
        require(arm["guards_ok"] is (not pending) and arm["clk_tck"] == 100, "guard or clock mismatch")
        pre = arm["preflight"]
        require(number(pre["seconds"]) and pre["seconds"] >= 5, "short preflight")
        pressure(pre, pre["seconds"])
        rows = arm["rows"]
        require(len(rows) == 6, "incomplete launch")
        origin = arm["origin_s"]
        begin, end, wall = arm["launch_s"], arm["cleanup_s"], arm["origin_wall"]
        require(all(number(x) for x in (origin, begin, end, wall))
                and last_end < begin <= origin - pre["seconds"] < origin < end
                and end - begin <= 180, "launch order or duration")
        if offset is None:
            offset = wall - origin
        require(end - arms[0]["launch_s"] <= 720 and abs(wall-origin-offset) <= 0.05,
                "series duration or clock drift")
        require(len({r['evidence']['task'] for r in rows})==6,'task replay')
        for i,r in enumerate(rows):
            validate(r,i,size,hint,rows[i-1]['end_s'] if i else 0)
            require(r['evidence']['total']==arms[0]['rows'][i]['evidence']['total'],'prompt count drift')
        history_check(rows)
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
        durations={r['kind']:r['end_s']-r['start_s'] for r in rows}
        results.append(dict(hint=hint,cpu_ticks=sum(ticks),wall_s=durations,
            ttft_ms={r['kind']:r['ttft_ms'] for r in rows},
            secondary_three_s=sum(durations[k] for k in KINDS[1:4]),
            session_s=sum(durations[k] for k in KINDS[1:5])))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    print(json.dumps(score(parser.parse_args().path), indent=2))
