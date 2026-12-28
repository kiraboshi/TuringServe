"""Offline project2 staging diagnostics for a single server log and two client rows."""
import argparse
import json
import re
from pathlib import Path

from cross_project import check_fixture
from review_decode_screen import number
from review_io import require
from rotated_project import check_timing
from validate_stage import SLOT, validate

GAP = re.compile(
    r"[0-9.]+ I srv +(?:update_slots: all slots are idle|params_from_: Chat format: peg-native|"
    r"prompt_get_n: message_spans: last user message: byte_pos=\d+, n_before_user=\d+)"
    r"|[0-9.]+ W render_message_to_json: Neither string content nor typed content .*"
    r"|[0-9.]+ I slot +\w+: id +0 \| task -1 \| (?:selected slot by LCP similarity,|sampler chain:|sampler params:).*"
    r"|\t(?:repeat_last_n|dry_multiplier|top_k|mirostat) = .*")


def intervals(lines, *, count=2):
    require(count in (0, 1, 2), "invalid capture phase")
    spans = []
    start = None
    last = -1
    startup = []
    for i, line in enumerate(lines):
        slot = SLOT.fullmatch(line)
        if slot and slot[2] == "processing task, is_child = 0":
            require(start is None and int(slot[1]) > last and len(spans) < count, "unexpected task")
            start, last = i, int(slot[1])
        if start is not None:
            if slot and slot[2].startswith("stop processing:"):
                spans.append(lines[start:i+1])
                start = None
            continue
        require(not re.search(r"q4-(?:stage|io|dma)|processing task|stop processing|task \d+ \||"
                              r"POST |turing_moe_cache: allocated", line), "outside request")
        if spans:
            require(not re.search(r"initializing slots|listening at|q4-pin|loaded meta data", line),
                    "server restart")
            if len(spans) == 1:
                require(GAP.fullmatch(line), "unexpected record between requests")
        elif "q4-pin:" in line or "initializing slots" in line or "listening at" in line:
            startup.append(line)
    require(len(spans) == count and start is None, "unexpected request count or incomplete release")
    require(len(startup) == 3 and startup[0] == "q4-pin: 120 tensors, 12656 MiB registered, budget 12900 MiB"
            and startup[1].endswith("initializing slots, n_slots = 1")
            and startup[2].startswith("TuringServe listening at http://127.0.0.1:"), "startup profile")
    return spans


def psi(row, seconds, *, preflight=False):
    if not number(seconds) or seconds <= 0:
        return dict(ok=False, reason="missing or invalid interval")
    result = dict(ok=True)
    for kind, limit in (("memory", 10000), ("io", 20000)):
        delta = row.get(kind + "_some_us")
        full = row.get(kind + "_full_us", 0 if preflight else None)
        if not (type(delta) is int and type(full) is int and 0 <= full <= delta):
            return dict(ok=False, reason="invalid PSI counters")
        result[kind + "_pct"] = delta / (10000 * seconds)
        result["ok"] &= delta < limit * seconds
    return result


def check_client(row, i, previous):
    """Timing is a consistency gate only. Staging traces are excluded from speed comparisons."""
    check_timing(row, previous)
    check_fixture(row, i, previous)
    require(all(type(x) is int for x in (row["position"], row["timings"]["cache_n"],
            row["timings"]["prompt_n"], row["timings"]["predicted_n"])), "invalid counts")


def load_capture(root, read=Path.read_text):
    def records(path):
        return [json.loads(line) for line in read(path).splitlines() if line.strip()]

    path = root / "preflight.jsonl"
    pre = records(path) if path.exists() or path.is_symlink() else []
    return (read(root / "log").splitlines(), records(root / "results"),
            pre[0] if len(pre) == 1 else {})


def review(lines, rows, preflight, *, trace=True):
    require(len(rows) == 2, "expected exactly two client records")
    reports = {}
    previous = 0
    for i, (name, row) in enumerate(zip(("warmup", "measured"), rows)):
        check_client(row, i, previous)
        previous = row["end_s"]
        reports[name] = psi(row, previous - row["start_s"])
    seconds = preflight.get("seconds")
    reports["preflight"] = psi(preflight, seconds if number(seconds) and seconds >= 5 else None, preflight=True)
    warm, measured = intervals(lines)
    return dict(structural_ok=True, warmup=validate(warm, project2=True, warmup=True, trace=trace),
                measured=validate(measured, project2=True, trace=trace), pressure=reports,
                pressure_eligible=all(report["ok"] for report in reports.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    try:
        result = review(*load_capture(root))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(result))
    raise SystemExit(0 if result["pressure_eligible"] else 1)
