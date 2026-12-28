"""Summarize one serial startup from a saved stderr stream on stdin."""
import argparse
import json
import re
import sys

MAX_HOST_US = (1 << 63) - 1  # PRId64
MAX_PIN_BYTES = 16384 * 1024 * 1024  # llama-model.cpp registration budget
PHASES = ("index", "init_mappings", "buffer_setup", "load_all_data", "pin")
RECORD = re.compile(
    r"q4-startup scope=host phase=(\w+) event=(?:(begin|skip)|"
    r"end status=(ok|failed|partial|skipped) host_us=([0-9]+) "
    r"pinned_count=([0-9]+) pinned_bytes=([0-9]+))"
)


# Archived 40-layer benchmark trunk, excluding the optional NextN block.
PIN_MANIFESTS = {"qwen4-f24fad17": (120, (80*98 + 24*110 + 16*136) * 1048576)}


def compare_pin(pin, manifest):
    count, size = PIN_MANIFESTS[manifest]
    result = dict(manifest=manifest, expected_count=count, expected_bytes=size)
    if "pinned_count" not in pin:
        return dict(result, status="missing")
    dc = pin["pinned_count"] - count
    db = pin["pinned_bytes"] - size
    if dc == db == 0:
        status = "aggregate_match"
    elif max(dc, db) <= 0:
        status = "short"
    elif min(dc, db) >= 0:
        status = "excess"
    else:
        status = "mixed"
    return dict(result, status=status, count_delta=dc, bytes_delta=db)


def parse(lines, *, pin_manifest=None):
    """Keep diagnostic durations separate from successfully measured intervals."""
    phases = {name: {"status": "missing"} for name in PHASES}
    expected = 0
    for number, line in enumerate(lines, 1):
        if "q4-startup" not in line:
            continue
        match = RECORD.fullmatch(line[line.index("q4-startup"):].rstrip())
        if not match or expected >= len(PHASES) or match[1] != PHASES[expected]:
            raise ValueError(f"line {number}: malformed or out-of-order startup record")
        name, event, status, elapsed, count, size = match.groups()
        if expected and phases[PHASES[expected-1]]["status"] == "failed":
            raise ValueError(f"line {number}: record after failure")
        if name == "pin" and phases["load_all_data"]["status"] == "skipped" and event != "skip":
            raise ValueError(f"line {number}: pin after skipped load")
        entry = phases[name]
        opened = entry["status"] == "unmatched"
        if event == "begin" and not opened:
            entry["status"] = "unmatched"
            continue
        if event == "skip" and not opened and name in ("load_all_data", "pin"):
            entry["status"] = "skipped"
        elif event is None and opened:
            elapsed, count, size = int(elapsed), int(count), int(size)
            # q4_pin_tensor rejects zero bytes, so count <= size also bounds
            # the count below 64-bit size_t even when parsing on another host.
            if elapsed > MAX_HOST_US or size > MAX_PIN_BYTES or count > size:
                raise ValueError(f"line {number}: startup value outside emitter bounds")
            if name == "pin":
                registered = status in ("ok", "partial")
                if bool(count) != registered or bool(size) != registered:
                    raise ValueError(f"line {number}: inconsistent pin accounting")
                entry.update(pinned_count=count, pinned_bytes=size)
            elif count or size or status not in ("ok", "failed"):
                raise ValueError(f"line {number}: invalid non-pin record")
            entry.update(status=status, host_us=elapsed)
        else:
            raise ValueError(f"line {number}: unmatched event or invalid skip")
        expected += 1

    measured = {name: row["host_us"] for name, row in phases.items() if row["status"] == "ok"}
    result = dict(complete=len(measured) == len(PHASES), measured_host_us=measured, phases=phases)
    if pin_manifest is not None:
        result["pin_check"] = compare_pin(phases["pin"], pin_manifest)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin-manifest", choices=PIN_MANIFESTS,
                        help="compare aggregate registration totals with a known benchmark")
    args = parser.parse_args()
    print(json.dumps(parse(sys.stdin, pin_manifest=args.pin_manifest), indent=2))
