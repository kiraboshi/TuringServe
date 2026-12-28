"""Summarize one serial startup from a saved stderr stream on stdin."""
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


def parse(lines):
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
    return dict(complete=len(measured) == len(PHASES), measured_host_us=measured, phases=phases)


if __name__ == "__main__":
    print(json.dumps(parse(sys.stdin), indent=2))
