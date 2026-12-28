"""Optional Linux process diagnostics. Keep this collector out of timed runs."""
import argparse
from contextlib import contextmanager
import json
import os
import re
import time


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def integer(value):
    require(type(value) is int and value >= 0, "invalid counter or time")
    return value


def decimal(field):
    require(field.isdigit(), "invalid proc field")
    return int(field)


def parse_stat(raw, pid):
    # comm may include spaces, newlines and closing parentheses. Numeric fields
    # follow the final ')'. Index zero of tail is field 3 (state).
    head, sep, tail = raw.rpartition(b") ")
    require(sep and head.startswith(str(pid).encode() + b" ("), "stat PID or format")
    fields = tail.split()
    require(len(fields) >= 20 and len(fields[0]) == 1 and fields[0] not in (b"Z", b"X", b"x"),
            "short stat or exited process")
    return dict(starttime=decimal(fields[19]), minflt=decimal(fields[7]), majflt=decimal(fields[9]))


def parse_io(raw):
    rows = [line for line in raw.splitlines() if line.startswith(b"read_bytes:")]
    require(len(rows) == 1 and re.fullmatch(rb"read_bytes:\s+[0-9]+", rows[0]), "invalid read_bytes")
    return int(rows[0].split()[1])


def validate(sample):
    require(isinstance(sample, dict) and {"pid", "stat_before", "stat_after", "io"} <= sample.keys(),
            "incomplete sample")
    require(integer(sample["pid"]) > 0, "invalid PID")
    for part in ("stat_before", "io", "stat_after"):
        keys = {"read_bytes"} if part == "io" else {"starttime", "minflt", "majflt"}
        require(isinstance(sample[part], dict) and keys | {"begin_ns", "end_ns"} <= sample[part].keys(),
                "missing counters or timestamps")
    first, io, last = (sample[k] for k in ("stat_before", "io", "stat_after"))
    bounds = [integer(row[k]) for row in (first, io, last) for k in ("begin_ns", "end_ns")]
    require(all(x < y for x, y in zip(bounds, bounds[1:])), "ambiguous read order")
    require(integer(first["starttime"]) == integer(last["starttime"]), "PID reuse within sample")
    for key in ("minflt", "majflt"):
        require(integer(first[key]) <= integer(last[key]), "decreasing faults")
    integer(io["read_bytes"])


def capture(pid, read, clock=time.monotonic_ns):
    def bracket(name, parse):
        start = clock()
        raw = read(name)
        end = clock()
        return dict(begin_ns=start, end_ns=end, **parse(raw))

    def stat(raw):
        return parse_stat(raw, pid)

    sample = dict(pid=pid, stat_before=bracket("stat", stat),
                  io=bracket("io", lambda b: dict(read_bytes=parse_io(b))),
                  stat_after=bracket("stat", stat))
    validate(sample)
    return sample


def difference(a, b):
    for sample in (a, b):
        validate(sample)
    require(a["pid"] == b["pid"] and a["stat_before"]["starttime"] == b["stat_before"]["starttime"],
            "process changed")
    require(a["stat_after"]["end_ns"] < b["stat_before"]["begin_ns"], "overlapping samples")
    delta = b["io"]["read_bytes"] - a["io"]["read_bytes"]
    require(delta >= 0, "decreasing read_bytes")
    result = dict(read_bytes=delta)
    # Fault counts at each io read are bounded by the surrounding stat reads.
    for key in ("minflt", "majflt"):
        low = b["stat_before"][key] - a["stat_after"][key]
        high = b["stat_after"][key] - a["stat_before"][key]
        require(low >= 0, "decreasing faults")
        result[key] = dict(lower=low, upper=high)
    return result


def phase_difference(a, b, target, events):
    """Require one complete target interval and no other activity in the envelope."""
    delta = difference(a, b)
    require(isinstance(target, str) and target, "missing phase name")
    found = False
    for name, begin, end in events:
        require(isinstance(name, str) and name and integer(begin) < integer(end), "invalid event")
        if name == target:
            require(not found and a["stat_after"]["end_ns"] < begin
                    and end < b["stat_before"]["begin_ns"], "ambiguous target phase")
            found = True
        else:
            require(end < a["stat_before"]["begin_ns"] or begin > b["stat_after"]["end_ns"],
                    "other event overlaps sample envelope")
    require(found, "missing target phase")
    return delta


@contextmanager
def sampler(pid):
    require(integer(pid) > 0, "expected positive PID")
    # Hold one proc directory across both samples to avoid following a recycled PID.
    fd = os.open(f"/proc/{pid}", os.O_DIRECTORY | os.O_RDONLY)
    try:
        def read(name):
            require(fd is not None, "closed sampler")
            with os.fdopen(os.open(name, os.O_RDONLY, dir_fd=fd), "rb") as stream:
                return stream.read()

        yield lambda: capture(pid, read)
    finally:
        os.close(fd)
        fd = None


def collect(pid, seconds):
    require(0 < seconds <= 60, "expected interval up to 60 s")
    with sampler(pid) as snapshot:
        a = snapshot()
        time.sleep(seconds)
        b = snapshot()
        return dict(before=a, after=b, delta=difference(a, b))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int)
    parser.add_argument("--seconds", type=float, default=1.0)
    args = parser.parse_args()
    try:
        print(json.dumps(collect(args.pid, args.seconds), sort_keys=True))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
