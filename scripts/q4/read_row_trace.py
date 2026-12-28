"""Read one process's q4-row host attempts. No inference of GPU completion."""
import json
import re
import sys

LINE = re.compile(
    r"q4-row submission=([1-9][0-9]*) (?:event=(begin)|"
    r"ubatch=([0-9]+) request=(unknown|[0-9]+) phase=(unknown|prefill|decode|verify)|"
    r"event=host_return ret=(0|-?[1-9][0-9]*) ubatches=([0-9]+))\n"
)


def parse(lines):
    attempts = {}
    for i, line in enumerate(lines, 1):
        if "q4-row" not in line:
            continue
        if not line.endswith("\n"):
            break  # A torn tail cannot establish a return.
        match = LINE.fullmatch(line)
        if not match:
            raise ValueError(f"line {i}: invalid row record")
        seq, begin, index, request, phase, ret, count = match.groups()
        seq = int(seq)
        if seq >= 1 << 64:
            raise ValueError(f"line {i}: invalid submission")
        if begin and seq in attempts:
            raise ValueError(f"line {i}: repeated or late begin")
        entry = attempts.setdefault(seq, dict(submission=seq, began=bool(begin), rows=[],
                                              outcome="unresolved", host_return=None, ubatches=None))
        if entry["host_return"] is not None:
            raise ValueError(f"line {i}: event after return")
        if index is not None:
            if (request == "unknown") != (phase == "unknown"):
                raise ValueError(f"line {i}: inconsistent row label")
            idx = int(index)
            if idx >= 1 << 32 or (entry["rows"] and idx <= entry["rows"][-1]["ubatch"]):
                raise ValueError(f"line {i}: invalid microbatch order")
            if request != "unknown":
                request = int(request)
                if request >= 1 << 31:
                    raise ValueError(f"line {i}: invalid request")
            entry["rows"].append(dict(ubatch=idx, request=request, phase=phase))
        elif ret is not None:
            code, n = int(ret), int(count)
            if not -(1 << 31) <= code < 1 << 31 or n >= 1 << 32:
                raise ValueError(f"line {i}: invalid host return")
            entry.update(host_return=code, ubatches=n)
            if entry["began"] and len(entry["rows"]) == n and all(
                    row["ubatch"] == j for j, row in enumerate(entry["rows"])):
                entry["outcome"] = "host_ok" if code == 0 else "host_nonzero"
    return [attempts[k] for k in sorted(attempts)]


if __name__ == "__main__":
    try:
        print(json.dumps(parse(sys.stdin), indent=2))
    except ValueError as exc:
        sys.exit(str(exc))
