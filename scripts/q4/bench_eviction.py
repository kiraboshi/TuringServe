"""Feed validated route groups and reference counters to the CPU-only C++ replay."""
import argparse
import json
import subprocess
from pathlib import Path
from statistics import median

from replay_routes import load

REFERENCE = Path(__file__).resolve().parents[2] / "docs/evaluation/q4-hybrid/eviction.json"
SCANS = (16, 4, 0)


def encode(log):
    rows = load(log)  # strict canonical digest, task boundaries, projection grouping
    lines = []
    for layer, op, bucket, observed, ids in rows:
        matrix = layer*3 + ("gate", "up", "down").index(op)
        lines.append(" ".join(map(str, (matrix, bucket, observed, *ids))))
    expected = json.loads(REFERENCE.read_text())["policies"]
    for scan in SCANS:
        for task in ("warmup", "19", "405", "791"):
            for phase in ("prefill", "decode"):
                counts = expected[str(scan)]["tasks"][task][phase]
                lines.append(" ".join(str(counts[k]) for k in
                                      ("misses", "evictions", "visits", "payload_bytes")))
    return "\n".join(lines)+"\n"


def summarize(samples):
    if len(samples) != 72:
        raise ValueError("incomplete replay")
    orders = []
    for r in range(24):
        block = samples[3*r:3*r+3]
        order = tuple(s for _, s, _, _ in block)
        if set(order) != set(SCANS) or any(i != r or min(cpu, wall) <= 0
                                          for i, _, cpu, wall in block):
            raise ValueError("invalid round")
        if r % 2 and order != orders[-1][::-1]:
            raise ValueError("expected reversed pair")
        orders.append(order)
    if any(len(set(orders[i:i+6])) != 6 for i in range(0, 24, 6)):
        raise ValueError("unbalanced run order")
    times = {s: [cpu for _, scan, cpu, _ in samples if scan == s] for s in SCANS}
    summary = {}
    for s, values in times.items():
        delta = [a-b for a, b in zip(values, times[16])]
        summary[s] = dict(median_cpu_ns=median(values),
                          median_wall_ns=median(w for _, scan, _, w in samples if scan == s),
                          paired_median_delta_ns=median(delta),
                          lower_cpu_rounds=sum(v < 0 for v in delta))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    result = subprocess.run([args.binary.resolve()], input=encode(args.log), text=True,
                            stdout=subprocess.PIPE, check=True, timeout=90)
    samples = [list(map(int, line.split())) for line in result.stdout.splitlines()]
    print(json.dumps(dict(summary=summarize(samples),
                          columns=["round", "scan", "thread_cpu_ns", "wall_ns"],
                          samples=samples), indent=2))
