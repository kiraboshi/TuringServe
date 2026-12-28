"""Compare fixed scan-16 implementations on the validated historical route fixture."""
import argparse
import json
import subprocess
from pathlib import Path
from statistics import median, quantiles

from bench_eviction import encode


def summarize(samples):
    if len(samples) != 96:
        raise ValueError("incomplete replay")
    summary = {}
    for direct, name in enumerate(("sparse", "direct")):
        times = [[], []]
        for r in range(24):
            offset = direct*48 + 2*r
            for pos, local in enumerate((r % 2, 1-r % 2)):
                mode, number, candidate, ns = samples[offset+pos]
                if (mode, number, candidate) != (direct, r, local) or ns <= 0:
                    raise ValueError("invalid sample or ordering")
                times[local].append(ns)
        delta = [b-a for a,b in zip(*times)]
        summary[name] = dict(reference_ns=median(times[0]), local_ns=median(times[1]),
                             paired_delta_ns=median(delta), lower_pairs=sum(x < 0 for x in delta),
                             quartiles_ns=quantiles(delta, n=4, method="inclusive"),
                             by_order_delta_ns=[median(delta[i::2]) for i in range(2)])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    result = subprocess.run([args.binary.resolve(), "--victims"], input=encode(args.log),
                            stdout=subprocess.PIPE, text=True, check=True, timeout=90)
    samples = [list(map(int, line.split())) for line in result.stdout.splitlines()]
    print(json.dumps(dict(summary=summarize(samples), columns=["direct","round","local","thread_cpu_ns"],
                          samples=samples), indent=2))
