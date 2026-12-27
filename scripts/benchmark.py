"""Paired Dory prefill and decode measurements with CUDA graphs enabled."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / ("build/bin/llama-bench.exe" if os.name == "nt" else "build-cuda/bin/llama-bench")


def run(model, expanded, reps):
    env = os.environ.copy()
    env.pop("GGML_CUDA_DISABLE_GRAPHS", None)
    env.pop("TURINGSERVE_EXPAND_GDP", None)
    if expanded:
        env["TURINGSERVE_EXPAND_GDP"] = "1"
    if os.name == "nt":
        cuda = Path(env.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4"))
        env["PATH"] = str(cuda / "bin") + os.pathsep + env["PATH"]
    cmd = [BENCH, "-m", model, "-ngl", "999", "-fa", "1",
           "-p", "64,256,512", "-n", "64", "-r", str(reps), "-o", "json"]
    rows = json.loads(subprocess.check_output(cmd, env=env))
    samples = {}
    for row in rows:
        name = f"pp{row['n_prompt']}" if row["n_prompt"] else f"tg{row['n_gen']}"
        samples[name] = row["samples_ts"]
        print("expanded" if expanded else "compact", name, samples[name], flush=True)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--reps", type=int, default=5)
    args = parser.parse_args()
    if args.reps < 3:
        parser.error("Use at least three samples for the median")
    if not args.model.is_file():
        parser.error("Provide a local Dory 2.0 GGUF")
    # Reverse run order for the second pair to reduce thermal bias.
    runs = [run(args.model, expanded, args.reps) for expanded in (True, False, False, True)]
    print("Workload   expanded   compact   change (median tokens/s)")
    for name in runs[0]:
        old = median(runs[0][name] + runs[3][name])
        new = median(runs[1][name] + runs[2][name])
        print(f"{name:8s} {old:10.2f} {new:9.2f} {new / old - 1:+8.1%}")


if __name__ == "__main__":
    main()
