"""Paired greedy generation and teacher-forced quality checks on pinned weights."""

import argparse
import json
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from generate import BINARY, DEST, MODEL, encode, tokenizer

CASES = {
    "code": (
        "Implement stable merge sort in Python with type hints, detailed comments and a worked example.",
        False,
        None,
    ),
    "python": (
        "def factorial(n):\n",
        True,
        '    if n < 0:\n        raise ValueError("negative input")\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result\n',
    ),
    "math": ("What is 17 times 23? Answer with only the number.", False, "391"),
    "capital": ("The capital of France is", True, " Paris."),
    "format": (
        "Return only a JSON array containing 3, 1, 2 in ascending order.",
        False,
        "[1,2,3]",
    ),
}


def run(
    binary,
    model,
    ids,
    count,
    threads,
    width,
    dense,
    cache,
    prefetch,
    targets=None,
    stream=False,
    options=None,
):
    env = {k: v for k, v in os.environ.items() if not k.startswith("TS_DS_")}
    env.update(
        OMP_NUM_THREADS=str(threads),
        OMP_WAIT_POLICY="PASSIVE",
        TS_DS_PREFILL=str(width),
        GGML_CUDA_DISABLE_GRAPHS="1",
    )
    for k, v in (options or {}).items():
        if v:
            env["TS_DS_" + k] = str(v)
    if dense:
        env.update(TS_DS_OFFLOAD_MIB=str(dense), TS_DS_EXPERT_MIB=str(cache))
    if stream:
        env["TS_DS_STREAM"] = "1"
    if prefetch:
        env["TS_DS_PREFETCH"] = "1"
    with tempfile.TemporaryDirectory() as tmp:
        if targets is not None:
            target = Path(tmp) / "targets"
            target.write_text(" ".join(map(str, targets)))
            env["TS_DS_TARGETS"] = str(target)
            count = len(targets)
        start = time.monotonic()
        p = subprocess.run(
            [binary, model, "--generate", str(count), *map(str, ids)],
            check=False,
            capture_output=True,
            text=True,
            env=env,
        )
        wall = time.monotonic() - start
    if p.returncode:
        raise RuntimeError(p.stderr[-2000:])
    rows = []
    for line in p.stderr.splitlines():
        if "position=" in line and "step_s=" in line:
            row = {k: float(v) for k, v in (pair.split("=") for pair in line.split())}
            rows.append(row)
    out = list(map(int, p.stdout.split()))
    if (
        not out
        or out != [r["top"] for r in rows]
        or (len(out) != count and (targets is not None or out[-1] != 1))
    ):
        raise ValueError("Incomplete run")
    result = {
        "ids": out,
        "wall_s": wall,
        "prefill_s": rows[0]["step_s"],
        "non_step_s": wall - rows[-1]["elapsed_s"],
        "steps": rows,
    }
    if targets is not None:
        result.update(
            mean_nll=statistics.mean(r["nll"] for r in rows),
            correct=sum(a == b for a, b in zip(out, targets)),
            total=len(targets),
        )
    if len(rows) > 1:
        dt = [r["step_s"] for r in rows[1:]]

        def diff(k):
            return rows[-1][k] - rows[0][k]

        result.update(
            tps=len(dt) / sum(dt),
            median_s=statistics.median(dt),
            last16_tps=1 / statistics.mean(dt[-16:]),
            hit_rate=diff("hits") / diff("requests") if diff("requests") else None,
            read_MB_per_step=diff("disk") / len(dt) / 1e6
            if "disk" in rows[-1]
            else None,
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEST)
    p.add_argument("--cpu", type=Path, default=BINARY)
    p.add_argument("--cuda", type=Path, default=BINARY.with_name(BINARY.name + "-cuda"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--tokens", type=int, default=96)
    p.add_argument("--dense", type=int, default=4608)
    p.add_argument("--cache", type=int, default=1024)
    p.add_argument("--host-mib", type=int, default=0)
    p.add_argument("--readers", type=int, default=0)
    p.add_argument("--replace", type=int, default=0)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--draft", type=int, default=0)
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument(
        "--arms",
        nargs="+",
        choices=[
            "cpu",
            "dense",
            "cache",
            "prefetch",
            "combined",
            "stream",
            "maxdense",
            "denseprefetch",
        ],
        default=["cpu", "dense", "cache", "combined"],
    )
    a = p.parse_args()
    if any((a.model / f["name"]).stat().st_size != f["size"] for f in MODEL["files"]):
        p.error("incomplete model")
    tok = tokenizer()
    with a.output.open("x") as log:
        for case in a.cases:
            text, raw, answer = CASES[case]
            prompt = encode(tok, text, raw)
            targets = (
                tok.encode(answer, add_special_tokens=False).ids if answer else None
            )
            if targets and not raw:
                targets.append(1)
            for arm in a.arms:
                dense = (
                    0
                    if arm in ("cpu", "prefetch")
                    else a.dense + (a.cache if arm == "maxdense" else 0)
                )
                cache = a.cache if arm in ("cache", "combined", "stream") else 0
                prefetch = arm in ("combined", "stream", "denseprefetch", "prefetch")
                options = {
                    "HOST_MIB": a.host_mib,
                    "READERS": a.readers,
                    "REPLACE": a.replace,
                    "FREEZE": int(a.freeze),
                    "DRAFT": a.draft,
                }
                row = {
                    "options": options,
                    "case": case,
                    "arm": arm,
                    "revision": MODEL["revision"],
                    "prompt": prompt,
                    "targets": targets,
                    "threads": a.threads,
                    "width": a.width,
                    "dense": dense,
                    "cache": cache,
                    "prefetch": prefetch,
                }
                print("Starting", case, arm, flush=True)
                row.update(
                    run(
                        a.cuda if dense else a.cpu,
                        a.model,
                        prompt,
                        a.tokens,
                        a.threads,
                        a.width,
                        dense,
                        cache,
                        prefetch,
                        targets,
                        options=options,
                        stream=arm == "stream",
                    )
                )
                row["text"] = tok.decode(row["ids"], skip_special_tokens=False)
                print(json.dumps(row), file=log, flush=True)
                print(
                    {
                        k: v
                        for k, v in row.items()
                        if k not in ("steps", "prompt", "ids", "revision")
                    },
                    flush=True,
                )


if __name__ == "__main__":
    main()
