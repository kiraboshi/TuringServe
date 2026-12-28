"""Validate one isolated, uncached 56-token Qwen4 staging request excerpt."""
import argparse
import json
import re
from pathlib import Path

from review_io import counters, require, summarize

SLOT = re.compile(r"[0-9.]+ I slot +\w+: id +0 \| task (\d+) \| +(.*)")
STAGE = re.compile(r"q4-stage layer=(\d+) projection=(gate|up|down) tokens=56 unique=(\d+) "
                   r"policy=(full|packed) expert_bytes=(\d+) weight_bytes=(\d+) "
                   r"stage_calls=(\d+) pinned=1 gap1=(\d+) gap2=(\d+)")
FIELDS = "width unique bytes reads wait_us cached misses bypass direct stage_us naps_total inline_ids pairs".split()


def validate(lines, *, project2=False, warmup=False, trace=True):
    require(trace or project2, "OFF requires project2")
    require(not warmup or project2, "warmup requires project2")
    allocation = status = False
    direct = 10878976 if warmup else 0
    task = None
    prefetch = http = False
    state = "launch"
    layers = []
    io = []
    weight = calls = excess = 0
    gaps = {policy: dict(gap1=0, gap2=0) for policy in ("packed", "full")}
    added = 0
    for line in lines:
        require(state != "done", "extra record after release")
        if line.startswith("q4-stage"):
            match = STAGE.fullmatch(line)
            require(trace and state == "stage" and match and len(layers) < 117, "unexpected staging record")
            layer, op, unique, policy, unit, size, runs, one, two = match.groups()
            one, two = int(one), int(two)
            layer, unique, unit, size, runs = map(int, (layer, unique, unit, size, runs))
            index, pos = divmod(len(layers), 3)
            require(layer == index and op == ("gate", "up", "down")[pos], "projection order")
            down = 557056 if 16 <= layer <= 23 or layer >= 32 else 450560
            require(unit == (down if pos == 2 else 401408), "expert format")
            full = unique >= 192
            require(8 <= unique <= 256 and policy == ("full" if full else "packed"), "policy")
            require(size == unit*(256 if full else unique), "logical bytes")
            require(1 <= runs <= (1 if full else min(unique, 257-unique)), "impossible runs")
            # Each remaining internal gap in a packed mask needs at least three holes.
            other = 0 if full else runs - 1 - one - two
            require(other >= 0 and one + two < unique and
                    one + 2*two + 3*other <= 256-unique, "impossible internal gaps")
            gaps[policy]["gap1"] += one
            gaps[policy]["gap2"] += two
            if not full:
                added += unit*(one+2*two)
            if pos:
                require((unique, runs, one, two) == layers[-1], "inconsistent shared routes")
            layers.append((unique, runs, one, two))
            weight += size
            calls += runs
            excess += size - unique*unit
        elif line.startswith("q4-io "):
            require(state in ("stage", "io") and len(layers) == (117 if trace else 0), "early or late IO record")
            row = counters(line)
            require(list(row) == FIELDS and row["reads"] == 40 and row["bypass"] == 0
                    and row["direct"] == (row["bytes"] if io else direct), "unexpected IO profile")
            if not io:
                require((row["width"], row["cached"], row["misses"]) ==
                        (1, 3, 24 if warmup else 0) and (warmup or row["stage_us"] == 0), "final layer cache")
                require(row["unique"] == 3668 and row["bytes"] - direct == 4734001152, "prefill totals")
                if trace:
                    require(row["unique"] == 8 + sum(n for n, *_ in layers[::3])
                            and row["bytes"] - direct == weight, "prefill totals")
                mode = (row["inline_ids"], row["pairs"])
                if project2:
                    require(mode == (3, 1) and row["naps_total"] == (1 if warmup else 602),
                            "project2 mode or nap sequence")
                require(mode in ((0, 0), (3, 0), (3, 1)), "projection mode")
            else:
                require((row["inline_ids"], row["pairs"]) == (40*mode[0], 40*mode[1])
                        and row["naps_total"] == io[-1]["naps_total"]+40, "mixed decode profile")
            io.append(row)
            state = "io"
        else:
            require("q4-stage" not in line and "q4-io" not in line, "interleaved diagnostic")
            if re.fullmatch(r"[0-9.]+ I ple_prefetch_rows: prefill rows=\d+ pages=\d+ madvise=\d+ threads=\d+ async=[01]", line):
                require(not prefetch and state == "stage" and not layers, "misplaced prefetch")
                prefetch = True
                continue
            if re.fullmatch(r"[0-9.]+ I srv +log_server_r: done request: POST /v1/chat/completions 127\.0\.0\.1 200", line):
                require(not http and state == "io", "ambiguous HTTP request")
                http = True
                continue
            if re.fullmatch(r"q4-dma mode=0 groups=\d+ batches=\d+ splits=0 dma_us=\d+ overlap_us=0", line):
                require(state == "io", "unexpected DMA record")
                continue
            if warmup and re.fullmatch(
                    r"turing_moe_cache: allocated 4498\.8 MiB \(10920 slots, pools=1 slabs=1 "
                    r"admission=0; free VRAM before=[0-9]+\.[0-9]+ MiB\)", line):
                require(state == "stage" and not allocation, "cache allocation")
                allocation = True
                continue
            if warmup and re.fullmatch(
                    r"[0-9.]+ I ple_prefetch_rows: enabled calls=1 last rows=16 pages=16 "
                    r"madvise=16 \| totals rows=16 pages=16 madvise=16", line):
                require(state == "io" and not status, "prefetch status")
                status = True
                continue
            match = SLOT.fullmatch(line)
            require(match and (task is None or match[1] == task), "unexpected line or task")
            task, event = match.groups()
            if state == "launch" and event == "processing task, is_child = 0":
                state = "prompt"
            elif state == "prompt" and re.fullmatch(r"new prompt, n_ctx_slot = \d+, n_keep = 0, task\.n_tokens = 56", event):
                require(not project2 or "n_ctx_slot = 2048," in event, "context size")
                state = "cache"
            elif state == "cache" and event == "cached n_tokens = 0, memory_seq_rm [0, end)":
                state = "sampler"
            elif state == "sampler" and re.fullmatch(r"init sampler, took [0-9.]+ ms, tokens: text = 56, total = 56", event):
                state = "stage"
            elif state == "io" and re.fullmatch(r"n_decoded = +\d+, tg = +[0-9.]+ t/s", event):
                continue
            elif state == "io" and re.fullmatch(r"prompt eval time = +[0-9.]+ ms / +56 tokens +\([^()]+\)", event):
                state = "eval"
            elif state == "eval" and re.fullmatch(rf"eval time = +[0-9.]+ ms / +{len(io)} tokens +\([^()]+\)", event):
                if len(io) > 1:
                    summarize(int(task), io, len(io))
                state = "total"
            elif state == "total" and re.fullmatch(rf"total time = +[0-9.]+ ms / +{56+len(io)} tokens", event):
                state = "reuse"
            elif state == "reuse" and re.fullmatch(r"graphs reused = +\d+", event):
                state = "release"
            elif state == "release" and event == f"stop processing: n_tokens = {55+len(io)}, truncated = 0":
                state = "done"
            else:
                raise ValueError("unexpected request boundary or chronology")
    require(state == "done", "incomplete request")
    if project2:
        require(http and (allocation or not warmup), "missing POST or allocation")
        require(len(io) == (16 if warmup else 384), "project2 request length")
    if not trace:
        return dict(excluded_decode_rows=len(io)-1)
    full_count = sum(n >= 192 for n, *_ in layers[::3])
    return dict(projection_gaps=gaps, packed_bridge_bytes=added,
                full_layers=full_count, packed_layers=39-full_count, weight_bytes=weight,
                excess_weight_bytes=excess, stage_calls=calls, excluded_decode_rows=len(io)-1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("excerpt", type=Path)
    try:
        print(json.dumps(validate(parser.parse_args().excerpt.read_text().splitlines())))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
