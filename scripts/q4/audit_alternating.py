"""Audit a prefix of the isolated SM75 series using local audit.jsonl files only."""
import argparse
import json
import math
from pathlib import Path

from alternating import ARMS, check, plan
from renderer_parity import PINS, require


# Fixed inputs of this specific isolated build, checked against the link and shard manifests.
ARTIFACTS = {
    "turing-route-test": "3a0b29ef4c7e3dbb3adc4329e4903fc2fb1822fffb531a6a62dfd72cd9136903",
    "libggml-base.so.0.13.1": "f31e5c77786eba0cb85650db8028aafc6f52880dc2e51a1bd341d34c1e8a8109",
    "libggml-cpu.so.0.13.1": "4549bb48c7b3c497c7d13161f921ac3727e0329f5f866ba3d6778f164451cf7d",
    "libggml-cuda.so.0.13.1": "0dfa3119ab2d29fe26131327ad2a43bb24ef971eb0763cc61da9fe4b12ae5f65",
    "libggml.so.0.13.1": "70c6c59f964d704e5c113a0bf1a49508f5747aa79a6f3be46b389243311c52dc",
    "libllama-common.so.0.0.67": "22bc0db4ff80df3bb70833834adcb4d53e7ce4c72eaa8af6704da47c61770890",
    "libllama.so.0.0.67": "bc72f9ae01d6b64cb0d693ba01a99ee02cd195060079f273e1beab4bb602e083",
    "libmtmd.so.0.0.67": "a8be891444e2fe94d05e3c50dc73c706dae87a258f768ff97fc5359f8af6ebf2",
    "Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf": "f24fad17c2c44302e95b501338790ab60b71da283e91460c4222a420cf01d406",
    "Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf": "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"
}
MAPPED = set(ARTIFACTS) | {"libcublasLt.so.12.8.4.1", "libcuda.so.620.70.10",
                           "libcublas.so.12.8.4.1", "libcudart.so.12.8.90"}


def check_coverage(rows):
    kinds = [r["event"] for r in rows]
    require(kinds[:3] == ["hashes", "sample", "pressure"], "missing startup coverage")
    if "cleanup" not in kinds:
        require(len(rows) == 3, "missing cleanup")
        return
    require(kinds[-2:] == ["cleanup", "sample"], "missing release coverage")
    ready = next((r["t"] for r in rows if r["event"] == "verified"), None)
    times = [r["t"] for r in rows[3:-2] if r["event"] == "sample"]
    require(ready is not None and times and times[0] < ready < times[-1],
            "missing runtime samples")
    # Bound gaps from preflight completion through the last monitored operation.
    span = [rows[2]["t"], *times, rows[-3]["t"]]
    require(all(0 <= b-a <= 3.5 for a, b in zip(span, span[1:])), "runtime sample gap")


def check_cold(record):
    require(type(record["task"]) is int and record["task"] == 0
            and record["restored"] is None and len(record["events"]) == 1,
            "invalid cold lineage")
    event = record["events"][0]
    require(isinstance(event, list) and len(event) == 6 and event[0] == "create"
            and all(type(x) is int for x in event[1:]) and event[1] == record["task"]
            and event[2] >= 0 and event[3:] == [441, 441, 442], "cold creation mismatch")


def pressure(row, arm, stage):
    dt = row["seconds"]
    require(type(dt) in (int, float) and math.isfinite(dt) and dt > 0, "invalid duration")
    window = row["event"] == "pressure"
    require(not window or dt >= 5, "short pressure window")
    failed = []
    values = {}
    for resource, limit in (("memory", 10000), ("io", 20000)):
        delta = row[resource if window else resource + "_some_us"]
        require(type(delta) is int and delta >= 0, "invalid pressure delta")
        values[resource + "_us"] = delta
        if delta >= limit * dt:
            failed.append(resource)
    if failed:
        return dict(arm=arm, stage=stage, failed=failed, seconds=dt, **values)
    return None


def audit_arm(arm, rows, refs, identity=None):
    require(rows and all(math.isfinite(r["t"]) and r["t"] >= 0 for r in rows), "bad timestamps")
    require(all(a["t"] <= b["t"] for a, b in zip(rows, rows[1:])), "time reversal")
    check_coverage(rows)
    samples = [r for r in rows if r["event"] == "sample"]
    require(samples and samples[0]["free_mb"] > 7000 and samples[0]["cpu"] < 79
            and samples[0]["gpu"] < 65, "startup guard")
    for s in samples:
        require(s["ac"] == 1 and s["other"] == 0 and not s["slow"]
                and s["cpu"] < 94 and s["gpu"] < 83
                and s["throttle"] == samples[0]["throttle"], "runtime guard")
    events = iter(r for r in rows if r["event"] != "sample")

    def take(kind, **fields):
        r = next(events, None)
        require(r and r["event"] == kind and all(r[k] == v for k, v in fields.items()),
                "missing or inconsistent " + kind)
        return r

    def verified():
        mapped = take("verified", auth=True, lab=False, warmup=False, thinking=0, project=0,
                    listener="127.0.0.1:1248")["inodes"]
        require(isinstance(mapped, dict) and set(mapped) == MAPPED
                and all(type(v) is int and v > 0 for v in mapped.values()), "invalid mappings")
        if identity is not None:
            require(identity.setdefault("mapped", mapped) == mapped, "cross-arm mapping drift")
        return mapped

    def request(number, path):
        take("request", number=number, path="/" + path)
        take("status", number=number, status=200)

    take("hashes", files=ARTIFACTS)
    stop = pressure(take("pressure"), arm, "pre_start")
    count = 0
    if not stop:
        mappings = verified()
        stop = pressure(take("pressure"), arm, "post_ready")
        for i, (key, cache) in enumerate(plan(arm)):
            if stop:
                break
            request(3*i + 1, "apply-template")
            request(3*i + 2, "tokenize")
            rendered, tokens = PINS[key]
            take("pins", index=i, fixture=key, cache=cache, rendered=rendered,
                 tokens=tokens, n=570 if key else 33)
            request(3*i + 3, "v1/chat/completions")
            row = take("result", rendered_sha256=rendered)
            check(row, arm, i, refs)
            count += 1
            stop = pressure(row, arm, f"request_{i}")
            if stop:
                break
            record = take("lineage")
            if arm.startswith("cold"):
                check_cold(record)
                refs[key] = row
            elif i == 0:
                stop = pressure(take("pressure"), arm, "after_warmup")
        if not stop:
            if not arm.startswith("cold"):
                take("survival")
            require(verified() == mappings, "mapping drift")
        take("cleanup", calls=3*count, code=0, launches=count, stops=count,
             clear=True, key_removed=True)
    require(next(events, None) is None, "unexpected activity after stop")
    return count, stop


def audit(series):
    require(series and list(series) == list(ARMS[:len(series)]), "nonconsecutive arms")
    refs, identity = {}, {}
    total = comparisons = 0
    stop = None
    for arm, rows in series.items():
        require(not stop, "later arm after failure")
        count, stop = audit_arm(arm, rows, refs, identity)
        total += count
        if not arm.startswith("cold"):
            comparisons += max(0, count - 2)
    require(stop or len(series) == len(ARMS), "unexplained incomplete series")
    return dict(status="pressure_stop" if stop else "records_complete", stop=stop,
                generations=total, pin_checks=2*total, cold_references=len(refs),
                table_turns_in_comparison_arms=comparisons, latency_verdict="unassessed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    try:
        series = {}
        for arm in ARMS:
            if (root / arm).exists():
                with (root / arm / "audit.jsonl").open() as f:
                    series[arm] = [json.loads(line) for line in f]
        print(json.dumps(audit(series), sort_keys=True))
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        parser.error("incomplete, unsupported or inconsistent series evidence")
