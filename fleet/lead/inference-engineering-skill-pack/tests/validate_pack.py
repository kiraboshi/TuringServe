#!/usr/bin/env python3
"""Static checks for the inference-engineering skill pack.

Optionally verify the facts quoted by the pack against preserved 2026-12-28
baseline and paired-trace evidence:

    python3 tests/validate_pack.py \
      --evidence-root /path/to/.../outputs/deepseek

The tests read small JSON summaries, pressure logs, and the paired-trace stderr.
They do not run a model, touch a GPU, or modify evidence.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import statistics
import sys
from pathlib import Path


PACK = Path(__file__).resolve().parent.parent
EXPECTED_SKILLS = {
    "inference-engineering",
    "inference-baseline",
    "inference-bottleneck-model",
    "inference-memory-hierarchy",
    "inference-quality-gates",
    "inference-serving-triage",
    "inference-profiling-ledger",
    "inference-change-review",
}


class Checker:
    def __init__(self) -> None:
        self.passed = 0
        self.failed: list[str] = []

    def check(self, ok: bool, label: str, detail: str = "") -> None:
        if ok:
            self.passed += 1
            print(f"PASS  {label}")
        else:
            message = f"FAIL  {label}" + (f": {detail}" if detail else "")
            print(message)
            self.failed.append(message)

    def done(self) -> int:
        print(f"\n{self.passed} checks passed, {len(self.failed)} failed")
        return 0 if not self.failed else 1


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def frontmatter(text: str) -> dict[str, str] | None:
    if not text.startswith("---\n"):
        return None
    end = text.find("\n---", 4)
    if end < 0:
        return None
    fields: dict[str, str] = {}
    for line in text[4:end].splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        fields[key.strip()] = value.strip().strip('"').strip("'")
    return fields


def markdown_files() -> list[Path]:
    return sorted([*PACK.glob("*.md"), *PACK.glob("references/*.md"),
                   *PACK.glob("skills/*/SKILL.md"), *PACK.glob("templates/*.md")])


def check_static(c: Checker) -> None:
    skill_files = sorted((PACK / "skills").glob("*/SKILL.md"))
    c.check(
        {p.parent.name for p in skill_files} == EXPECTED_SKILLS,
        "eight skill directories and entrypoints",
        f"found {sorted(p.parent.name for p in skill_files)}",
    )

    descriptions: list[str] = []
    for path in skill_files:
        text = read(path)
        fm = frontmatter(text)
        c.check(fm is not None, f"{path.parent.name} has frontmatter")
        if not fm:
            continue
        c.check(fm.get("name") == path.parent.name, f"{path.parent.name} name matches directory", str(fm.get("name")))
        desc = fm.get("description", "")
        descriptions.append(desc)
        c.check(0 < len(desc) <= 1024, f"{path.parent.name} description length", str(len(desc)))
        for heading in ("## When to use", "## Output", "## When not to use"):
            c.check(heading in text, f"{path.parent.name} has {heading}")
        c.check("## Related skills" in text, f"{path.parent.name} has related skills")
    c.check(len(descriptions) == len(set(descriptions)), "skill descriptions are unique")

    for path in markdown_files():
        text = read(path)
        for target in re.findall(r"(?<!!)\[[^\]]*\]\(([^)]+)\)", text):
            target = target.split("#", 1)[0].strip()
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (path.parent / target).resolve()
            c.check(resolved.exists(), f"{path.relative_to(PACK)} link resolves: {target}")

    for path in markdown_files():
        text = read(path)
        in_fence = False
        block: list[str] = []
        for line in text.splitlines():
            if line.startswith("```"):
                if not in_fence:
                    block = []
                    in_fence = True
                else:
                    if block and block[0].strip().lower() == "json":
                        json.loads("\n".join(block[1:]))
                    in_fence = False
                    block = []
            elif in_fence:
                block.append(line)

        rows: list[list[str]] = []
        for line in text.splitlines() + [""]:
            if line.strip().startswith("|"):
                rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
            else:
                if rows:
                    widths = {len(row) for row in rows}
                    c.check(len(widths) == 1, f"{path.relative_to(PACK)} table column counts", str([len(r) for r in rows]))
                rows = []

    # JSON example consistency: the evidence schema is a run packet, not a fiction.
    schema = read(PACK / "references" / "evidence-schema.md")
    blocks = re.findall(r"```json\n(.*?)\n```", schema, re.S)
    c.check(bool(blocks), "evidence schema has a JSON example")
    if blocks:
        packet = json.loads(blocks[0])
        for name, obj in packet["in_run"].items():
            if isinstance(obj, dict) and {"min", "median", "max"} <= obj.keys():
                values = [obj["min"], obj["median"], obj["max"]]
                c.check(min(values) <= obj["median"] <= max(values),
                        f"evidence example {name} ordered min/median/max", str(values))
            elif isinstance(obj, dict) and {"min", "max"} <= obj.keys() and obj["min"] is not None:
                c.check(obj["min"] <= obj["max"], f"evidence example {name} ordered min/max")
        c.check(set(packet["verdicts"]) == {
            "correctness", "measurement_completeness", "speed_comparability"
        }, "evidence example has three separate verdicts")
        c.check(packet["trace"]["enabled"] is False, "evidence example trace is explicitly disabled")

        parsed_blocks = [json.loads(raw) for raw in blocks]
        parity_blocks = [
            obj for obj in parsed_blocks
            if isinstance(obj, dict) and "parity" in obj
        ]
        c.check(len(parity_blocks) == 1,
                "evidence schema has one parity shape example",
                str(len(parity_blocks)))
        if parity_blocks:
            parity = parity_blocks[0]["parity"]
            labels = {
                "exact_token_parity", "token_ids_unmatched_cache",
                "text_only_agreement", "task_only_agreement", "parity_failure",
                "mixed", "not_established",
            }
            hash_kinds = {"raw_bytes", "normalized_text", "token_ids"}
            stop_reasons = {
                "eos", "length", "stop_sequence", "client_stop", "error",
                "not_applicable", "unknown",
            }
            reset_policies = {
                "fresh_state_per_case", "reused_prefix", "shared_context",
                "unknown",
            }
            arm_fields = {
                "hash", "hash_input_kind", "stop_reason", "generated_count",
                "cached_prompt_count", "reset_policy",
            }
            c.check(parity.get("comparison") in labels,
                    "parity example uses an allowed comparison label",
                    str(parity.get("comparison")))
            cases = parity.get("cases") or []
            c.check(bool(cases), "parity example has at least one case")
            for index, case in enumerate(cases):
                c.check({"control", "candidate", "verdict"} <= case.keys(),
                        f"parity case {index} has control, candidate, verdict")
                for arm_name in ("control", "candidate"):
                    arm = case.get(arm_name, {})
                    c.check(arm_fields <= arm.keys(),
                            f"parity case {index} {arm_name} has required fields")
                    c.check(arm.get("hash_input_kind") in hash_kinds,
                            f"parity case {index} {arm_name} hash input kind allowed",
                            str(arm.get("hash_input_kind")))
                    c.check(arm.get("stop_reason") in stop_reasons,
                            f"parity case {index} {arm_name} stop reason allowed",
                            str(arm.get("stop_reason")))
                    c.check(arm.get("reset_policy") in reset_policies,
                            f"parity case {index} {arm_name} reset policy allowed",
                            str(arm.get("reset_policy")))
                    generated = arm.get("generated_count")
                    cached = arm.get("cached_prompt_count")
                    c.check(isinstance(generated, int) and not isinstance(generated, bool),
                            f"parity case {index} {arm_name} generated count is an integer",
                            repr(generated))
                    c.check(isinstance(cached, int) and not isinstance(cached, bool),
                            f"parity case {index} {arm_name} cached prompt count is an integer",
                            repr(cached))
                c.check(case.get("verdict") in labels,
                        f"parity case {index} verdict allowed",
                        str(case.get("verdict")))
                if case.get("verdict") == "exact_token_parity":
                    control = case.get("control", {})
                    candidate = case.get("candidate", {})
                    c.check(control.get("hash_input_kind") == "token_ids"
                            and candidate.get("hash_input_kind") == "token_ids",
                            f"parity case {index} exact label uses token IDs")
                    for field in ("hash", "stop_reason", "generated_count",
                                  "cached_prompt_count", "reset_policy"):
                        c.check(control.get(field) == candidate.get(field),
                                f"parity case {index} exact label matches {field}")
            if len(cases) == 1:
                c.check(parity.get("comparison") == cases[0].get("verdict"),
                        "single-case parity comparison matches case verdict")
    # Content checks: live-test corrections must stay in the pack.
    required = {
        "skills/inference-bottleneck-model/SKILL.md": [
            "block-device reads", "1,800.4 MB/token", "layer-variable", "not a hit rate",
            "9.66 tok/s", "actual link traffic",
        ],
        "skills/inference-baseline/SKILL.md": [
            "optional counters", "safety telemetry", "96-token", "partial summary",
            "hash_input_kind", "stop_reason", "generated_count",
            "cached_prompt_count", "reset_policy", "text-only agreement",
        ],
        "skills/inference-engineering/SKILL.md": [
            "mmaps far more than RAM", "three verdicts", "Text is not tokens",
            "hash input kind", "cached prompt count", "reset policy",
        ],
        "skills/inference-memory-hierarchy/SKILL.md": [
            "decaying LFU", "not LRU", "occupancy", "block-device", "frozen starting state",
            "route_replay.py", "6,960-access", "7,680-request", "6,912,000",
            "7,649,280", "9,123,840", "44–58", "1,800.4 MB/token", "withdrawn",
        ],
        "skills/inference-quality-gates/SKILL.md": [
            "three separate verdicts", "measurement completeness", "29 consumed inputs",
            "1,160 route rows", "route parity", "gold-answer agreement",
            "hash input kind", "hash_input_kind", "raw_bytes", "normalized_text",
            "token_ids", "stop_reason", "generated_count", "cached_prompt_count",
            "reset_policy", "text_only_agreement", "token_ids_unmatched_cache",
            "parity_failure", "changed EOS/length stop", "cache reuse",
        ],
        "skills/inference-profiling-ledger/SKILL.md": [
            "optional counters optional", "safety telemetry fail closed", "absolute path",
            "hash_input_kind", "stop_reason", "generated_count",
            "cached_prompt_count", "reset_policy", "Visible text alone is not token parity",
        ],
        "skills/inference-change-review/SKILL.md": [
            "delta.content", "including whitespace", "unattributed residual",
            "once per stream event", "Expect 5 ms", "test_parse_stream_first_content.py",
            "Completeness and trace", "missing exit status",
            "hash_input_kind", "raw_bytes", "normalized_text", "token_ids",
            "stop_reason", "generated_count", "cached_prompt_count",
            "reset_policy", "text_only_agreement", "Same visible text", "cache reuse",
        ],
        "skills/inference-serving-triage/SKILL.md": ["optional counter", "safety telemetry"],
        "references/evidence-schema.md": [
            "absolute path", "1,160 route rows", "verdicts",
            "parity", "hash_input_kind", "raw_bytes", "normalized_text",
            "token_ids", "stop_reason", "generated_count",
            "cached_prompt_count", "reset_policy", "text_only_agreement",
            "token_ids_unmatched_cache", "parity_failure",
            "Same visible text with a changed EOS/length stop",
        ],
        "references/local-context-2026-12-28.md": [
            "Paired forced JSON trace", "1,160 route rows", "TS_DS_EXPERT_MIB=0",
            "407.5 MB/token of block-device reads", "1,800.4 MB/token", "6,960-access",
            "7,680-request", "6,912,000", "7,649,280", "9,123,840", "44–58",
            "88 IQ1_S", "withdrawn", "3/3 reference hashes",
            "64/64 identical texts", "text-only agreement", "reset policy",
        ],
        "templates/run-packet.md": [
            "Hash input kind", "Stop reason", "Generated count",
            "Cached prompt count", "Reset policy", "text_only_agreement",
        ],
        "README.md": [
            "0.3.2-draft", "## Tests", "Three verdicts", "Text is not tokens",
            "hash input kind", "stop reason", "generated count",
            "cached prompt count", "reset policy",
            "Loaded into the DSH user skills root",
        ],
        "REVIEW.md": [
            "0.3.2-draft", "Live-experience checks", "Must-pass regression cases",
            "3/3 reference hashes", "64/64 identical texts", "text-only agreement",
            "reset policy", "Same visible text with a changed EOS/length stop",
        ],
        "TEST-REPORT.md": [
            "0.3.2-draft", "hash_input_kind", "text-only",
        ],
    }
    for rel, needles in required.items():
        text = read(PACK / rel)
        for needle in needles:
            c.check(needle in text, f"{rel} carries: {needle}")

    for rel in ("skills/inference-bottleneck-model/SKILL.md",
                "skills/inference-memory-hierarchy/SKILL.md",
                "references/local-context-2026-12-28.md"):
        text = read(PACK / rel)
        for stale in ("4.79", "1,149"):
            c.check(stale not in text, f"{rel} omits withdrawn figure {stale}")

    c.check("0.3.2-draft" in read(PACK / "README.md"), "README version is 0.3.2")
    c.check("0.3.2-draft" in read(PACK / "REVIEW.md"), "review version is 0.3.2")
    c.check("0.3.2-draft" in read(PACK / "TEST-REPORT.md"), "test report version is 0.3.2")
    c.check("Loaded into the DSH user skills root" in read(PACK / "README.md"),
            "README records DSH load status")
    c.check("Not installed" not in read(PACK / "README.md"),
            "README no longer says not installed")


def pair_pressure(path: Path) -> tuple[float, float]:
    io: list[float] = []
    memory: list[float] = []
    for line in read(path).splitlines():
        sample = json.loads(line)
        m_io = re.search(r"full avg10=([0-9.]+)", sample["io"])
        m_mem = re.search(r"full avg10=([0-9.]+)", sample["memory"])
        if m_io and m_mem:
            io.append(float(m_io.group(1)))
            memory.append(float(m_mem.group(1)))
    return statistics.median(io), statistics.median(memory)


def route_rows(path: Path) -> tuple[int, int, int]:
    rows = 0
    positions: set[int] = set()
    layers: set[int] = set()
    for line in read(path).splitlines():
        if line.startswith("io_trace_route ") or line.startswith("io_trace "):
            rows += 1
            match = re.search(r"layer=(\d+) pos=(\d+)", line)
            if match:
                layers.add(int(match.group(1)))
                positions.add(int(match.group(2)))
    return rows, len(positions), len(layers)


def close(value: float, target: float, tolerance: float = 0.01) -> bool:
    return abs(value - target) <= tolerance


def check_live(c: Checker, root: Path) -> None:
    c.check((root / "code" / "summary.json").exists(), "evidence root has code summary", str(root))
    if not (root / "code" / "summary.json").exists():
        return

    code = json.loads(read(root / "code" / "summary.json"))
    c.check(code["generated"] == 96, "code generates 96 tokens")
    c.check(code["first_difference_vs_archive"] is None, "code has no archive difference")
    c.check(code["resident_matrices"] == 323, "323 resident matrices")
    c.check(code["allocated_bytes"] == 6030058112, "allocated 6,030,058,112 B")
    c.check(close(code["read_MB_per_step"], 400.98, 0.02), "code read rate 400.98 MB/step")
    c.check(close(code["decode_tps"], 0.6846, 0.001), "code decode 0.6846 tok/s")

    expected_quality = {"python": (42, 38), "math": (2, 2), "capital": (2, 2), "format": (8, 7)}
    nll_exact = 0
    correct = 0
    generated = 0
    for case, (count, correct_count) in expected_quality.items():
        data = json.loads(read(root / case / "summary.json"))
        c.check(data["generated"] == count, f"{case} generates {count}")
        c.check(data["nll_exact"] == count, f"{case} NLL exact {count}/{count}")
        c.check(data["correct"] == correct_count, f"{case} reference agreement {correct_count}/{count}")
        c.check(data["first_difference_vs_archive"] is None, f"{case} no archive difference")
        generated += data["generated"]
        nll_exact += data["nll_exact"]
        correct += data["correct"]
    c.check(generated == 54 and nll_exact == 54, "quality total 54/54 NLL exact")
    c.check(correct == 49, "quality reference agreement 49/54")

    repeat = json.loads(read(root / "repeat" / "summary.json"))
    c.check(repeat["generated"] == 96, "repeat generates 96 tokens")
    c.check(repeat["first_difference_vs_archive"] is None, "repeat has no archive difference")
    c.check(close(repeat["decode_tps"], 0.7034, 0.0001), "repeat decode 0.7034")
    c.check(close(repeat["first_step_s"], 35.93, 0.01), "repeat first step 35.93 s")
    c.check(close(repeat["wall_s"], 177.04, 0.02), "repeat wall 177.04 s")

    pressure = root / "repeat-pressure.jsonl"
    c.check(pressure.exists(), "repeat pressure log exists")
    started = dt.datetime.fromisoformat(repeat["started"])
    all_rows = [json.loads(line) for line in read(pressure).splitlines()]
    in_run = [r for r in all_rows if dt.datetime.fromisoformat(r["utc"]) >= started]
    mem = [r["memory"][1]["avg10"] for r in all_rows]
    io = [r["io"][1]["avg10"] for r in all_rows]
    c.check(close(mem[0], 0.41, 0.005) and close(io[0], 1.03, 0.005),
            "quiet preflight full PSI 0.41/1.03", f"{mem[0]}/{io[0]}")
    in_mem = [r["memory"][1]["avg10"] for r in in_run]
    in_io = [r["io"][1]["avg10"] for r in in_run]
    c.check(close(statistics.median(in_mem), 26.35, 0.01)
            and close(statistics.median(in_io), 37.65, 0.01),
            "in-run full PSI median 26.35/37.65",
            f"{statistics.median(in_mem)}/{statistics.median(in_io)}")
    c.check(close(max(in_mem), 64.69, 0.01) and close(max(in_io), 71.04, 0.01),
            "in-run full PSI max 64.69/71.04", f"{max(in_mem)}/{max(in_io)}")

    for arm in ("off", "on"):
        summary = json.loads(read(root / "pair" / arm / "summary.json"))
        c.check(summary["generated"] == 8 and summary["nll_exact"] == 8,
                f"pair {arm} 8/8 NLL exact")
        c.check(summary["correct"] == 7, f"pair {arm} reference agreement 7/8")
        c.check(summary["first_difference_vs_archive"] is None,
                f"pair {arm} no archive difference")
        rows, positions, layers = route_rows(root / "pair" / arm / "stderr")
        c.check(rows == 1160, f"pair {arm} 1,160 route rows", str(rows))
        c.check(positions == 29 and layers == 40,
                f"pair {arm} 29 positions x 40 layers", f"{positions}x{layers}")

    checks = root / "pair" / "checks.txt"
    checks_text = read(checks) if checks.exists() else ""
    c.check("positions=29" in checks_text and "records=1160" in checks_text,
            "paired checker reports 29 positions / 1,160 records")
    c.check("route_digest: match" in checks_text, "paired route digest reported match")
    c.check("engrams=58" in checks_text, "paired checker reports 58 engram calls")
    c.check("5be1cdd33427c3db4d23e3949b9e17f7414d29ccb9e043c2666853b3ef7a2a93" in checks_text,
            "paired route digest present")

    io_off, mem_off = pair_pressure(root / "pair" / "off" / "samples.jsonl")
    io_on, mem_on = pair_pressure(root / "pair" / "on" / "samples.jsonl")
    c.check(close(io_off, 4.15, 0.01) and close(mem_off, 1.59, 0.01),
            "pair off PSI median 4.15/1.59", f"{io_off}/{mem_off}")
    c.check(close(io_on, 25.475, 0.01) and close(mem_on, 22.69, 0.01),
            "pair on PSI median 25.48/22.69", f"{io_on}/{mem_on}")

    off_identity = json.loads(read(root / "pair" / "off" / "identity.json"))
    on_identity = json.loads(read(root / "pair" / "on" / "identity.json"))
    off_env = dict(off_identity["env"])
    on_env = dict(on_identity["env"])
    c.check(off_env.pop("TS_DS_IO_TRACE") == "0" and on_env.pop("TS_DS_IO_TRACE") == "1",
            "pair arms differ in TS_DS_IO_TRACE 0 -> 1")
    c.check(off_env == on_env, "pair arms have identical env apart from trace flag")
    c.check({k: v for k, v in off_identity.items() if k != "env"}
            == {k: v for k, v in on_identity.items() if k != "env"},
            "pair arms have identical identity apart from env")
    for label, identity in (("off", off_identity), ("on", on_identity)):
        hashes = identity["sha256"]
        c.check(all(Path(path).is_absolute() for path in hashes),
                f"pair {label} identity sha256 keys are absolute paths")
        c.check(all(re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes.values()),
                f"pair {label} identity hashes are SHA-256")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-root", type=Path)
    args = parser.parse_args()
    checker = Checker()
    check_static(checker)
    if args.evidence_root:
        check_live(checker, args.evidence_root)
    return checker.done()


if __name__ == "__main__":
    sys.exit(main())
