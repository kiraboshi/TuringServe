#!/usr/bin/env python3
"""Standalone offline verifier for a lengths run: task IDs and checkpoints.

Reads a server log and the enriched evidence file, and checks:
  - exactly one warmup launch (task 0), then the 24 evidence tasks in order
  - no missing, reordered, or duplicate launches
  - per-task created/restored checkpoint token counts agree with the log,
    in both directions, unconditionally
  - each checkpoint event is bound to the task ID on its own line; events
    that disagree with the active launch, are orphaned, or are malformed
    are rejected

The 24-row-plus-warmup shape is specific to the lengths1 sequence: the
opener-reset runs add launches, so their mapping differs.

No raw logs are copied into git; this script only reads them.

Usage:
    python3 verify_task_log.py --log <path>/log --evidence <path>/evidence
    python3 verify_task_log.py --selftest
"""
import argparse
import json
import re
import sys

LAUNCH_RE = re.compile(r"launch_slot_: id\s+\d+ \| task (\d+) \|")
# Each checkpoint line carries its own task ID; bind the event to that ID and
# reject lines that do not match the active launch.
CREATED_RE = re.compile(
    r"\| task (\d+) \| created context checkpoint \d+ of \d+ "
    r"\(pos_min = \d+, pos_max = \d+, n_tokens = (\d+),")
RESTORED_RE = re.compile(
    r"\| task (\d+) \| restored context checkpoint "
    r"\(pos_min = \d+, pos_max = \d+, n_tokens = (\d+),")
CHECKPOINT_LINE = re.compile(r"(created|restored) context checkpoint")

EXPECTED_TASKS = 24
WARMUP_TASK = "0"


class FailClosed(Exception):
    pass


def parse_log(path):
    """Parse launches and checkpoint events, bound to their own task IDs.

    Returns (launches, created, restored, problems). `problems` holds orphaned
    or malformed checkpoint lines so the caller can fail closed instead of
    silently attributing them to the most recent launch.
    """
    launches = []
    created = {}
    restored = {}
    problems = []
    current = None
    with open(path, errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            m = LAUNCH_RE.search(line)
            if m:
                current = m.group(1)
                launches.append(current)
                continue
            if "launch_slot_:" in line and "processing task" in line:
                problems.append(f"line {lineno}: malformed launch")
            if not CHECKPOINT_LINE.search(line):
                continue
            m = CREATED_RE.search(line)
            if m:
                tid, nt = m.group(1), int(m.group(2))
                if current is None:
                    problems.append(f"line {lineno}: created checkpoint before any launch (task {tid})")
                elif tid != current:
                    problems.append(
                        f"line {lineno}: created checkpoint task {tid} but active launch is {current}")
                else:
                    created.setdefault(tid, []).append(nt)
                continue
            m = RESTORED_RE.search(line)
            if m:
                tid, nt = m.group(1), int(m.group(2))
                if current is None:
                    problems.append(f"line {lineno}: restored checkpoint before any launch (task {tid})")
                elif tid != current:
                    problems.append(
                        f"line {lineno}: restored checkpoint task {tid} but active launch is {current}")
                else:
                    restored.setdefault(tid, []).append(nt)
                continue
            problems.append(f"line {lineno}: malformed checkpoint line: {line.strip()[:120]}")
    return launches, created, restored, problems


def _typed_list(row, key, where):
    """Require the field to be present and a list of ints (no silent default)."""
    if key not in row or row[key] is None:
        raise FailClosed(f"{where}: missing required field {key!r}")
    val = row[key]
    if not isinstance(val, list):
        raise FailClosed(f"{where}: {key!r} must be a list, got {type(val).__name__}")
    for item in val:
        if isinstance(item, bool) or not isinstance(item, int):
            raise FailClosed(f"{where}: {key!r} entries must be ints, got {item!r}")
    return val


def verify(log_path, evidence_rows, *, expected_tasks=EXPECTED_TASKS):
    launches, created, restored, problems = parse_log(log_path)
    issues = list(problems)

    if not launches:
        raise FailClosed(f"{log_path}: no launch_slot_ lines found")

    # warmup must be the first launch and appear once
    if launches[0] != WARMUP_TASK:
        issues.append(f"first launch is task {launches[0]}, expected warmup task 0")
    if launches.count(WARMUP_TASK) != 1:
        issues.append(f"warmup task 0 appears {launches.count(WARMUP_TASK)} times, expected 1")

    for index, row in enumerate(evidence_rows, 1):
        if not isinstance(row, dict) or not re.fullmatch(r"[0-9]+", str(row.get("task"))):
            raise FailClosed(f"row {index}: expected an object with a numeric task ID")
    ev_tasks = [str(r["task"]) for r in evidence_rows]
    if len(ev_tasks) != expected_tasks:
        raise FailClosed(f"evidence: expected {expected_tasks} rows, got {len(ev_tasks)}")

    # no duplicate launches at all
    dups = sorted({t for t in launches if launches.count(t) > 1})
    if dups:
        issues.append(f"duplicate launches: {dups}")

    # evidence tasks must be the launches after the warmup, in the same order
    measured = launches[1:]
    if measured != ev_tasks:
        if len(measured) != len(ev_tasks):
            issues.append(
                f"launch count {len(measured)} (after warmup) != evidence rows {len(ev_tasks)}")
        else:
            for i, (a, b) in enumerate(zip(measured, ev_tasks)):
                if a != b:
                    issues.append(
                        f"task order mismatch at position {i}: log {a}, evidence {b}")
                    break
        missing = sorted(set(ev_tasks) - set(launches))
        if missing:
            issues.append(f"evidence tasks missing from log: {missing}")
        extra = sorted(set(measured) - set(ev_tasks))
        if extra:
            issues.append(f"launches not in evidence: {extra}")

    # created/restored must be present typed lists and agree UNCONDITIONALLY
    # with the log in both directions.
    for r in evidence_rows:
        t = str(r.get("task"))
        where = f"task {t}"
        ev_created = _typed_list(r, "created", where)
        ev_restored = _typed_list(r, "restored", where)
        log_created = created.get(t, [])
        log_restored = restored.get(t, [])
        if ev_created != log_created:
            issues.append(
                f"{where}: evidence created {ev_created} != log {log_created}")
        if ev_restored != log_restored:
            issues.append(
                f"{where}: evidence restored {ev_restored} != log {log_restored}")

    return {"launches": len(launches), "measured": len(measured),
            "warmup": WARMUP_TASK, "issues": issues}


def _selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        print(("PASS  " if cond else "FAIL  ") + name)
        ok = ok and cond

    def raises(fn):
        try:
            fn()
            return False
        except FailClosed:
            return True

    def make_log(tasks, warmup="0"):
        lines = []
        for t in ([warmup] if warmup is not None else []) + list(tasks):
            lines.append(f"0.1.1.1 I slot launch_slot_: id  0 | task {t} | processing task")
            lines.append(f"0.1.2.1 I slot create_check: id  0 | task {t} | created context checkpoint 1 of 2 (pos_min = 1, pos_max = 1, n_tokens = 13, size = 1 MiB)")
            if t != "0":
                lines.append(f"0.1.3.1 W slot update_slots: id  0 | task {t} | restored context checkpoint (pos_min = 1, pos_max = 1, n_tokens = 13, n_past = 13, size = 1 MiB)")
        return "\n".join(lines) + "\n"

    tasks = [str(10 + i) for i in range(EXPECTED_TASKS)]
    evidence = [{"task": t, "created": [13], "restored": [13]} for t in tasks]

    import tempfile, os
    with tempfile.TemporaryDirectory() as td:
        lp = os.path.join(td, "log")
        with open(lp, "w") as f:
            f.write(make_log(tasks))
        r = verify(lp, evidence)
        check("clean log passes", r["issues"] == [])
        check("warmup is first launch", r["launches"] == 25)

        # missing warmup
        with open(lp, "w") as f:
            f.write(make_log(tasks, warmup=None))
        check("missing warmup flagged",
              any("task 0" in x or "first launch" in x for x in verify(lp, evidence)["issues"]))

        # duplicate launch: same 24 evidence tasks, but task 2 launched twice
        with open(lp, "w") as f:
            f.write(make_log(tasks[:3] + [tasks[2]] + tasks[3:]))
        check("duplicate launch flagged",
              any("duplicate" in x for x in verify(lp, evidence)["issues"]))

        # reordered
        swapped = tasks[:]
        swapped[0], swapped[1] = swapped[1], swapped[0]
        with open(lp, "w") as f:
            f.write(make_log(swapped))
        check("reordered tasks flagged",
              any("order mismatch" in x for x in verify(lp, evidence)["issues"]))

        # missing task in log
        with open(lp, "w") as f:
            f.write(make_log(tasks[1:]))
        check("missing task flagged",
              any("missing from log" in x for x in verify(lp, evidence)["issues"]))

        # evidence created disagrees with log
        with open(lp, "w") as f:
            f.write(make_log(tasks))
        ev_bad = [{"task": t, "created": [999], "restored": [13]} for t in tasks]
        check("created mismatch flagged",
              any("created" in x for x in verify(lp, ev_bad)["issues"]))

        # evidence restored disagrees with log
        ev_bad2 = [{"task": t, "created": [13], "restored": [999]} for t in tasks]
        check("restored mismatch flagged",
              any("restored" in x for x in verify(lp, ev_bad2)["issues"]))

        # wrong evidence count
        check("wrong evidence count fails closed",
              raises(lambda: verify(lp, evidence[:10])))

        ev_empty = [{"task": t, "created": [], "restored": []} for t in tasks]
        check("blanked created/restored lists flagged",
              any("evidence created [] != log" in x
                  for x in verify(lp, ev_empty)["issues"]))

        # missing fields must fail closed, not default to []
        ev_missing = [{k: v for k, v in e.items()
                       if k not in ("created", "restored")} for e in evidence]
        check("missing created/restored fields fail closed",
              raises(lambda: verify(lp, ev_missing)))

        # non-list / non-int fields must fail closed
        ev_wrongtype = [dict(e) for e in evidence]
        ev_wrongtype[0]["created"] = 13
        check("non-list created fails closed",
              raises(lambda: verify(lp, ev_wrongtype)))
        ev_wrongint = [dict(e) for e in evidence]
        ev_wrongint[0]["created"] = ["13"]
        check("non-int created entry fails closed",
              raises(lambda: verify(lp, ev_wrongint)))

        # checkpoint event carrying a task ID that is not the active launch
        with open(lp, "w") as f:
            f.write(make_log(tasks) +
                    "0.9.9.9 I slot create_check: id  0 | task 999 | "
                    "created context checkpoint 1 of 2 (pos_min = 1, pos_max = 1, n_tokens = 13, size = 1 MiB)\n")
        check("event with mismatched task ID flagged",
              any("active launch" in x for x in verify(lp, evidence)["issues"]))

        # orphaned event before any launch
        with open(lp, "w") as f:
            f.write("0.0.1.1 W slot update_slots: id  0 | task 7 | "
                    "restored context checkpoint (pos_min = 1, pos_max = 1, "
                    "n_tokens = 13, n_past = 13, size = 1 MiB)\n" + make_log(tasks))
        check("orphaned checkpoint before any launch flagged",
              any("before any launch" in x for x in verify(lp, evidence)["issues"]))

        for field, old, new in (("task ID", "task 10 | processing", "task 10x | processing"),
                                ("token count", "n_tokens = 13,", "n_tokens = 13x,")):
            with open(lp, "w") as f:
                f.write(make_log(tasks).replace(old, new, 1))
            check(f"malformed {field} flagged", bool(verify(lp, evidence)["issues"]))

        # malformed checkpoint line
        with open(lp, "w") as f:
            f.write(make_log(tasks) +
                    "0.9.9.9 W slot update_slots: id  0 | task 10 | "
                    "restored context checkpoint (broken)\n")
        check("malformed checkpoint line flagged",
              any("malformed checkpoint line" in x for x in verify(lp, evidence)["issues"]))

    print("SELFTEST " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log")
    ap.add_argument("--evidence")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return _selftest()
    if not args.log or not args.evidence:
        ap.error("--log and --evidence are required")
    try:
        with open(args.evidence) as stream:
            ev = [json.loads(line) for line in stream if line.strip()]
        res = verify(args.log, ev)
    except (FailClosed, OSError, ValueError) as exc:
        print(f"FAIL-CLOSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(res, indent=1))
    return 0 if not res["issues"] else 1


if __name__ == "__main__":
    sys.exit(main())
