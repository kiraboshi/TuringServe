#!/usr/bin/env python3
"""Offline verifier for an opener run: task IDs, resets and checkpoints.

Uses the same launch and checkpoint parser as verify_task_log.py.

Schema: 3 sizes x 2 opener settings x 5 rows = 30 evidence rows.
  - index -1 is an uncached reset before each four-turn sequence
  - indices 0..3 are the sequence: opener, changed key, exact repeat, unrelated
  - opener=True means caching is on from the start; opener=False means the
    opener is uncached (cache_prompt=false) and only the follow-ups reuse
  - the opener order is reversed for size 48

Checks are structural only. Observed restore counts (13, 90, 442, 794) are NOT
hardcoded: they are compared against the log's own created/restored lists.
The 31-launch count (warmup + 30) is checked.

Usage:
    python3 verify_opener_log.py --log <path>/log --evidence <path>/evidence
    python3 verify_opener_log.py --selftest
"""
import argparse
import json
import sys

from verify_task_log import FailClosed, verify as verify_tasks

SIZES = (16, 48, 80)
SEQ_INDICES = (-1, 0, 1, 2, 3)
EXPECTED_ROWS = len(SIZES) * 2 * len(SEQ_INDICES)   # 30


def opener_order(size):
    """Opener setting order for a size (reversed for 48)."""
    return (True, False) if size == 48 else (False, True)


def expected_sequence(reverse=False):
    """The 30 (size, opener, index) tuples in expected row order."""
    out = []
    for size in SIZES:
        for enabled in opener_order(size):
            for idx in SEQ_INDICES:
                out.append((size, enabled != reverse, idx))
    return out


def verify(log_path, evidence_rows, reverse=False):
    report = verify_tasks(log_path, evidence_rows, expected_tasks=EXPECTED_ROWS)
    issues = report["issues"]
    resets = 0
    for i, (row, expected) in enumerate(zip(evidence_rows, expected_sequence(reverse)), 1):
        size, enabled, index = expected
        actual = (row.get("size"), row.get("opener"), row.get("index"))
        if tuple(map(type, actual)) != (int, bool, int) or actual != expected:
            issues.append(f"row {i}: (size, opener, index) = {actual}, expected {expected}")
        reuse = index > 0 or (index == 0 and enabled)
        if row.get("reuse") is not reuse:
            issues.append(f"row {i}: expected reuse={reuse}")
        timings = row.get("timings")
        count = timings.get("cache_n") if isinstance(timings, dict) else None
        if type(count) is not int or count < 0:
            raise FailClosed(f"row {i}: invalid cache_n")
        if not reuse and count:
            issues.append(f"row {i}: uncached request reports {count} cached tokens")
        if row["restored"] != ([count] if count else []):
            issues.append(f"row {i}: restored checkpoints disagree with cache_n")
        resets += row.get("index") == -1
    report["resets"] = resets
    return report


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

    def build(tasks=None):
        """Synthetic opener log + evidence with no observed-count assumptions."""
        seq = expected_sequence()
        tasks = tasks or [str(10 + i) for i in range(EXPECTED_ROWS)]
        lines = ["0.1.0.0 I slot launch_slot_: id  0 | task 0 | processing task",
                 "0.1.0.1 I slot create_check: id  0 | task 0 | created context checkpoint 1 of 2 (pos_min = 1, pos_max = 1, n_tokens = 7, size = 1 MiB)"]
        ev = []
        for (size, enabled, idx), t in zip(seq, tasks):
            lines.append(f"0.2.0.0 I slot launch_slot_: id  0 | task {t} | processing task")
            cn = 5 if idx > 0 else 0
            created_list = [5] if cn else [7]
            restored_list = [5] if cn else []
            lines.append(
                f"0.2.0.1 I slot create_check: id  0 | task {t} | created context "
                f"checkpoint 1 of 2 (pos_min = 1, pos_max = 1, n_tokens = {created_list[0]}, size = 1 MiB)")
            if restored_list:
                lines.append(
                    f"0.2.0.2 W slot update_slots: id  0 | task {t} | restored context "
                    f"checkpoint (pos_min = 1, pos_max = 1, n_tokens = {restored_list[0]}, "
                    f"n_past = {restored_list[0]}, size = 1 MiB)")
            ev.append({"size": size, "opener": enabled, "index": idx, "task": t,
                       "reuse": idx > 0 or (idx == 0 and enabled),
                       "created": created_list, "restored": restored_list,
                       "timings": {"cache_n": cn}})
        return "\n".join(lines) + "\n", ev

    import tempfile, os
    with tempfile.TemporaryDirectory() as td:
        lp = os.path.join(td, "log")
        log_text, ev = build()
        with open(lp, "w") as f:
            f.write(log_text)
        r = verify(lp, ev)
        check("clean opener log passes", r["issues"] == [])
        check("31 launches counted", r["launches"] == 31)
        check("six resets counted", r["resets"] == 6)

        # missing reset row
        ev_noreset = [e for e in ev if e["index"] != -1]
        check("omitted reset row fails closed", raises(lambda: verify(lp, ev_noreset)))
        # wrong schema: swap opener flags
        ev_swapped = [dict(e) for e in ev]
        ev_swapped[0]["opener"] = not ev_swapped[0]["opener"]
        check("wrong opener flag flagged",
              any("(size, opener, index)" in x for x in verify(lp, ev_swapped)["issues"]))
        # wrong row count
        check("short evidence fails closed", raises(lambda: verify(lp, ev[:20])))
        # reset that restored tokens
        ev_res = [dict(e) for e in ev]
        for e in ev_res:
            if e["index"] == -1:
                e["restored"] = [5]
                break
        check("reset restoring tokens flagged",
              any("restored" in x for x in verify(lp, ev_res)["issues"]))
        # blanked lists must not pass silently
        ev_blank = [dict(e, created=[], restored=[]) for e in ev]
        check("blanked lists flagged",
              any("evidence created []" in x or "evidence restored" in x
                  for x in verify(lp, ev_blank)["issues"]))
        # missing fields fail closed
        ev_miss = [{k: v for k, v in e.items() if k not in ("created", "restored")}
                   for e in ev]
        check("missing fields fail closed", raises(lambda: verify(lp, ev_miss)))
        for name, pos, changes in [
            ("absent opener", 0, {"opener": None}),
            ("string opener", 5, {"opener": "false"}),
            ("reset requesting reuse", 0, {"reuse": True}),
            ("wrong cached count", 2, {"timings": {"cache_n": 6}}),
        ]:
            bad = ev.copy()
            bad[pos] = dict(bad[pos], **changes)
            check(name, bool(verify(lp, bad)["issues"]))
        check("missing timings", raises(lambda: verify(lp, [dict(ev[0], timings={})] + ev[1:])))
        # numeric suffix must not pass
        with open(lp, "w") as f:
            f.write(log_text + "0.9.9.9 I slot create_check: id  0 | task 10 | "
                    "created context checkpoint 1 of 2 (pos_min = 1, pos_max = 1, "
                    "n_tokens = 13x, size = 1 MiB)\n")
        check("n_tokens = 13x rejected",
              any("malformed checkpoint line" in x for x in verify(lp, ev)["issues"]))

    print("SELFTEST " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log")
    ap.add_argument("--evidence")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--reverse", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return _selftest()
    if not args.log or not args.evidence:
        ap.error("--log and --evidence are required")
    try:
        with open(args.evidence) as stream:
            ev = [json.loads(line) for line in stream if line.strip()]
        res = verify(args.log, ev, args.reverse)
    except (FailClosed, ValueError, OSError) as exc:
        print(f"FAIL-CLOSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(res, indent=1))
    return 0 if not res["issues"] else 1


if __name__ == "__main__":
    sys.exit(main())
