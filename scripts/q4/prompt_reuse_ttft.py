#!/usr/bin/env python3
"""Offline scorer for the prefix-reuse TTFT trial (prefix_screen.py).

Workload-specific. Reads one prefix_screen JSONL file and checks the
A1 B1 B2 A2 ordered arms, 3 turns each = 12 ordered rows.

What prefix_screen.py emits (verified from source):
  arm ("A1"/"B1"/"B2"/"A2"), index (0..2), time, reuse (the request flag only),
  prompt_sha256, text_sha256, answer (raw text), match (whitespace-stripped
  answer equality), ttft_ms (client-side first visible content), timings,
  finish, done.
  LOOKUPS = (17, 34, 34); PREFIX is a 48-item table.

Rules:
  - 12 ordered rows in arm order A1,B1,B2,A2 x index 0,1,2.
  - expected answers 1629 / 2258 / 2258 per arm (1000+key*37).
  - match strips whitespace, so compare raw text_sha256 separately for exact
    visible parity.
  - reuse records the request flag only -- it is NOT evidence of a cache hit.
  - cache_n must be 0 for every A opener and every B opener (index 0).
  - B index 1 is a partial reuse: tail changed, prefix shared.
  - B index 2 is an exact repeat: ideal cache_n = P-1, prompt_n = 1
    (server-context.cpp:4907-4915 decrements n_past on full match).
  - Report changed-tail (B index 1) and exact-repeat (B index 2) first-content
    TTFT separately against the cold baseline at the same index.

FAILS CLOSED: empty file, missing field, missing cache_n, wrong arm order,
wrong row count, wrong prompt hash, or absent hash is an error.

No GPU, no network, no service change.

Usage:
    python3 prompt_reuse_ttft.py --results prefix.jsonl
    python3 prompt_reuse_ttft.py --selftest
"""
import argparse
import hashlib
import json
import sys

ARMS = ("A1", "B1", "B2", "A2")
TURNS = 3
EXPECTED_ANSWERS = (1629, 2258, 2258)


class Config:
    """Fixture parameters; defaults are the 3-turn prefix fixture.

    The CLI validates the original three-turn fixture only.
    """
    def __init__(self, arms=ARMS, turns=TURNS, answers=EXPECTED_ANSWERS):
        self.arms = tuple(arms)
        self.turns = int(turns)
        self.answers = tuple(answers)
        if len(self.answers) != self.turns:
            raise FailClosed(
                f"config: {len(self.answers)} answers for {self.turns} turns")


DEFAULT_CONFIG = Config()
# 48-item table + "Item NN =" tail; exact prefix length is measured from the
# run, so we do not hardcode P. P-1 is computed from the observed cold prompt.
REQUIRED_ROW = ("arm", "index", "prompt_sha256", "text_sha256",
                "ttft_ms", "answer", "match")


class FailClosed(Exception):
    """Raised when a required field is absent or the run is unusable."""


def load_rows(path):
    rows = []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise FailClosed(f"{path}:{lineno}: bad JSON: {exc}")
            if "cases" in obj and "decode_tps" in obj and "wall_tps" in obj:
                continue
            rows.append(obj)
    if not rows:
        raise FailClosed(f"{path}: empty run (no result rows)")
    return rows


def load_boundaries(path):
    """Load per-request PSI boundaries: [monotonic, [mem_total_us, io_total_us]].

    Two boundaries bracket each request (start, end). Returns a list of
    (start, end) pairs. Missing or unpaired boundaries raise FailClosed.
    """
    pairs = []
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip()]
    if len(lines) % 2:
        raise FailClosed(f"{path}: odd number of boundaries ({len(lines)})")
    for i in range(0, len(lines), 2):
        a = json.loads(lines[i])
        b = json.loads(lines[i + 1])
        if b[0] < a[0]:
            raise FailClosed(
                f"{path}: decreasing monotonic boundary {a[0]} -> {b[0]}")
        pairs.append((a, b))
    return pairs


def bracket_pressure(pairs):
    """Per-request PSI some% over the bracketing interval.

    percent = (delta total microseconds / 1e4) / delta monotonic seconds.
    Matches measure.py: (y-x)/1e4/dt. Rejects decreasing counters.
    """
    out = []
    for a, b in pairs:
        dt = b[0] - a[0]
        if dt <= 0:
            raise FailClosed(f"non-positive bracket interval {dt}")
        for x, y in zip(a[1], b[1]):
            if y < x:
                raise FailClosed(
                    f"decreasing PSI counter {x} -> {y} in bracket")
        mem = round((b[1][0] - a[1][0]) / 1e4 / dt, 4)
        io = round((b[1][1] - a[1][1]) / 1e4 / dt, 4)
        out.append({"start": a[0], "end": b[0], "dt_s": round(dt, 3),
                    "memory_some_pct": mem, "io_some_pct": io})
    return out


def require(obj, key, where):
    if not isinstance(obj, dict) or key not in obj or obj[key] is None:
        raise FailClosed(f"{where}: missing required field {key!r}")
    return obj[key]


def score(rows, cfg=None):
    """Validate the ordered run and return a scored table."""
    cfg = cfg or DEFAULT_CONFIG
    if len(rows) != len(cfg.arms) * cfg.turns:
        raise FailClosed(
            f"expected {len(cfg.arms) * cfg.turns} rows "
            f"({len(cfg.arms)} arms x {cfg.turns} turns), got {len(rows)}")
    out = []
    for i, r in enumerate(rows):
        where = f"row {i + 1}"
        arm = require(r, "arm", where)
        idx = require(r, "index", where)
        exp_arm = cfg.arms[i // cfg.turns]
        exp_idx = i % cfg.turns
        if arm != exp_arm:
            raise FailClosed(
                f"{where}: arm {arm!r}, expected {exp_arm!r} "
                f"(order {','.join(cfg.arms)})")
        if idx != exp_idx:
            raise FailClosed(
                f"{where}: index {idx}, expected {exp_idx}")
        t = r.get("timings")
        if not isinstance(t, dict):
            raise FailClosed(f"{where}: missing timings")
        sha = require(r, "text_sha256", where)
        psha = require(r, "prompt_sha256", where)
        ttft = require(r, "ttft_ms", where)
        ans = require(r, "answer", where)
        match = require(r, "match", where)
        cache_n = require(t, "cache_n", where + " timings")
        prompt_n = require(t, "prompt_n", where + " timings")
        pred = require(t, "predicted_n", where + " timings")
        done = require(r, "done", where)
        finish = require(r, "finish", where)
        out.append({
            "row": i + 1, "arm": arm, "index": idx,
            "cache_n": cache_n, "prompt_n": prompt_n,
            "predicted_n": pred, "ttft_ms": ttft,
            "text_sha256": sha, "prompt_sha256": psha,
            "answer": ans, "match": match,
            "done": done, "finish": finish,
            "reuse_flag": r.get("reuse"),
        })
    return out


def check_answers(scored, cfg=None):
    """Answers must match the fixture table per turn and match must be True."""
    cfg = cfg or DEFAULT_CONFIG
    issues = []
    for r in scored:
        if r["match"] is not True:
            issues.append(f"row {r['row']} ({r['arm']} idx {r['index']}): match is not True")
        want = cfg.answers[r["index"]]
        got = str(r["answer"]).strip()
        if got != str(want):
            issues.append(
                f"row {r['row']} ({r['arm']} idx {r['index']}): answer {got!r}, expected {want}")
    return issues


def check_reuse(scored):
    """Opener cache_n must be 0; B idx 1 partial; B idx 2 exact repeat P-1."""
    issues = []
    # Index-matched cold control: use A1/A2 at the SAME index and prompt hash
    # for P and TTFT, because the opener asks for item 17 and follow-ups for
    # item 34.
    openers = [r for r in scored if r["index"] == 0]
    for r in openers:
        if r["cache_n"] != 0:
            issues.append(
                f"row {r['row']} ({r['arm']} opener): cache_n={r['cache_n']}, expected 0")
    # A arms never request reuse -> cache_n must be 0 on every turn
    for r in scored:
        if r["arm"].startswith("A") and r["cache_n"] != 0:
            issues.append(
                f"row {r['row']} ({r['arm']} idx {r['index']}): cache_n={r['cache_n']}, expected 0")
    # B idx 1: partial reuse -> cache_n > 0 but not the full prompt
    b1 = [r for r in scored if r["arm"].startswith("B") and r["index"] == 1]
    for r in b1:
        if r["cache_n"] == 0:
            issues.append(
                f"row {r['row']} ({r['arm']} idx 1): cache_n=0, expected partial reuse")
    # B idx 2: exact repeat. A partial restore (cache_n > 0, cache_n < P-1)
    # is a VALID partial reuse, not a failure. Only cache_n == 0
    # is a failure. Ideal is P-1 / prompt_n 1; report the gap separately.
    b2 = [r for r in scored if r["arm"].startswith("B") and r["index"] == 2]
    for r in b2:
        ref = [a for a in scored
               if a["arm"].startswith("A") and a["index"] == 2
               and a["prompt_sha256"] == r["prompt_sha256"]]
        if not ref:
            issues.append(
                f"row {r['row']} ({r['arm']} idx 2): no A-arm control at same "
                f"index and prompt hash")
            continue
        P = ref[0]["prompt_n"]
        if r["cache_n"] == 0:
            issues.append(
                f"row {r['row']} ({r['arm']} idx 2): cache_n=0, reuse did not happen")
        # cache_n + prompt_n must equal P for the matched turn
        if r["cache_n"] + r["prompt_n"] != P:
            issues.append(
                f"row {r['row']} ({r['arm']} idx 2): cache_n+prompt_n="
                f"{r['cache_n'] + r['prompt_n']}, expected P={P}")
        # partial vs ideal is reported, not treated as failure
    # B idx 1: partial reuse must also sum to P
    for r in b1:
        ref = [a for a in scored
               if a["arm"].startswith("A") and a["index"] == 1
               and a["prompt_sha256"] == r["prompt_sha256"]]
        if ref:
            P1 = ref[0]["prompt_n"]
            if r["cache_n"] + r["prompt_n"] != P1:
                issues.append(
                    f"row {r['row']} ({r['arm']} idx 1): cache_n+prompt_n="
                    f"{r['cache_n'] + r['prompt_n']}, expected P={P1}")
    return issues


def check_visible_parity(scored):
    """Raw text_sha256 parity across arms for the same index (match strips ws).

    Also recomputes SHA256(answer UTF-8) per row so a stale/identical hash
    cannot hide a raw whitespace difference.
    """
    issues = []
    for r in scored:
        recomputed = hashlib.sha256(str(r["answer"]).encode("utf-8")).hexdigest()
        if recomputed != r["text_sha256"]:
            issues.append(
                f"row {r['row']} ({r['arm']} idx {r['index']}): "
                f"text_sha256 does not match SHA256(answer): "
                f"recorded {r['text_sha256']} vs recomputed {recomputed}")
    turns = max((r["index"] for r in scored), default=-1) + 1
    for idx in range(turns):
        by_arm = {r["arm"]: r["text_sha256"] for r in scored if r["index"] == idx}
        vals = set(by_arm.values())
        if len(vals) != 1:
            issues.append(
                f"index {idx}: raw text_sha256 differs across arms: {by_arm}")
    return issues


def check_termination_and_flags(scored):
    """Require done=true, finish=stop, and the intended reuse flags."""
    issues = []
    for r in scored:
        if r["done"] is not True:
            issues.append(
                f"row {r['row']} ({r['arm']} idx {r['index']}): done is not true")
        if r["finish"] != "stop":
            issues.append(
                f"row {r['row']} ({r['arm']} idx {r['index']}): finish={r['finish']!r}, expected 'stop'")
        want_reuse = r["arm"].startswith("B") and r["index"] > 0
        if r["reuse_flag"] is not want_reuse:
            issues.append(
                f"row {r['row']} ({r['arm']} idx {r['index']}): reuse flag {r['reuse_flag']!r}, expected {want_reuse}")
    return issues


def reuse_classification(scored):
    """Classify each B turn as none / partial / ideal (P-1, prompt_n 1)."""
    out = []
    for r in scored:
        if not r["arm"].startswith("B"):
            continue
        idx = r["index"]
        if idx == 0:
            out.append({"row": r["row"], "arm": r["arm"], "index": 0,
                        "cache_n": r["cache_n"], "kind": "opener"})
            continue
        ref = [a for a in scored
               if a["arm"].startswith("A") and a["index"] == idx
               and a["prompt_sha256"] == r["prompt_sha256"]]
        P = ref[0]["prompt_n"] if ref else None
        if r["cache_n"] == 0:
            kind = "none"
        elif P is not None and r["cache_n"] == P - 1 and r["prompt_n"] == 1:
            kind = "ideal_P-1"
        else:
            kind = "partial_restore"
        out.append({"row": r["row"], "arm": r["arm"], "index": idx,
                    "cache_n": r["cache_n"], "prompt_n": r["prompt_n"],
                    "P": P, "kind": kind})
    return out


def ttft_summary(scored):
    """Report TTFT by arm and index, with paired A controls for each B turn.

    The cold openers are the A-arm index-0 rows only (A1, A2) -- B1/B2 index 0
    are also uncached but are the reuse arms' own openers, not the cold
    baseline. Paired A1/A2 controls at index 1 and index 2
    (item 34) are reported next to the B turns.
    """
    def first(arm, idx):
        for r in scored:
            if r["arm"] == arm and r["index"] == idx:
                return r["ttft_ms"]
        return None

    return {
        "cold_openers_ttft_ms": {"A1": first("A1", 0), "A2": first("A2", 0)},
        "changed_tail_ttft_ms": {"B1": first("B1", 1), "B2": first("B2", 1)},
        "changed_tail_controls_ttft_ms": {"A1": first("A1", 1), "A2": first("A2", 1)},
        "exact_repeat_ttft_ms": {"B1": first("B1", 2), "B2": first("B2", 2)},
        "exact_repeat_controls_ttft_ms": {"A1": first("A1", 2), "A2": first("A2", 2)},
    }


def run_scoring(rows, cfg=None, boundaries=None):
    cfg = cfg or DEFAULT_CONFIG
    scored = score(rows, cfg)
    issues = []
    issues += check_answers(scored, cfg)
    issues += check_reuse(scored)
    issues += check_visible_parity(scored)
    issues += check_termination_and_flags(scored)
    out = {"scored": scored, "reuse": reuse_classification(scored),
           "ttft": ttft_summary(scored), "issues": issues}
    if boundaries is not None:
        bp = bracket_pressure(load_boundaries(boundaries))
        if len(bp) != len(scored):
            raise FailClosed(
                f"boundaries: {len(bp)} request brackets for {len(scored)} rows")
        out["pressure"] = [
            {"row": r["row"], "arm": r["arm"], "index": r["index"],
             **p} for r, p in zip(scored, bp)]
    return out


def _selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        print(("PASS  " if cond else "FAIL  ") + name)
        ok = ok and cond

    P = 400  # synthetic prefix length

    def row(arm, idx, cache_n, prompt_n, ttft, ans, sha, psha="px", match=True,
            pred=16):
        return {"arm": arm, "index": idx, "time": 1.0, "reuse": arm.startswith("B") and idx > 0,
                "prompt_sha256": psha, "text_sha256": sha, "answer": str(ans),
                "match": match, "ttft_ms": ttft, "finish": "stop", "done": True,
                "timings": {"cache_n": cache_n, "prompt_n": prompt_n,
                            "predicted_n": pred, "predicted_ms": 10.0,
                            "prompt_ms": 5.0}}

    def sha_of(text):
        return hashlib.sha256(str(text).encode("utf-8")).hexdigest()

    # Index-matched prompt hashes: opener asks item 17, follow-ups item 34, so
    # the prompt_sha256 differs per index. P per index is 400/401/402.
    P_BY_IDX = {0: 400, 1: 401, 2: 402}
    PSHA = {0: "p-item17", 1: "p-item34-tail", 2: "p-item34-repeat"}

    def make_run(b2_cache=None, b1_cache=None, a_cache=0, bad_answer=None,
                 bad_sha=None, order=None):
        rows = []
        for arm in (order or ARMS):
            for idx in range(TURNS):
                ans = EXPECTED_ANSWERS[idx]
                if bad_answer is not None and arm == "B1" and idx == 1:
                    ans = bad_answer
                sha = sha_of(ans)
                if bad_sha is not None and arm == "B1" and idx == 1:
                    sha = bad_sha
                Pi = P_BY_IDX[idx]
                if arm.startswith("A"):
                    rows.append(row(arm, idx, a_cache, Pi, 900.0, ans, sha,
                                    psha=PSHA[idx]))
                elif idx == 0:
                    rows.append(row(arm, idx, 0, Pi, 900.0, ans, sha,
                                    psha=PSHA[idx]))
                elif idx == 1:
                    cn = 300 if b1_cache is None else b1_cache
                    rows.append(row(arm, idx, cn, Pi - cn, 200.0, ans, sha,
                                    psha=PSHA[idx]))
                else:
                    cn = (Pi - 1) if b2_cache is None else b2_cache
                    # prompt_n is whatever was processed: 1 for ideal P-1,
                    # the remainder for a partial restore.
                    rows.append(row(arm, idx, cn, Pi - cn, 10.0, ans, sha,
                                    psha=PSHA[idx]))
        return rows

    good = make_run()
    res = run_scoring(good)
    check("12 rows scored", len(res["scored"]) == 12)
    check("clean run has no issues", res["issues"] == [])
    check("cold opener cache_n 0", res["scored"][0]["cache_n"] == 0)
    check("B1 idx1 partial reuse", res["scored"][4]["cache_n"] == 300)
    check("B1 idx2 P-1 exact repeat", res["scored"][5]["cache_n"] == 402 - 1)
    check("B idx2 prompt_n 1", res["scored"][5]["prompt_n"] == 1)
    check("ttft separates changed tail", res["ttft"]["changed_tail_ttft_ms"]["B1"] == 200.0)
    check("ttft separates exact repeat", res["ttft"]["exact_repeat_ttft_ms"]["B1"] == 10.0)

    def raises(fn):
        try:
            fn()
            return False
        except FailClosed:
            return True

    check("wrong row count fails closed",
          raises(lambda: run_scoring(good[:11])))
    check("wrong arm order fails closed",
          raises(lambda: run_scoring(make_run(order=("A1", "B2", "B1", "A2")))))
    check("empty run fails closed", raises(lambda: run_scoring([])))
    bad = make_run(bad_answer=9999)
    res_bad = run_scoring(bad)
    check("wrong answer flagged",
          any("answer" in x for x in res_bad["issues"]))
    badsha = make_run(bad_sha="DIFF")
    res_sha = run_scoring(badsha)
    check("raw text_sha256 divergence flagged",
          any("text_sha256 differs" in x for x in res_sha["issues"]))
    b2part = make_run(b2_cache=442)
    res_b2 = run_scoring(b2part)
    check("B idx2 partial restore is not a failure", res_b2["issues"] == [])
    kinds = {r["arm"]: r["kind"] for r in res_b2["reuse"] if r["index"] == 2}
    check("partial restore classified as partial_restore",
          kinds.get("B1") == "partial_restore")
    b2ideal = make_run(b2_cache=401)   # idx2 P=402 -> P-1
    res_ideal = run_scoring(b2ideal)
    k2 = {r["arm"]: r["kind"] for r in res_ideal["reuse"] if r["index"] == 2}
    check("ideal P-1 classified as ideal_P-1", k2.get("B1") == "ideal_P-1")
    acache = make_run(a_cache=5)
    res_a = run_scoring(acache)
    check("A arm non-zero cache_n flagged",
          any("expected 0" in x for x in res_a["issues"]))

    # --- stale hash hiding a whitespace difference
    stale = make_run()
    stale[4]["text_sha256"] = sha_of(EXPECTED_ANSWERS[1])  # same hash, raw answer differs
    stale[4]["answer"] = " 2258 "   # whitespace differs; match strips it
    res_stale = run_scoring(stale)
    check("recomputed SHA256 catches stale hash vs raw answer",
          any("does not match SHA256(answer)" in x for x in res_stale["issues"]))

    # --- done / finish / reuse flags
    nodone = make_run()
    nodone[0]["done"] = False
    check("done=false flagged",
          any("done is not true" in x for x in run_scoring(nodone)["issues"]))
    badfin = make_run()
    badfin[0]["finish"] = "length"
    check("finish != stop flagged",
          any("expected 'stop'" in x for x in run_scoring(badfin)["issues"]))
    badreuse = make_run()
    badreuse[0]["reuse"] = True
    check("wrong reuse flag flagged",
          any("reuse flag" in x for x in run_scoring(badreuse)["issues"]))

    # --- cold_openers_ttft_ms must not include B arms
    check("cold openers label excludes B arms",
          set(res["ttft"]["cold_openers_ttft_ms"].keys()) == {"A1", "A2"})
    check("changed-tail paired A controls present",
          set(res["ttft"]["changed_tail_controls_ttft_ms"].keys()) == {"A1", "A2"})
    check("exact-repeat paired A controls present",
          set(res["ttft"]["exact_repeat_controls_ttft_ms"].keys()) == {"A1", "A2"})

    # --- parameterised config (diverse-length fixture): 4 arms x 4 turns
    cfg = Config(arms=("A1", "B1", "B2", "A2"), turns=4,
                 answers=(1629, 2258, 2258, 2258))
    big = []
    for arm in cfg.arms:
        for idx in range(cfg.turns):
            ans = cfg.answers[idx]
            cn = 0 if (arm.startswith("A") or idx == 0) else 442
            pn = 570 if cn == 0 else 128
            big.append({"arm": arm, "index": idx, "time": 1.0,
                        "reuse": arm.startswith("B") and idx > 0,
                        "prompt_sha256": f"p{idx}", "text_sha256": sha_of(ans),
                        "answer": str(ans), "match": True, "ttft_ms": 900.0,
                        "finish": "stop", "done": True,
                        "timings": {"cache_n": cn, "prompt_n": pn,
                                    "predicted_n": 5, "predicted_ms": 10.0,
                                    "prompt_ms": 5.0}})
    res_big = run_scoring(big, cfg)
    check("16-row config accepted", len(res_big["scored"]) == 16)
    check("16-row config has no issues", res_big["issues"] == [])
    check("default config rejects 16 rows",
          raises(lambda: run_scoring(big)))

    # --- bracket PSI (prefix3): per-request interval deltas
    import tempfile, os
    with tempfile.TemporaryDirectory() as td:
        bpath = os.path.join(td, "boundaries")
        with open(bpath, "w") as f:
            f.write(json.dumps([100.0, [1000000, 2000000]]) + "\n")
            f.write(json.dumps([101.0, [1050000, 2080000]]) + "\n")
        prs = load_boundaries(bpath)
        check("one bracket pair loaded", len(prs) == 1)
        bp = bracket_pressure(prs)[0]
        check("memory PSI percent = delta_us/1e4/dt",
              bp["memory_some_pct"] == 5.0)
        check("io PSI percent = delta_us/1e4/dt", bp["io_some_pct"] == 8.0)
        # odd boundaries fail closed
        with open(bpath, "a") as f:
            f.write(json.dumps([102.0, [1100000, 2100000]]) + "\n")
        check("odd boundary count fails closed",
              raises(lambda: load_boundaries(bpath)))
        # decreasing counter fails closed
        with open(bpath, "w") as f:
            f.write(json.dumps([100.0, [1000000, 2000000]]) + "\n")
            f.write(json.dumps([101.0, [900000, 2000000]]) + "\n")
        check("decreasing PSI counter fails closed",
              raises(lambda: bracket_pressure(load_boundaries(bpath))))

    # --- index-matched P: B idx2 uses A idx2 P (402), not opener P (400)
    wrongP = make_run(b2_cache=399)   # opener P-1=399, idx2 P=402
    res_wp = run_scoring(wrongP)
    k3 = {r["arm"]: r["kind"] for r in res_wp["reuse"] if r["index"] == 2}
    check("B idx2 uses index-matched P (A idx2=402): 399 is partial, not ideal",
          k3.get("B1") == "partial_restore")

    # missing cache_n fails closed (no default 0)
    no_cache = make_run()
    del no_cache[0]["timings"]["cache_n"]
    check("missing cache_n fails closed",
          raises(lambda: run_scoring(no_cache)))

    # summary line excluded
    import tempfile, os
    with tempfile.TemporaryDirectory() as td:
        pth = os.path.join(td, "p.jsonl")
        with open(pth, "w") as f:
            for r in good:
                f.write(json.dumps(r) + "\n")
            f.write(json.dumps({"cases": 12, "decode_tps": 40.0,
                                "wall_tps": 37.0}) + "\n")
        rows = load_rows(pth)
        check("summary line excluded", len(rows) == 12)

    print("SELFTEST " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", help="prefix_screen JSONL output")
    ap.add_argument("--boundaries", help="optional per-request PSI boundary file")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return _selftest()
    if not args.results:
        ap.error("--results is required")
    try:
        from prefix_screen import validate
        rows = load_rows(args.results)
        res = run_scoring(rows, boundaries=args.boundaries)
        validate(rows)
        if args.boundaries is None and any("start_s" in row for row in rows):
            pairs = [([r["start_s"], [0, 0]],
                      [r["end_s"], [r["memory_some_us"], r["io_some_us"]]]) for r in rows]
            res["pressure"] = bracket_pressure(pairs)
    except (FailClosed, ValueError, TypeError, KeyError, IndexError) as exc:
        print(f"FAIL-CLOSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(res, indent=2))
    return 0 if not res["issues"] else 1


if __name__ == "__main__":
    sys.exit(main())
