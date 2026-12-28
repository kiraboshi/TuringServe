"""Review repeat_decode results (raw directory or published JSONL).

Adapted from the fleet scorer and regression cases by fireworks-deepseek.
Positions describe one run. A monotonic sequence alone cannot establish drift.
"""
import argparse
import json
import math
import sys
from pathlib import Path

from cold_screen import EXPECTED, PROMPTS, digest

PINNED_REFERENCE = dict(prompt_sha256=digest(PROMPTS[0]), text_sha256=EXPECTED[0],
                        predicted_n=384, prompt_n=56, cache_n=0, finish="length",
                        measured_rows=4)


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def review(run_dir):
    portable = run_dir.is_file()
    rows = load_jsonl(run_dir if portable else run_dir / "results")
    samples = [] if portable else load_jsonl(run_dir / "samples")
    issues, positions, excluded = [], [], []
    if [r.get("position") for r in rows] != list(range(5)):
        issues.append("expected warmup 0 then measured positions 1–4")
    previous_end = 0
    for i, row in enumerate(rows):
        t = row.get("timings") or {}
        n = 384 if i else 16
        if (row.get("prompt_sha256") != PINNED_REFERENCE["prompt_sha256"]
                or t.get("prompt_n") != 56 or t.get("cache_n") != 0
                or t.get("predicted_n") != n or row.get("done") is not True
                or row.get("finish") != "length"):
            issues.append(f"row {i}: fixture or completion mismatch")
        if i and (row.get("match") is not True or row.get("text_sha256") != EXPECTED[0]
                  or row.get("warmup")):
            issues.append(f"row {i}: reference mismatch")
        start, end, ms = row.get("start_s"), row.get("end_s"), t.get("predicted_ms")
        if not (all(map(number, (start, end, ms))) and previous_end <= start < end and ms > 0):
            issues.append(f"row {i}: invalid or overlapping timing")
            continue
        duration = end - start
        previous_end = end
        counters = [row.get(f"{resource}_{kind}_us")
                    for resource in ("memory", "io") for kind in ("some", "full")]
        if any(type(v) is not int or v < 0 for v in counters):
            issues.append(f"row {i}: missing or invalid PSI counters")
            continue
        if not i:
            continue
        if portable:
            window = row.get("samples") or []
            if any(not number(s.get("offset_s")) or not 0 <= s["offset_s"] <= duration
                   for s in window):
                issues.append(f"row {i}: sample outside request")
                continue
            clocks = [s.get("sm_mhz") for s in window]
        else:
            wall = row.get("wall")
            if not number(wall):
                issues.append(f"row {i}: missing wall timestamp")
                continue
            window = [s for s in samples if wall <= s["wall"] <= wall + duration]
            clocks = [int(s["clocks"].split()[0]) for s in window]
        if not clocks or any(type(c) is not int or c <= 0 for c in clocks):
            issues.append(f"row {i}: missing clock evidence")
            continue
        mem, io = [v / 1e4 / duration for v in counters[::2]]
        over = mem > 1 or io > 2
        if over:
            excluded.append(i)
        positions.append(dict(position=i, ms_per_token=ms/n, window_s=duration,
                              psi_memory_delta_some_full=counters[:2],
                              psi_io_delta_some_full=counters[2:],
                              psi_memory_pct=mem, psi_io_pct=io, pressure_excluded=over,
                              n_samples=len(window), clock_mhz_min_max=(min(clocks), max(clocks)),
                              throttle=sorted({s["throttle"] for s in window})))
    trend = None
    if not issues and not excluded:
        rates = [p["ms_per_token"] for p in positions]
        changes = [b-a for a, b in zip(rates, rates[1:])]
        trend = dict(monotonic=min(changes) > 0 or max(changes) < 0,
                     total_change_ms_per_token=rates[-1]-rates[0])
    return dict(valid=not issues, issues=issues, positions=positions,
                reference=PINNED_REFERENCE, pressure_excluded_positions=excluded,
                trend=trend, format="portable-jsonl" if portable else "run-dir")


def selftest() -> int:
    import tempfile
    checks = []

    def check(name, cond):
        checks.append((name, bool(cond)))

    # A synthetic identical-prompt 4-request run using the pinned reference.
    ref = dict(PINNED_REFERENCE)
    origin = 1000.0
    rows, samples = [], []
    # initial 16-token warmup row (position 0)
    rows.append({
        "position": 0,
        "wall": 1000.0,
        "start_s": 0.0,
        "end_s": 0.6,
        "prompt_sha256": ref["prompt_sha256"],
        "text_sha256": "c" * 64,
        "match": None,
        "finish": "length",
        "done": True,
        "memory_some_us": 50,
        "memory_full_us": 40,
        "io_some_us": 60,
        "io_full_us": 50,
        "timings": {
            "prompt_n": 56, "predicted_n": 16,
            "predicted_ms": 600.0,
            "predicted_per_token_ms": 37.5,
            "cache_n": 0,
        },
    })
    samples.append({"wall": 1000.01, "clocks": "1710 MHz, 5500 MHz, 3, 16",
                    "throttle": 1360, "proc": {}})
    rates = [23.0, 24.0, 25.0, 26.0]  # drifting
    for i, rate in enumerate(rates):
        ms = rate * 384
        start_s = 1.0 + i * 40.0
        end_s = start_s + ms / 1000.0
        rows.append({
            "position": i + 1,
            "wall": origin + start_s,
            "start_s": start_s,
            "end_s": end_s,
            "prompt_sha256": ref["prompt_sha256"],
            "text_sha256": ref["text_sha256"],
            "match": True,
            "finish": "length",
            "done": True,
            "memory_some_us": 100 + i * 10,
            "memory_full_us": 90 + i * 10,
            "io_some_us": 200 + i * 10,
            "io_full_us": 190 + i * 10,
            "timings": {
                "prompt_n": 56, "predicted_n": 384,
                "predicted_ms": ms,
                "predicted_per_token_ms": rate,
                "cache_n": 0,
            },
        })
        for j, w in enumerate((origin + start_s + 0.01, origin + end_s - 0.01)):
            samples.append({
                "wall": w,
                "clocks": "1710 MHz, 5500 MHz, 3, 16",
                "throttle": 1360,
                "proc": {
                    "pressure/memory": (
                        "some avg10=0.50 avg60=0.10 avg300=0.00 total=100\n"
                        "full avg10=0.00 avg60=0.00 avg300=0.00 total=90"),
                    "pressure/io": (
                        "some avg10=0.40 avg60=0.10 avg300=0.00 total=200\n"
                        "full avg10=0.00 avg60=0.00 avg300=0.00 total=190"),
                },
            })

    def write(rd, rws):
        (rd / "results").write_text("\n".join(json.dumps(x) for x in rws) + "\n")
        (rd / "samples").write_text("\n".join(json.dumps(x) for x in samples) + "\n")

    with tempfile.TemporaryDirectory() as d:
        rd = Path(d)
        write(rd, rows)
        rep = review(rd)
        check("identical prompt run valid", rep["valid"])
        check("four positions", len(rep["positions"]) == 4)
        check("position rates preserved", [
            p["ms_per_token"] for p in rep["positions"]] == [23.0, 24.0, 25.0, 26.0])
        check("monotonic trend detected", rep["trend"]["monotonic"])
        check("total change", rep["trend"]["total_change_ms_per_token"] == 3)
        check("psi delta from embedded fields",
              tuple(rep["positions"][0]["psi_memory_delta_some_full"]) == (100, 90))

        # a wrong-but-consistent row marked match must NOT pass: pinned ref
        rows_bad = [dict(r) for r in rows]
        for r in rows_bad:
            r["text_sha256"] = "x" * 64
            r["match"] = True
        write(rd, rows_bad)
        rep = review(rd)
        check("self-consistent wrong answer rejected", not rep["valid"])

        # one wrong row rejected
        rows_bad2 = [dict(r) for r in rows]
        rows_bad2[1] = dict(rows_bad2[1], text_sha256="x" * 64)
        write(rd, rows_bad2)
        rep = review(rd)
        check("text mismatch rejected", not rep["valid"])

        # predicted_n mismatch rejected
        rows_bad3 = [dict(r) for r in rows]
        rows_bad3[2] = dict(rows_bad3[2],
                            timings=dict(rows_bad3[2]["timings"], predicted_n=300))
        write(rd, rows_bad3)
        rep = review(rd)
        check("predicted_n mismatch rejected", not rep["valid"])

        # fewer than four measured rows rejected (keep the warmup row)
        write(rd, [rows[0]] + rows[1:4])
        rep = review(rd)
        check("three measured rows rejected", not rep["valid"])

        # out-of-order positions rejected
        rows_ord = [dict(r) for r in rows]
        rows_ord[1] = dict(rows_ord[1], position=2)
        write(rd, rows_ord)
        rep = review(rd)
        check("unordered positions rejected", not rep["valid"])

        # missing embedded PSI flagged separately
        rows_nopsi = [{k: v for k, v in r.items()
                       if k not in ("memory_some_us", "memory_full_us",
                                    "io_some_us", "io_full_us")} for r in rows]
        write(rd, rows_nopsi)
        rep = review(rd)
        check("missing embedded PSI rejected", not rep["valid"])
        check("missing PSI flagged",
              any("PSI" in i for i in rep["issues"]))

        # match not true rejected
        rows_nm = [dict(r) for r in rows]
        rows_nm[1] = dict(rows_nm[1], match=False)
        write(rd, rows_nm)
        rep = review(rd)
        check("match false rejected", not rep["valid"])

        # finish not length rejected
        rows_fin = [dict(r) for r in rows]
        rows_fin[1] = dict(rows_fin[1], finish="stop")
        write(rd, rows_fin)
        rep = review(rd)
        check("finish stop rejected", not rep["valid"])

        # delayed-start test: samples begin ~34 s before the first request and
        # carry idle 300 MHz clocks; the request clock range must exclude them.
        rows_ds = [dict(r) for r in rows]
        for r in rows_ds:
            r["wall"] = 1000.0 + r["start_s"]  # absolute start, relative offsets
        # idle samples sit 34 s before the first request, as in the real run
        samples_ds = [
            {"wall": 1000.0 - 34.0, "clocks": "300 MHz, 405 MHz, 1, 16",
             "throttle": 1360, "proc": {}},
            {"wall": 1000.0 - 30.0, "clocks": "300 MHz, 405 MHz, 1, 16",
             "throttle": 1360, "proc": {}},
        ] + samples
        (rd / "results").write_text(
            "\n".join(json.dumps(x) for x in rows_ds) + "\n")
        (rd / "samples").write_text(
            "\n".join(json.dumps(x) for x in samples_ds) + "\n")
        rep = review(rd)
        ranges = [p["clock_mhz_min_max"] for p in rep["positions"]]
        check("delayed-start excludes pre-load idle clocks",
              all(rng and rng[0] >= 1000 for rng in ranges))

        # pressure exclusion withholds a trend claim: one position over band
        rows_pe = [dict(r) for r in rows]
        rows_pe[2] = dict(rows_pe[2], memory_some_us=50_000_000)  # huge delta
        write(rd, rows_pe)
        rep = review(rd)
        check("pressure-excluded position flagged",
              rep["positions"][1]["pressure_excluded"] is True)
        check("trend withheld when pressure excludes",
              rep["trend"] is None)

        # regression: removing io_some_us must not pass
        rows_noio = [{k: v for k, v in r.items() if k != "io_some_us"} for r in rows]
        write(rd, rows_noio)
        rep = review(rd)
        check("missing one PSI delta rejected", not rep["valid"])

        # regression: end_s=0 (non-positive window) must not pass or return trend
        rows_zero = [dict(r, end_s=0) for r in rows]
        write(rd, rows_zero)
        rep = review(rd)
        check("end_s=0 rejected", not rep["valid"])
        check("end_s=0 withholds trend", rep["trend"] is None)

        # regression: deleting the warmup row must not pass
        write(rd, rows[1:])
        rep = review(rd)
        check("deleted warmup rejected", not rep["valid"])

        # regression: two warmup rows rejected
        write(rd, [rows[0]] + rows)
        rep = review(rd)
        check("two warmup rows rejected", not rep["valid"])

        # regression: excluded position with otherwise clean PSI withholds trend
        rows_clean_excl = [dict(r) for r in rows]
        rows_clean_excl[2] = dict(rows_clean_excl[2], memory_some_us=50_000_000)
        write(rd, rows_clean_excl)
        rep = review(rd)
        check("clean-but-excluded trend withheld", rep["trend"] is None)

        # portable decode*.jsonl: rows carry per-row samples with offset_s/sm_mhz
        rows_pt = []
        for r in rows:
            rr = dict(r)
            dur = rr["end_s"] - rr["start_s"]
            rr["samples"] = [
                {"offset_s": 0.0, "sm_mhz": 1710, "throttle": 1360},
                {"offset_s": dur / 2.0, "sm_mhz": 1800, "throttle": 1360},
            ]
            rows_pt.append(rr)
        pfile = rd / "decode1.jsonl"
        pfile.write_text("\n".join(json.dumps(x) for x in rows_pt) + "\n")
        rep = review(pfile)
        check("portable jsonl valid", rep["valid"])
        check("portable format labelled", rep["format"] == "portable-jsonl")
        check("portable clocks from sm_mhz",
              rep["positions"][0]["clock_mhz_min_max"] == (1710, 1800))

        check("portable counts", [p["n_samples"] for p in rep["positions"]] == [2]*4)
        write(rd, rows)
        aligned = [{"wall": r["wall"] + s["offset_s"],
                    "clocks": f"{s['sm_mhz']} MHz", "throttle": s["throttle"]}
                   for r in rows_pt for s in r["samples"]]
        (rd / "samples").write_text("".join(json.dumps(s) + "\n" for s in aligned))
        check("raw and portable position parity", review(rd)["positions"] == rep["positions"])
        for offset in (-0.01, 1000, None, float("nan")):
            rows_pt[1]["samples"][0]["offset_s"] = offset
            pfile.write_text("".join(json.dumps(r) + "\n" for r in rows_pt))
            invalid = review(pfile)
            check(f"reject offset {offset}", not invalid["valid"] and invalid["trend"] is None)

        # flat rates -> not monotonic
        rows_flat = [dict(r) for r in rows]
        for r in rows_flat:
            r["timings"] = dict(r["timings"], predicted_ms=24.0 * 384)
        write(rd, rows_flat)
        rep = review(rd)
        check("flat rates not monotonic", not rep["trend"]["monotonic"])

    passed = sum(1 for _, ok in checks if ok)
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'} {name}")
    print(f"{passed}/{len(checks)} checks passed")
    return 0 if passed == len(checks) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", type=Path, help="run directory or portable JSONL")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    if not args.run:
        print("--run required (or --selftest)", file=sys.stderr)
        return 2
    try:
        rep = review(args.run)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        print(f"FAIL-CLOSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(rep, indent=1))
    return 0 if rep["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
