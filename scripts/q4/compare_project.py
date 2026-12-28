"""Compare one trace-off PROJECT ABBA series, preserving positions and signs.

Input paths must be in launch order. Verify the actual server settings and
identity independently. No inference about unobserved projection dispatch.
"""
import argparse
import json
from pathlib import Path

from review_decode_screen import number, review

ARMS = ("A1", "B1", "B2", "A2")


def compare(arms, *, cross_prompt=False):
    required = [1, 2, 3] if cross_prompt else [1, 2, 3, 4]
    if list(arms) != list(ARMS):
        raise ValueError("expected A1 B1 B2 A2 in launch order")
    for name, rows in arms.items():
        if [p["position"] for p in rows] != required:
            raise ValueError(f"{name}: unexpected measured positions")
        for r in rows:
            for field in ("ms_per_token", "psi_memory_pct", "psi_io_pct"):
                if not number(r[field]) or r[field] < 0:
                    raise ValueError(f"{name}: invalid {field}")
            excluded = r["psi_memory_pct"] > 1 or r["psi_io_pct"] > 2
            if r["ms_per_token"] == 0 or r["pressure_excluded"] is not excluded:
                raise ValueError(f"{name}: invalid timing or pressure flag")
    results, common, deltas = [], [], []
    for a1, b1, b2, a2 in zip(*arms.values()):
        row = {"position": a1["position"]}
        for order, a, b in (("AB", a1, b1), ("BA", a2, b2)):
            row[order] = (None if a["pressure_excluded"] or b["pressure_excluded"]
                          else b["ms_per_token"] - a["ms_per_token"])
        if row["AB"] is not None and row["BA"] is not None:
            common.append(row["position"])
            deltas.extend([row["AB"], row["BA"]])
        results.append(row)
    direction = "inconclusive"
    if cross_prompt and common != required:
        direction = "inconclusive"
    elif deltas and max(deltas) < 0:
        direction = "lower B ms/token at all common positions"
    elif deltas and min(deltas) > 0:
        direction = "lower A ms/token at all common positions"
    return dict(b_minus_a_ms_per_token=results, common_positions=common, direction=direction)


def collect(paths):
    if len({p.resolve() for p in paths}) != 4:
        raise ValueError("need four independent inputs")
    arms = {}
    for name, path in zip(ARMS, paths, strict=True):
        report = review(path)
        if not report["valid"]:
            raise ValueError(f"{name}: {report['issues']}")
        arms[name] = [{k: row[k] for k in ("position", "ms_per_token", "psi_memory_pct",
                                          "psi_io_pct", "pressure_excluded")}
                      for row in report["positions"]]
    return dict(arms=arms, **compare(arms))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=4, metavar="RUN")
    args = parser.parse_args()
    try:
        print(json.dumps(collect(args.paths), indent=2))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
