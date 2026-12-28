"""Offline Qwen4 staging estimator. Each JSON line is one projection chunk."""
import argparse
import json
from pathlib import Path

EXPERT_BYTES = {"IQ3_XXS": 401408, "IQ3_S": 450560, "IQ4_XS": 557056}


def estimate(fmt, ids):
    if fmt not in EXPERT_BYTES:
        raise ValueError("unsupported expert format")
    if not isinstance(ids, list) or not ids or len(ids) % 8:
        raise ValueError("expected flattened groups of eight IDs")
    if any(type(i) is not int or not 0 <= i < 256 for i in ids):
        raise ValueError("expert ID outside 0..255")
    used = set(ids)
    runs = sum(i-1 not in used for i in used)
    unit = EXPERT_BYTES[fmt]
    return dict(format=fmt, tokens=len(ids)//8, unique=len(used),
                packed_bytes=len(used)*unit, packed_runs=runs,
                packed_remap_bytes=len(ids)*4, full_bytes=256*unit, full_runs=1,
                policy="full" if 4*len(used) >= 3*256 else "packed")


def controls():
    for count in (191, 192, 193):
        holes = set(range(1, 2*(256-count), 2))
        for layout, selected in (("clustered", list(range(count))),
                                 ("scattered", sorted(set(range(256))-holes))):
            # 25 eight-ID tokens. Repeat earlier IDs to hold chunk size fixed.
            yield dict(source="synthetic", chunk=f"{layout}-{count}", format="IQ3_XXS",
                       ids=selected + selected[:200-count])


def report(rows):
    for row in rows:
        result = estimate(row["format"], row["ids"])
        yield dict(chunk=row["chunk"], source=row["source"], **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--input", type=Path)
    args = parser.parse_args()
    rows = controls() if args.synthetic else map(json.loads, args.input.read_text().splitlines())
    for result in report(rows):
        print(json.dumps(result))
