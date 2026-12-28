"""Compare two cold prefill packets with matching runtime settings and slot counts."""
import argparse
import json
from pathlib import Path

from microbatch_screen import validate


def compare(a, b):
    for packet, ub in ((a, 128), (b, 64)):
        if (packet["batch"] != 128 or packet["ubatch"] != ub
                or packet["speculation"] is not False or packet["checkpoints"] != 1
                or packet["expert_slots"] <= 0 or len(packet["requests"]) != 4):
            raise ValueError("unexpected server settings or count")
    if a["expert_slots"] != b["expert_slots"]:
        raise ValueError("different expert slot counts")
    pairs = []
    for index, size in enumerate((48, 80, 80, 48)):
        rows = [packet["requests"][index] for packet in (a, b)]
        valid = True
        for row in rows:
            validate(row, size)
            dt = row["end_s"] - row["start_s"]
            if row["index"] != index or row["size"] != size or not 0 < dt < float("inf"):
                raise ValueError("wrong order or duration")
            for field, band in (("memory_some_us", 1), ("io_some_us", 2)):
                if not 0 <= row[field] < float("inf"):
                    raise ValueError("invalid stall counter")
                if row[field] >= band * dt * 10000:
                    valid = False
        pairs.append(dict(index=index, size=size, within_bands=valid,
                          prompt_ms=[r["timings"]["prompt_ms"] for r in rows],
                          ttft_ms=[r["ttft_ms"] for r in rows]))
    return pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    for pair in compare(json.loads(args.control.read_text()), json.loads(args.candidate.read_text())):
        print(json.dumps(pair))
