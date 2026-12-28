"""Track a single fresh process's logged checkpoint creations and restorations."""
import re
from renderer_parity import require


def lineage(lines, cached):
    live = {}
    records = []
    active = None
    for ordinal, line in enumerate(lines):
        require("KV memory is evicted" not in line and "resetting slot cache" not in line and "clearing cached slot" not in line, "slot reset")
        if not any(s in line for s in ("processing task,", "stop processing:",
                                       "context checkpoint ", "Checking checkpoint", "clearing cached slot")):
            continue
        match = re.search(r"id +0 \| task (\d+) \| (.*)", line)
        require(match is not None, "unbound slot event")
        task, msg = int(match[1]), match[2]
        if msg == "processing task, is_child = 0":
            require(active is None and all(r["task"] != task for r in records), "launch order")
            active = task
            records.append(dict(task=task, events=[], restored=None))
            continue
        require(active == task, "orphan event")
        row = records[-1]
        if msg.startswith("stop processing:"):
            require("truncated = 0" in msg, "truncation")
            active = None
            continue
        if msg.startswith("Checking checkpoint"):
            check = re.search(r"\[(\d+), (\d+)\] against (\d+)", msg)
            require(check and sum(k[:2] == tuple(map(int, check.groups()[:2])) for k in live) == 1,
                    "unknown comparison")
            row["events"].append(("check", *map(int, check.groups())))
            continue
        m = re.search(r"pos_min = (\d+), pos_max = (\d+), n_tokens = (\d+),", msg)
        require(m is not None, "unknown checkpoint event")
        key = tuple(map(int, m.groups()))
        if msg.startswith("created context checkpoint"):
            require(key not in live and len(live) < 2, "ambiguous creation")
            require(msg.startswith(f"created context checkpoint {len(live)+1} of 2 ("), "occupancy")
            live[key] = (task, ordinal)
            event = "create"
        elif msg.startswith("restored context checkpoint"):
            n = re.search(r"n_past = (\d+),", msg)
            require(key in live and n and int(n[1]) == key[2] and row["restored"] is None,
                    "invalid restore")
            row["restored"] = (*live[key], *key)
            event = "restore"
        else:
            require(msg.startswith(("erased invalidated context checkpoint", "erasing old context checkpoint"))
                    and key in live, "untracked deletion")
            event = "erase"
        row["events"].append((event, *live[key], *key))
        if event == "erase":
            del live[key]
    require(active is None and len(records) == len(cached), "incomplete sequence")
    for record, count in zip(records, cached):
        restored = record["restored"]
        require((restored[-1] if restored else 0) == count, "cached count mismatch")
    return records


def opener_survived(records):
    require(len(records) == 6, "expected six tasks")
    hits = [row["restored"] for row in records[3:]]
    return bool(hits[0] and hits[0][0] == records[2]["task"]
                and hits[0][2:] == (441, 441, 442) and hits[0] == hits[1] == hits[2])
