"""Validate one process's raw q4-dense stderr, preserving invocation-local nodes."""
import json
import re
import sys

PREFIX = r"q4-dense invocation=(?P<invocation>[1-9][0-9]{0,19}) "
HEADER = re.compile(PREFIX + (
    r"device=(?P<device>[0-9]+) mode=(?P<mode>direct|capture|replay) "
    r"(?:request=unknown phase=unknown ubatch=unknown split=unknown |"
    r"submission=(?P<submission>unknown|[1-9][0-9]*) ubatch=(?P<ubatch>unknown|[0-9]+) "
    r"request=(?P<request>unknown|[0-9]+) phase=(?P<phase>unknown|prefill|decode|verify) "
    r"split=(?P<split>unknown|[0-9]+) view=(?P<view>unknown|full|prefix|remainder|callback) "
    r"begin=(?P<begin>unknown|[0-9]+) end=(?P<end>unknown|[0-9]+) )graph_id=unknown "
    r"selections=(?P<selections>[0-9]+)\n"
))
ROW = re.compile(PREFIX + (
    r"node=(?P<node>[0-9]+) path=(?P<path>mmq|mmvq|split_mmq|split_mmvq|other) "
    r"weight_type=(?P<weight_type>[0-9]+) k=(?P<k>[1-9][0-9]*) "
    r"m=(?P<m>[1-9][0-9]*) n=(?P<n>[1-9][0-9]*)"
    r"(?P<launch> tile=[0-9]+,[0-9]+ grid=[0-9]+,[0-9]+,[0-9]+ block=[0-9]+,[0-9]+,[0-9]+"
    r" stream_k=[01] check=[01] fixup=[01] fixup_grid=[0-9]+,[0-9]+,[0-9]+"
    r" fixup_block=[0-9]+,[0-9]+,[0-9]+)?\n"
))


def parse_launch(raw, row):
    if row["path"] != "mmq":
        raise ValueError("tile metadata outside direct dense MMQ")
    detail = {}
    for pair in raw.split():
        key, text = pair.split("=")
        if key in ("stream_k", "check", "fixup"):
            detail[key] = text == "1"
        else:
            values = [int(x) for x in text.split(",")]
            if any(x >= 1 << 32 for x in values):
                raise ValueError("launch dimension overflow")
            detail[key] = values
    if not all(detail["tile"] + detail["grid"] + detail["block"]):
        raise ValueError("empty launch dimension")
    x, y = detail["tile"]
    grid, block = detail["grid"], detail["block"]
    if detail["check"] != bool(row["m"] % y):
        raise ValueError("inconsistent bounds check")
    if detail["stream_k"]:
        if grid[1:] != [1, 1]:
            raise ValueError("invalid stream-k grid")
    elif detail["fixup"] or grid[:2] != [(row["m"]+y-1)//y, (row["n"]+x-1)//x]:
        raise ValueError("invalid tiled grid")
    fg, fb = detail["fixup_grid"], detail["fixup_block"]
    if detail["fixup"]:
        if not all(fg + fb) or fg != [grid[0], y//block[0], 1] or fb != [block[0], block[1]//2, block[2]]:
            raise ValueError("invalid fixup dimensions")
    elif any(fg + fb):
        raise ValueError("unexpected fixup dimensions")
    return detail



def validate_context(data, line_no):
    def known(key):
        return data[key] != "unknown"

    if (known("submission") != known("ubatch") or known("request") != known("phase")
            or (known("request") and not known("submission"))
            or (known("submission") and not known("split"))
            or any(known(k) != known("split") for k in ("view", "begin", "end"))):
        raise ValueError(f"line {line_no}: inconsistent provenance")
    if known("split"):
        begin, end = data["begin"], data["end"]
        if (end < begin or data["selections"] > end - begin
                or (data["view"] in ("full", "prefix") and begin != 0)
                or (data["view"] == "prefix" and data["split"] == 0)
                or (data["view"] == "remainder" and (begin == 0 or data["split"] == 0))
                or (data["view"] != "full" and begin == end)):
            raise ValueError(f"line {line_no}: invalid scheduler view")


def parse(lines):
    groups = {}
    for line_no, line in enumerate(lines, 1):
        if "q4-dense" not in line:
            continue
        header = HEADER.fullmatch(line)
        match = header or ROW.fullmatch(line)
        if not match:
            raise ValueError(f"line {line_no}: malformed or truncated dense record")
        data = match.groupdict()
        launch = data.pop("launch", None)
        for key, raw in data.items():
            if raw is None or raw == "unknown":
                data[key] = "unknown"
                continue
            if key in ("mode", "path", "view", "phase"):
                continue
            bits = {"invocation": 64, "submission": 64, "ubatch": 32, "k": 63, "m": 63, "n": 63}.get(key, 31)
            if len(raw) > 20 or int(raw) >= 1 << bits or raw != str(int(raw)):
                raise ValueError(f"line {line_no}: invalid {key}")
            data[key] = int(raw)
        seq = data.pop("invocation")
        if header:
            if seq in groups:
                raise ValueError(f"line {line_no}: repeated invocation {seq}")
            if data["mode"] == "replay" and data["selections"]:
                raise ValueError(f"line {line_no}: replay cannot select nodes")
            validate_context(data, line_no)
            groups[seq] = dict(invocation=seq, **data, graph_id="unknown", nodes=[])
            continue
        if seq not in groups:
            raise ValueError(f"line {line_no}: node without header")
        group = groups[seq]
        nodes = group["nodes"]
        if len(nodes) >= group["selections"]:
            raise ValueError(f"line {line_no}: extra node for invocation {seq}")
        if group["view"] != "unknown" and data["node"] >= group["end"] - group["begin"]:
            raise ValueError(f"line {line_no}: node outside submitted view")
        if nodes and data["node"] <= nodes[-1]["node"]:
            raise ValueError(f"line {line_no}: duplicate or reordered node")
        if launch:
            data["launch"] = parse_launch(launch, data)
        nodes.append(data)

    if not groups:
        raise ValueError("no dense trace records")
    # Headers are flushed after submission and may arrive out of order.
    if max(groups) != len(groups):
        raise ValueError("missing invocation header")
    for group in groups.values():
        if len(group["nodes"]) != group["selections"]:
            raise ValueError(f"incomplete invocation {group['invocation']}")
    return [groups[i] for i in sorted(groups)]


if __name__ == "__main__":
    try:
        print(json.dumps(parse(sys.stdin), indent=2))
    except ValueError as exc:
        sys.exit(str(exc))
