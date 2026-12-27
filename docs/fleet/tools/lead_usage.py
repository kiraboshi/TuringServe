#!/usr/bin/env python3
"""Tally DSH token usage for this lead session and its DeepSeek subagents."""
import glob
import json
import os
import subprocess
import sys

ROOT = os.environ.get("DSH_SESSION_ID") or sys.argv[1]
LABELS = {
    "2905eb6f-a6c6-4557-b192-31653b845000": "engine-audit",
    "ed48be22-2bd1-4ffa-8f29-dba36c369b37": "bridge-dev",
    "584bd1ed-06ac-4db5-be54-0cebe1b5198c": "fast-models",
    "52514081-e113-486e-9828-f6ea574bad20": "spec-data",
}


def load(path):
    out = subprocess.run(["zstdcat", path], capture_output=True, text=True, timeout=30)
    return out.stdout.splitlines()


def tally(lines):
    meta = json.loads(lines[0])
    usage = {k: 0 for k in ("inputTokens", "cacheReadTokens", "outputTokens", "totalTokens")}
    calls = tools = 0
    types = {}
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        types[event.get("type")] = types.get(event.get("type"), 0) + 1
        if event.get("type") == "assistant/message":
            calls += 1
            u = event.get("data", {}).get("usage") or {}
            for key in usage:
                usage[key] += int(u.get(key, 0) or 0)
        elif event.get("type") == "tool/call":
            tools += 1
    return meta, usage, calls, tools, types


files = glob.glob(os.path.expanduser("~/.dsh/sessions/*/*/session.v4.jsonl.zstd"))
rows = []
tot = {k: 0 for k in ("inputTokens", "cacheReadTokens", "outputTokens", "totalTokens")}
grand_calls = grand_tools = 0
for path in files:
    lines = load(path)
    meta, usage, calls, tools, types = tally(lines)
    is_root = meta.get("id") == ROOT
    is_child = meta.get("parentSession") == ROOT and meta.get("origin") == "subagent"
    if not (is_root or is_child):
        continue
    label = "lead root" if is_root else LABELS.get(meta.get("id"), meta.get("id", "")[:8])
    rows.append((label, meta.get("id", "")[:8], calls, tools, usage))
    grand_calls += calls
    grand_tools += tools
    for key in tot:
        tot[key] += usage[key]

rows.sort()
print("agent           id       calls  tools       input     cacheRead     output        total")
for label, sid, calls, tools, u in rows:
    print(f"{label:15} {sid:8} {calls:>5} {tools:>6} {u['inputTokens']:>11,} "
          f"{u['cacheReadTokens']:>13,} {u['outputTokens']:>10,} {u['totalTokens']:>12,}")
print(f"TOTAL model_calls={grand_calls} tool_calls={grand_tools} " +
      " ".join(f"{k}={v:,}" for k, v in tot.items()))
