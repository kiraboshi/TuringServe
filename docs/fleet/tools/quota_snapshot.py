#!/usr/bin/env python3
import glob
import json
import os
import sys
import time
import urllib.request

AGENTS_DIR = "/home/kirakira/.kimi-code/sessions/wm_9254d12e-fe67-43da-926a-67dece60e7f9/session_c53518b5-1003-43f7-b157-16304323bc48/agents"
OUT_DIR = "/home/kirakira/Documents/deepseek-harness/default-workspace/fleet/quota-snapshots"


def session_tokens(agents_dir):
    per_agent = {}
    totals = {}
    for ag in sorted(os.listdir(agents_dir)):
        p = os.path.join(agents_dir, ag, "wire.jsonl")
        if not os.path.isfile(p):
            continue
        u = {}
        for line in open(p, errors="replace"):
            try:
                obj = json.loads(line)
            except Exception:
                continue
            cand = []
            if isinstance(obj, dict):
                if isinstance(obj.get("usage"), dict):
                    cand.append(obj["usage"])
                m = obj.get("message")
                if isinstance(m, dict) and isinstance(m.get("usage"), dict):
                    cand.append(m["usage"])
            for c in cand:
                for k, v in c.items():
                    if isinstance(v, (int, float)):
                        u[k] = u.get(k, 0) + v
        per_agent[ag] = u
        for k, v in u.items():
            totals[k] = totals.get(k, 0) + v
    return {"totals": totals, "per_agent": per_agent}


def live_quota():
    insts = glob.glob("/home/kirakira/.kimi-code/server/instances/*.json")
    tok = open("/home/kirakira/.kimi-code/server.token").read().strip()
    for p in insts:
        d = json.load(open(p))
        url = f"http://{d['host']}:{d['port']}/api/v1/oauth/usage"
        req = urllib.request.Request(url, headers={"Authorization": "Bearer " + tok, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            body = json.loads(r.read().decode())
        data = body.get("data", {})
        q = data.get("quota", {})
        usages = q.get("usages", {})
        return {
            "limit5h_used_ratio": usages.get("limit5h", {}).get("usedRatio"),
            "limit5h_reset_at": usages.get("limit5h", {}).get("resetAt"),
            "month_total_used_ratio": usages.get("monthTotal", {}).get("usedRatio"),
            "month_reset_at": usages.get("monthTotal", {}).get("resetAt"),
            "extra_usage": q.get("extraUsage"),
        }
    return None


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "snapshot"
    os.makedirs(OUT_DIR, exist_ok=True)
    ts = time.strftime("%Y-%m-%dT%H%M%S%z")
    rec = {
        "label": label,
        "local_time": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "epoch": time.time(),
        "live_quota": live_quota(),
        "session_tokens": session_tokens(AGENTS_DIR),
    }
    out = os.path.join(OUT_DIR, f"{ts}-{label}.json")
    with open(out, "w") as f:
        json.dump(rec, f, indent=2)
    print(json.dumps({"file": out, "live_quota": rec["live_quota"], "totals": rec["session_tokens"]["totals"]}, indent=2))


if __name__ == "__main__":
    main()
