"""Probe same-slot prefix reuse with a fixed synthetic lookup and streamed chat."""
import argparse
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

from cold_screen import MODEL, digest

TABLE = "".join(f"Item {i:02d} = {1000+i*37}\n" for i in range(48))
PREFIX = "Look up the following entries. Reply with just the four digits.\n" + TABLE
LOOKUPS = (17, 34, 34)


def post(port, path, payload):
    return urlopen(Request(f"http://127.0.0.1:{port}/{path}", json.dumps(payload).encode(),
                           {"Content-Type": "application/json"}), timeout=60)


def lookup(port, index, reuse):
    key = LOOKUPS[index]
    prompt = PREFIX + f"Item {key:02d} ="
    payload = dict(model=MODEL, messages=[dict(role="user", content=prompt)],
                   temperature=0, seed=42, max_tokens=16, stream=True, cache_prompt=reuse)
    first = timing = None
    chunks, stops = [], []
    start = time.monotonic()
    with post(port, "v1/chat/completions", payload) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            item = json.loads(data)
            if "error" in item or item.get("model", MODEL) != MODEL:
                raise ValueError("unexpected response")
            for choice in item["choices"]:
                content = choice.get("delta", {}).get("content")
                if content:
                    if stops or choice["index"] != 0:
                        raise ValueError("unexpected content")
                    first = first or time.monotonic()
                    chunks.append(content)
                if choice.get("finish_reason") is not None:
                    stops.append(choice["finish_reason"])
            if item.get("timings"):
                timing = item["timings"]
        else:
            raise ValueError("missing [DONE]")
    if not timing or not first or stops != ["stop"]:
        raise ValueError(f"incomplete response {stops}")
    text = "".join(chunks)
    return dict(index=index, time=time.time(), reuse=reuse, prompt_sha256=digest(prompt),
                text_sha256=digest(text), answer=text, match=text.strip() == str(1000+key*37),
                ttft_ms=1000*(first-start), timings=timing, finish=stops[0], done=True)


def validate(rows):
    """Require complete answers and paired prompts even when the cache misses."""
    order = [(arm, i) for arm in ("A1", "B1", "B2", "A2") for i in range(3)]
    if [(r["arm"], r["index"]) for r in rows] != order:
        raise ValueError("incomplete or reordered sequence")
    for row in rows:
        i = row["index"]
        expected = str(1000 + LOOKUPS[i]*37)
        prompt = PREFIX + f"Item {LOOKUPS[i]:02d} ="
        enabled = row["arm"].startswith("B") and i > 0
        if (row["answer"].strip() != expected or row["prompt_sha256"] != digest(prompt)
                or row["text_sha256"] != digest(row["answer"]) or not row["done"]
                or row["finish"] != "stop" or row["reuse"] != enabled):
            raise ValueError("answer, prompt, configuration or stream mismatch")
        t = row["timings"]
        control = rows[i]["timings"]
        if (t["cache_n"] < 0 or t["prompt_n"] <= 0 or (not enabled and t["cache_n"])
                or t["prompt_n"] + t["cache_n"] != control["prompt_n"]
                or t["predicted_n"] != control["predicted_n"] or t["predicted_n"] <= 0
                or row["text_sha256"] != rows[i]["text_sha256"]):
            raise ValueError("cache, count or visible-text mismatch")


def run(port, output):
    with urlopen(f"http://127.0.0.1:{port}/slots", timeout=5) as r:
        slots = json.load(r)
        if len(slots) != 1 or slots[0]["is_processing"]:
            raise ValueError("need one idle slot")
    rows = []
    for arm in ("A1", "B1", "B2", "A2"):
        for index in range(len(LOOKUPS)):
            row = lookup(port, index, arm.startswith("B") and index > 0)
            rows.append(dict(arm=arm, **row))
            print(json.dumps(rows[-1]), file=output, flush=True)
            if not row["match"]:
                raise ValueError("lookup failed")
    validate(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    with args.output.open("x") as stream:
        run(args.port, stream)
