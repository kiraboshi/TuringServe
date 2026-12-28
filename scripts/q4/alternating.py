"""One arm of the alternating lookup screen. Caller provides fresh servers and guards."""
import json
import math
import re

from length_screen import cases
from prefix_screen import MODEL, boundary, digest, post, pressure_delta, query

ARMS = ("cold17", "cold34", "off1", "on1", "on2", "off2")
FIXTURE = dict(zip((17, 34, 0), [list(cases(48))[i] for i in (0, 1, -1)]))
EXPECTED = {17: "1629", 34: "2258", 0: "120"}


def plan(arm):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    if arm.startswith("cold"):
        return [(int(arm[4:]), False)]
    return [(0, False), (0, False), (17, arm.startswith("on")),
            (34, True), (17, True), (34, True)]


def check(row, arm, index, references):
    key, reuse = plan(arm)[index]
    prompt, answer = FIXTURE[key]
    t = row["timings"]
    if (row["index"] != index or row["arm"] != arm or row["key"] != key
            or row["reuse"] is not reuse or not row["match"]
            or not row["done"] or row["finish"] != "stop"
            or row["answer"] != EXPECTED[key] or answer != EXPECTED[key]
            or row["text_sha256"] != digest(answer) or row["prompt_sha256"] != digest(prompt)
            or not re.fullmatch("[0-9a-f]{64}", row["rendered_sha256"])
            or row["rendered_sha256"] == row["prompt_sha256"]
            or t["prompt_n"] + t["cache_n"] != (570 if key else 33)
            or t["predicted_n"] != (5 if key else 4)
            or t["prompt_n"] <= 0 or t["cache_n"] < 0 or (not reuse and t["cache_n"])
            or not 0 < row["ttft_ms"] <= row["seconds"] * 1000
            or not math.isfinite(row["seconds"])
            or min(row["memory_some_us"], row["io_some_us"]) < 0):
        raise ValueError("invalid alternating lookup")
    if key and not arm.startswith("cold"):
        for field in ("rendered_sha256", "prompt_sha256", "text_sha256", "finish"):
            if row[field] != references[key][field]:
                raise ValueError("cold reference mismatch")


def measure(port, arm, index, references):
    key, reuse = plan(arm)[index]
    prompt, answer = FIXTURE[key]
    body = dict(model=MODEL, messages=[dict(role="user", content=prompt)],
                temperature=0, seed=42, max_tokens=16, stream=True, cache_prompt=reuse)
    with post(port, "apply-template", body) as response:
        rendered = json.load(response)["prompt"]
    if not isinstance(rendered, str) or prompt not in rendered or rendered == prompt:
        raise ValueError("missing rendered prompt")
    start = boundary()
    row = query(port, index, reuse, prompt, answer)
    seconds, (memory, io) = pressure_delta(start, boundary())
    row.pop("time")
    row.update(arm=arm, key=key, rendered_sha256=digest(rendered), seconds=seconds,
               memory_some_us=memory, io_some_us=io)
    check(row, arm, index, references)
    return row


def qualified(row):
    return (row["memory_some_us"] < 10000 * row["seconds"]
            and row["io_some_us"] < 20000 * row["seconds"])
