"""Screen a private single-slot Qwen4 server against three fixed visible-text hashes."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from urllib.request import Request, urlopen

MODEL = "Qwen4-35B-A3B"
PROMPTS = (
    "Write a 600-word short story about a lighthouse keeper discovering a sealed letter from a cartographer. Include dialogue, a storm and a final revelation.",
    "Create a detailed 600-word field guide to identifying twelve types of clouds. Include distinguishing visual features and common weather patterns for each type.",
    "Write a complete Python program for tracking a public library's book loans, with SQLite storage, validation, command line options, examples and at least ten unit tests. Explain each section.",
)
EXPECTED = (
    "89c46236d35464e0d20cc2b924d19ee2fff64adac7490cf2136ef479d8c6f66f",
    "bcf7539eb83a2efb33f939cd79183d0104992f9e3887aa9529da19b2e3b49782",
    "cd98c46899d0df351d1785ab5a763d4111003090b000b8dddf7ea4073c0f98be",
)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_stream(lines, start, limit):
    chunks, stops = [], []
    timing = first = None
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        part = json.loads(data)
        if "error" in part or part.get("model", MODEL) != MODEL:
            raise ValueError("unexpected server response")
        if part.get("timings"):
            timing = part["timings"]
        for choice in part["choices"]:
            if choice["index"] != 0:
                raise ValueError("multiple choices")
            content = choice.get("delta", {}).get("content")
            if content:
                if stops:
                    raise ValueError("content after finish")
                first = first or time.monotonic()
                chunks.append(content)
            if choice.get("finish_reason") is not None:
                stops.append(choice["finish_reason"])
    else:
        raise ValueError("missing [DONE]")
    if first is None or stops != ["length"] or not timing:
        raise ValueError(f"missing content, length stop or timings ({stops})")
    if timing.get("cache_n") != 0 or timing.get("predicted_n") != limit:
        raise ValueError("expected uncached full-length response")
    ms = timing["predicted_ms"]
    if not math.isfinite(ms) or ms <= 0:
        raise ValueError("invalid duration")
    return dict(text_sha256=digest("".join(chunks)), finish=stops[0], done=True,
                ttft_ms=(first-start)*1000, timings=timing)


def run(port, output):
    def request(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        return urlopen(Request(f"http://127.0.0.1:{port}/{path}", data,
                               {"Content-Type": "application/json"}), timeout=90)

    def emit(**row):
        print(json.dumps(dict(time=time.time(), **row)), file=output, flush=True)

    with request("v1/models") as response:
        if MODEL not in [item["id"] for item in json.load(response)["data"]]:
            raise ValueError("wrong model")
    if len(PROMPTS) != 3 or len(EXPECTED) != 3:
        raise ValueError("incomplete fixtures")
    total_ms = 0
    for index, limit in [(0, 16), (0, 384), (1, 384), (2, 384)]:
        with request("slots") as response:
            slots = json.load(response)
            if len(slots) != 1 or slots[0]["is_processing"]:
                raise ValueError("need one idle slot")
        payload = dict(model=MODEL, stream=True, temperature=0, seed=42, cache_prompt=False,
                       max_tokens=limit, messages=[dict(role="user", content=PROMPTS[index])])
        if limit == 384 and index == 0:
            begin = time.monotonic()
        start = time.monotonic()
        with request("v1/chat/completions", payload) as response:
            row = parse_stream(response, start, limit)
        match = None if limit == 16 else row["text_sha256"] == EXPECTED[index]
        emit(index=index, prompt_sha256=digest(PROMPTS[index]), match=match,
             elapsed=time.monotonic()-start, **row)
        if match is False:
            raise ValueError(f"visible text mismatch on case {index}")
        if match:
            total_ms += row["timings"]["predicted_ms"]
    emit(cases=3, decode_tps=1152000/total_ms, wall_tps=1152/(time.monotonic()-begin))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    with args.output.open("x") as stream:
        run(args.port, stream)
