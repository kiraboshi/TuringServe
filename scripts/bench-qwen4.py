"""Measure an already running Qwen4 server. Writes one CSV record per prompt."""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from urllib import request

PROMPTS = (
    "Explain how a transformer language model generates text, from tokens through attention to output. Give a detailed answer of at least 250 words.",
    "Describe in depth how a modern computer manages memory. Include examples of paging, caching, and memory allocation in at least 250 words.",
    "Write a long, detailed tutorial on building an efficient inference service for local language models.",
)


def measure(port, prompt, tokens, stream=False, draft_stats=False):
    payload = dict(model="Qwen4-35B-A3B", temperature=0, seed=42, cache_prompt=False,
                   max_tokens=tokens, messages=[{"role": "user", "content": prompt}])
    headers = {"Content-Type": "application/json"}
    if os.environ.get("TURINGSERVE_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["TURINGSERVE_API_KEY"]
    payload["stream"] = stream
    req = request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                          json.dumps(payload).encode(), headers)
    start = time.perf_counter()
    ttft = None
    with request.urlopen(req, timeout=180) as response:
        if stream:
            chunks = []
            for line in response:
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                    continue
                result = json.loads(line[6:])
                content = result["choices"][0]["delta"].get("content")
                if content:
                    if ttft is None:
                        ttft = 1000 * (time.perf_counter() - start)
                    chunks.append(content)
            text = "".join(chunks)
        else:
            result = json.load(response)
            text = result["choices"][0]["message"]["content"]
    if result["model"] != payload["model"]:
        raise RuntimeError("Unexpected model: " + result["model"])
    timings = result["timings"]
    return [timings[k] for k in ("prompt_n", "predicted_n", "prompt_ms", "predicted_ms",
                                 "prompt_per_second", "predicted_per_second")] + [
        hashlib.sha256(text.encode()).hexdigest()] + ([ttft] if stream else []) + (
            [timings.get("draft_n", 0), timings.get("draft_n_accepted", 0)] if draft_stats else [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=1236)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--stream", action="store_true", help="Also measure time to first content")
    parser.add_argument("--draft-stats", action="store_true", help="Include proposed and accepted token counts")
    args = parser.parse_args()
    if args.tokens < 1 or args.rounds < 1:
        parser.error("Use positive token and round counts")
    measure(args.port, PROMPTS[-1], 20)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["round", "prompt", "prompt_tokens", "output_tokens", "prompt_ms",
                     "decode_ms", "prompt_tok_s", "decode_tok_s", "text_sha256"] + (["ttft_ms"] if args.stream else []) +
                    (["proposed", "accepted"] if args.draft_stats else []))
    for cycle in range(args.rounds):
        for idx, prompt in enumerate(PROMPTS):
            writer.writerow([cycle + 1, idx + 1, *measure(args.port, prompt, args.tokens, args.stream, args.draft_stats)])
            sys.stdout.flush()


if __name__ == "__main__":
    main()
