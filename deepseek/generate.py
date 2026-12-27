"""One-shot CPU or CUDA text generation. Only --fetch-tokenizer uses the network."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

from fetch import DEST, MODEL, ROOT

TOKENIZER = DEST.parent / "tokenizer.json"
REVISION = "1589ebaad349c28fa53ee02584ff0b48c1728522"
SHA256 = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
URL = f"https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/{REVISION}/tokenizer.json"
BINARY = ROOT.parent / "build/deepseek/bin/turingserve-deepseek"


def tokenizer(fetch=False):
    if fetch and not TOKENIZER.exists():
        TOKENIZER.parent.mkdir(exist_ok=True, parents=True)
        with urlopen(URL, timeout=90) as response:
            data = response.read(10_000_000)
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("Unexpected tokenizer checksum")
        with TOKENIZER.open("xb") as f:
            f.write(data)
    if not TOKENIZER.exists():
        raise ValueError("Run generate.py --fetch-tokenizer first")
    if hashlib.sha256(TOKENIZER.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected local tokenizer checksum")
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(TOKENIZER))


def encode(tok, prompt, raw):
    # Delimiters are separate IDs. Never interpret special tokens in user text.
    data = json.loads(tok.to_str())
    data["added_tokens"] = []
    literal = type(tok).from_str(json.dumps(data, ensure_ascii=False))
    body = literal.encode(prompt, add_special_tokens=False).ids
    if raw:
        return [0, *body]
    return [0, 128803, *body, 128804, 128822]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt", nargs="?")
    p.add_argument("--raw", action="store_true", help="BOS plus text, no chat template")
    p.add_argument("--fetch-tokenizer", action="store_true")
    p.add_argument("--ids-only", action="store_true")
    p.add_argument("--model", type=Path, default=DEST)
    p.add_argument("--binary", type=Path, default=BINARY)
    p.add_argument(
        "--prefill",
        type=int,
        choices=range(1, 17),
        default=1,
        help="Layer-major prompt chunk size",
    )
    p.add_argument(
        "--offload-mib",
        type=int,
        default=0,
        help="Experimental CUDA0 dense weight budget",
    )
    p.add_argument(
        "--expert-mib",
        type=int,
        default=0,
        help="Additional GPU budget for recurrent experts",
    )
    p.add_argument(
        "--prefetch", action="store_true", help="Request expert pages at routing time"
    )
    p.add_argument(
        "--stream",
        action="store_true",
        help="Stage expert misses on GPU within expert budget",
    )
    p.add_argument(
        "--host-mib",
        type=int,
        default=0,
        help="RAM for frequent packed experts (0..16384)",
    )
    p.add_argument(
        "--readers",
        type=int,
        choices=range(9),
        default=0,
        help="Concurrent expert read workers",
    )
    p.add_argument(
        "--replace",
        type=int,
        choices=range(7),
        default=0,
        help="Approximate this many routed experts per layer",
    )
    p.add_argument(
        "--draft",
        type=int,
        choices=range(6),
        default=0,
        help="Propose up to this many tokens for verification",
    )
    p.add_argument(
        "--freeze",
        action="store_true",
        help="Freeze CUDA placement after prompt for a serial control",
    )
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("-n", "--tokens", type=int, default=8)
    a = p.parse_args()
    tok = tokenizer(a.fetch_tokenizer)
    if a.prompt is None and a.fetch_tokenizer:
        return
    text = a.prompt if a.prompt is not None else sys.stdin.read()
    ids = encode(tok, text, a.raw)
    if not 1 <= a.threads <= 32 or a.tokens < 1 or len(ids) + a.tokens > 16384:
        p.error("Use 1–32 threads and a positive completion fitting 16384 total tokens")
    if a.ids_only:
        print(*ids)
        return
    missing = [i["name"] for i in MODEL["files"] if not (a.model / i["name"]).is_file()]
    if missing:
        p.error(
            f"{len(missing)} shard(s) not yet ready. Wait for deepseek/fetch.py verification."
        )
    cmd = [a.binary, a.model, "--generate", str(a.tokens), *map(str, ids)]
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), OMP_WAIT_POLICY="PASSIVE")
    env["TS_DS_PREFILL"] = str(a.prefill)
    for key in ["TS_DS_EXPERT_MIB", "TS_DS_PREFETCH", "TS_DS_TARGETS", "TS_DS_STREAM"]:
        env.pop(key, None)
    for k, v in {
        "HOST_MIB": a.host_mib,
        "READERS": a.readers,
        "REPLACE": a.replace,
        "DRAFT": a.draft,
        "FREEZE": int(a.freeze),
    }.items():
        name = "TS_DS_" + k
        env.pop(name, None)
        if v:
            env[name] = str(v)
    if a.stream:
        if a.expert_mib < 16:
            p.error("--stream needs --expert-mib >= 16")
        env["TS_DS_STREAM"] = "1"
    if a.prefetch:
        env["TS_DS_PREFETCH"] = "1"
    if a.expert_mib:
        if not a.offload_mib:
            p.error("--expert-mib requires --offload-mib")
        env["TS_DS_EXPERT_MIB"] = str(a.expert_mib)
    if a.offload_mib:
        env.update(TS_DS_DEVICE="CUDA0", TS_DS_OFFLOAD_MIB=str(a.offload_mib))
    else:
        env.pop("TS_DS_OFFLOAD_MIB", None)
    emitted, shown = [], ""
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, env=env) as proc:
        for line in proc.stdout:
            token = int(line)
            if token == 1:
                continue
            emitted.append(token)
            decoded = tok.decode(emitted, skip_special_tokens=False)
            # A UTF-8 character can span several byte-level BPE tokens.
            if not decoded.endswith("\ufffd") and decoded.startswith(shown):
                print(decoded[len(shown) :], end="", flush=True)
                shown = decoded
        if proc.wait():
            raise SystemExit(proc.returncode)
    print(tok.decode(emitted, skip_special_tokens=False)[len(shown) :])


if __name__ == "__main__":
    main()
