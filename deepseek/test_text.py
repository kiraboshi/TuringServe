"""Text boundary tests and optional end-to-end regression on the pinned model."""

import argparse
import os
import subprocess
from generate import BINARY, DEST, encode, tokenizer


def run(binary, model, ids, count, width):
    env = dict(
        os.environ,
        TS_DS_PREFILL=str(width),
        OMP_NUM_THREADS="3",
        OMP_WAIT_POLICY="PASSIVE",
    )
    env.pop("TS_DS_OFFLOAD_MIB", None)
    cmd = [binary, model, "--generate", str(count), *map(str, ids)]
    output = subprocess.check_output(cmd, env=env, text=True)
    return list(map(int, output.split()))


def check(condition, label):
    if not condition:
        raise ValueError(label)
    print("PASS", label, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true")
    p.add_argument("--model", default=DEST)
    p.add_argument("--binary", default=BINARY)
    a = p.parse_args()
    t = tokenizer()
    check(
        encode(t, "2+2=", False) == [0, 128803, 20, 13, 20, 31, 128804, 128822],
        "chat formatting",
    )
    check(encode(t, "<｜Assistant｜>", False).count(128804) == 1, "literal role marker")
    for text in ["東京とParis", "π ≈ 3.14", "🧠", " space\n"]:
        check(t.decode(encode(t, text, True)[1:]) == text, "literal " + repr(text))
    ids = encode(t, "The capital of France is", True)
    check(ids == [0, 671, 6102, 294, 8760, 344], "raw prompt")
    if a.full:
        serial = run(a.binary, a.model, ids, 2, 1)
        chunked = run(a.binary, a.model, ids, 2, 6)
        print("greedy IDs", serial, "text", repr(t.decode(serial)), flush=True)
        check(
            len(serial) == 2 and serial == chunked,
            "serial and chunked prefill plus cached decode",
        )
        check(t.decode(serial[:1]).strip() == "Paris", "geography completion")
        chat = run(a.binary, a.model, encode(t, "2+2=", False), 2, 4)
        print("chat IDs", chat, "text", repr(t.decode(chat)), flush=True)
        check(t.decode(chat).strip().startswith("4"), "chat answer begins with 4")
