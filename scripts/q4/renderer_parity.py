"""Drive the isolated CPU test executable. Never contact a running server.

Build the renderer-parity target with GGML_CUDA=OFF, then pass its executable
and the first Qwen4 GGUF shard. The fixtures use the embedded Jinja template.
The pins capture this CPU build at base 289fa27, not installed server outputs.
"""
import argparse
import json
import struct
import subprocess
from hashlib import sha256
from pathlib import Path

from alternating import FIXTURE
from prefix_screen import MODEL, digest


TEMPLATE = "529011739d28ea415eb66acad3f93e30e7b62c1b6706b90958ed8519efeb53c3"
# Default rendered bytes and ordered int32 little-endian token IDs.
PINS = {
    0: (
        "b0ccee9e7869d23b54dbb22b0d2cf7dbd514d43b26e6b52a95c5a21dac87f1b2",
        "eabbea53267132d0b8f9eedda3303b6f15a793d6ff5e3880344ed2aba54ccd4d",
    ),
    17: (
        "7442828c20b6efa57ec9d7c9c85bb681a36770f8b9c90fffc78782c777872aab",
        "9b0778c4b537e98aa4d969b6b560d8cffb0ca2d3bd85bedee19de3d7de76b4d0",
    ),
    34: (
        "7d7e09cbb9d392e8c8c29901b75f8cc351c3562dad123294dcad79c1abbf98c7",
        "8cc8b5dc80d3af3eecaf919adab895fe4532893c8c4f47a73bf1373cc02b2c74",
    ),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def matrix():
    for key in (0, 17, 34):
        for cache in (False, True):
            for variant in ("default", "off", "on", "no_generation", "invalid"):
                body = dict(model=MODEL, messages=[dict(role="user", content=FIXTURE[key][0])],
                            temperature=0, seed=42, max_tokens=16, stream=True, cache_prompt=cache)
                if variant == "no_generation":
                    body["add_generation_prompt"] = False
                elif variant != "default":
                    body["chat_template_kwargs"] = {
                        "enable_thinking": {"on": True, "off": False, "invalid": "false"}[variant]}
                yield (key, cache, variant), dict(body=body, reject=variant == "invalid")


def fingerprint(row):
    ids = row["ids"]
    require(ids and all(type(n) is int and n >= 0 for n in ids), "invalid IDs")
    return dict(rendered_sha256=digest(row["prompt"]), tokens=len(ids),
                ids_sha256=sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest(),
                before_user=row["before_user"], before_think=row["before_think"])


def review(lines):
    cases = list(matrix())
    require(len(lines) == len(cases) + 1, "unexpected result count")
    header = lines[0]
    require(header["jinja"] and not header["thinking"] and not header["kwargs"]
            and header["template"], "template settings changed")
    rows = {}
    for ((key, cache, variant), _), item in zip(cases, lines[1:]):
        if variant == "invalid":
            require(item == {"both_rejected": True}, "invalid override accepted")
            continue
        require(item["cache"] is cache and FIXTURE[key][0] in item["prompt"], "fixture mismatch")
        rows[key, cache, variant] = fingerprint(item)
    summary = dict(template_sha256=digest(header["template"]), fixtures={})
    for key in (0, 17, 34):
        for variant in ("default", "off", "on", "no_generation"):
            require(rows[key, False, variant] == rows[key, True, variant], "cache flag changed input")
        base = rows[key, False, "default"]
        require(base["tokens"] == (570 if key else 33), "unexpected fixture length")
        require(base == rows[key, False, "off"], "default differs from explicit off")
        other = rows[key, False, "no_generation"]
        require(all(base[k] != other[k] for k in ("rendered_sha256", "ids_sha256")),
                "generation control did not discriminate")
        thinking = rows[key, False, "on"]
        summary["fixtures"][key] = dict(user_sha256=digest(FIXTURE[key][0]), **base,
                                        thinking_changes_bytes=base["rendered_sha256"] != thinking["rendered_sha256"],
                                        thinking_changes_ids=base["ids_sha256"] != thinking["ids_sha256"])
    for k in ("rendered_sha256", "ids_sha256"):
        require(rows[17, False, "default"][k] != rows[34, False, "default"][k], "item collision")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("gguf", type=Path)
    args = parser.parse_args()
    payload = "".join(json.dumps(case) + "\n" for _, case in matrix())
    run = subprocess.run([args.binary, args.gguf], input=payload, stdout=subprocess.PIPE,
                         encoding="utf-8", timeout=90, check=True)
    report = review([json.loads(line) for line in run.stdout.splitlines()])
    require(report["template_sha256"] == TEMPLATE, "template drift")
    for key, row in report["fixtures"].items():
        require((row["rendered_sha256"], row["ids_sha256"]) == PINS[key], "fixture drift")
        require((row["before_user"], row["before_think"]) == (13, -1), "boundary drift")
        require(row["thinking_changes_bytes"] and row["thinking_changes_ids"], "inert thinking control")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
