"""Print offline JSONL for one exclusive slot with two checkpoints. Sends nothing."""
import argparse
import json

from cold_screen import MODEL
from length_screen import cases

# The unrelated question serves two distinct roles outside the three lookups.
PARTS = {"reset": ((3, False),),
         "lookups": ((0, False), (1, True), (2, True)),
         "control": ((3, True),)}


def payloads(part):
    fixture = list(cases(48))
    for index, reuse in PARTS[part]:
        prompt, _ = fixture[index]
        yield dict(model=MODEL, messages=[dict(role="user", content=prompt)],
                   temperature=0, seed=42, max_tokens=16, stream=True, cache_prompt=reuse)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=PARTS, help="select one phase in reset, lookups, control order")
    for body in payloads(parser.parse_args().part):
        print(json.dumps(body))
