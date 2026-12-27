#!/usr/bin/env python3
import re
import sys

PAT = re.compile(r"accepted\s+(\d+)\s*/\s*(\d+)\s+draft tokens")


def compute(text):
    steps = []
    for line in text.splitlines():
        m = PAT.search(line)
        if m:
            x, y = int(m.group(1)), int(m.group(2))
            if 0 <= x <= y:
                steps.append((x, y))
    max_y = max((y for _, y in steps), default=0)
    out = []
    for p in range(1, max_y + 1):
        attempts = sum(1 for x, y in steps if y >= p and x >= p - 1)
        hits = sum(1 for x, y in steps if x >= p)
        out.append((p, hits, attempts, hits / attempts if attempts else None))
    return steps, out


def main():
    path = sys.argv[1]
    with open(path, errors="replace") as f:
        text = f.read()
    steps, out = compute(text)
    if not steps:
        print("No 'accepted X/Y draft tokens' lines found (run server with LLAMA_TRACE=1).")
        sys.exit(1)
    mean_emit = sum(x + 1 for x, _ in steps) / len(steps)
    print(f"steps={len(steps)} mean_emitted_per_step={mean_emit:.4f} "
          f"overall_draft_accept={sum(x for x, _ in steps) / sum(y for _, y in steps):.4f}")
    for p, hits, attempts, rate in out:
        pct = f"{rate * 100:.2f}%" if rate is not None else "n/a"
        print(f"pos +{p}: {hits}/{attempts} = {pct}")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        s, o = compute("accepted  3/ 3 draft tokens\naccepted  2/ 3 draft tokens (restore checkpoint)\naccepted  0/ 3 draft tokens\naccepted  1/ 2 draft tokens\n")
        assert s == [(3, 3), (2, 3), (0, 3), (1, 2)]
        assert o[0][1:3] == (3, 4)
        assert o[1][1:3] == (2, 3)
        assert o[2][1:3] == (1, 2)
        print("self-test OK")
    else:
        main()
