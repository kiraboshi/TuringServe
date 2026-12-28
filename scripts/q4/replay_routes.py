"""Offline replay of the archived 8730-slot synthetic Qwen4 route diagnostic."""
import argparse
import hashlib
import json
import re
from collections import OrderedDict
from itertools import islice
from pathlib import Path

# Hash of canonical route records, excluding machine paths, timestamps and text.
REFERENCE = "15f4c0805f39a4fdc0969713870a5d0631af1c476babfa4bbe3fcee067855486"
SIZES = (401408, 450560, 557056)


def load(path):
    rows, boundaries = [], []
    with path.open() as log:
        for line in log:
            if "processing task, is_child" in line:
                boundaries.append(len(rows))
            if "q4-route-log" not in line:
                continue
            match = re.fullmatch(
                r"q4-route-log blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight "
                r"(\d+) (\d+) ((?:\d+ ){7}\d+)\n", line)
            if not match:
                raise ValueError("malformed projection")
            layer, op, bucket, misses, ids = match.groups()
            rows.append((int(layer), op, int(bucket), int(misses), bytes(map(int, ids.split()))))
    if boundaries != [0, 1803, 47766, 93729] or len(rows) != 139692:
        raise ValueError("unexpected request boundaries or call count")
    digest = hashlib.sha256()
    for a, b, c in zip(rows[::3], rows[1::3], rows[2::3]):
        if not (a[0] == b[0] == c[0] and (a[1], b[1], c[1]) == ("gate", "up", "down")
                and a[2] == b[2] == 0 and c[2] in (1, 2)
                and a[4] == b[4] == c[4] and len(set(a[4])) == 8):
            raise ValueError("invalid route group")
        digest.update(bytes([a[0], c[2], a[3], b[3], c[3]]) + a[4])
    if digest.hexdigest() != REFERENCE:
        raise ValueError("not the archived reference trace")
    return rows


def access(pool, capacity, keys, *, scan=16, stats=None):
    # Touch hits before insertions. Oldest at the front, newest at the end.
    missing = []
    for key in keys:
        if key in pool:
            pool[key] = min(pool[key]+1, 7)
            pool.move_to_end(key)
        else:
            missing.append(key)
    for key in missing:
        if len(pool) == capacity:
            victim = next(iter(pool))
            if stats is not None:
                stats["evictions"] += 1
            for candidate in islice(pool, scan):
                if stats is not None:
                    stats["visits"] += 1
                if pool[candidate] == 0:
                    victim = candidate
                    break
                pool[candidate] -= 1
                if pool[candidate] < pool[victim]:
                    victim = candidate
            del pool[victim]
        pool[key] = 0
    return len(missing)


def replay(rows, capacities, verify=False, *, through_first=False):
    pools = [OrderedDict() for _ in capacities]
    result = []
    calls = iter(rows)
    for predicted in ((16, 384) if through_first else (16, 384, 384, 384)):
        # The last layer of prefill has three cached operations. Carry state
        # forward but exclude those operations from decode denominators.
        prefill = misses = payload = 0
        count = (predicted-1)*120
        for i in range(-3, count):
            layer, op, bucket, observed, ids = next(calls)
            if layer != (i % 120)//3:
                raise ValueError("unexpected layer order")
            p = bucket if len(pools) == 3 else 0
            n = access(pools[p], capacities[p], [(layer, op, expert) for expert in ids])
            if verify and n != observed:
                raise ValueError("original cache simulation mismatch")
            if i < 0:
                prefill += n
            else:
                misses += n
                payload += n*SIZES[bucket]
        result.append(dict(prefill_misses=prefill, decode_lookups=count*8,
                           decode_misses=misses, decode_bytes=payload))
    return result


def compare(path):
    rows = load(path)
    return dict(original=replay(rows, (5820, 1746, 1164), verify=True),
                split=replay(rows, (7280, 2184, 1456)),
                unsplit=replay(rows, (8417,)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    print(json.dumps(compare(parser.parse_args().log), indent=2))
