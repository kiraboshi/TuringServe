"""Fixed 75% protected SLRU, cold start, mandatory admission and no lookahead."""
import argparse
import json
from collections import OrderedDict
from pathlib import Path

from eviction_bounds import group
from pool_sensitivity import STOCK
from replay_routes import REFERENCE, SIZES, access, load, replay

BASELINE = Path(__file__).resolve().parents[2]/"docs/evaluation/q4-hybrid/eviction.json"


class Pool:
    def __init__(self, capacity):
        if capacity <= 0 or capacity % 4:
            raise ValueError("need an exact 75% split")
        self.capacity = capacity
        self.limit = 3*capacity//4
        self.probation = OrderedDict()
        self.protected = OrderedDict()

    def visit(self, keys):
        if len(keys) > self.capacity-self.limit or len(set(keys)) != len(keys):
            raise ValueError("invalid simultaneous group")
        cold, hot = self.probation, self.protected
        missing = []
        # Process all hits before any eviction. Each selected hit ends in hot,
        # since hot holds at least one complete group and touches are MRU.
        for key in keys:
            if key in hot:
                hot.move_to_end(key)
            elif key in cold:
                del cold[key]
                hot[key] = None
                if len(hot) > self.limit:
                    demoted, _ = hot.popitem(last=False)
                    cold[demoted] = None
            else:
                missing.append(key)
        # Probation may use empty protected capacity during cold fill.
        for key in missing:
            if len(cold)+len(hot) == self.capacity:
                cold.popitem(last=False)
            cold[key] = None
        if len(cold)+len(hot) > self.capacity or any((k in cold) == (k in hot) for k in keys):
            raise RuntimeError("capacity or group protection violated")
        return len(missing)


def compare(rows):
    replay(rows, (5820, 1746, 1164), verify=True)
    expected = json.loads(BASELINE.read_text())["policies"]["16"]["tasks"]
    stock = [OrderedDict() for _ in STOCK]
    candidate = [Pool(n) for n in STOCK]
    calls = iter(rows)
    tasks = {}
    def total(parts):
        a, b = (sum(p[k] for p in parts) for k in ("scan16_bytes", "slru_bytes"))
        return dict(scan16_bytes=a, slru_bytes=b, delta_bytes=b-a)
    for name, steps in (("warmup",15), ("19",383), ("405",383), ("791",383)):
        phases = {}
        for phase, count in (("prefill",3), ("decode",120*steps)):
            a = b = x = y = 0
            for _ in range(count):
                row = next(calls)
                bucket, keys = row[2], group(row)
                cache = stock[bucket]
                m = access(cache, STOCK[bucket], keys, scan=16)
                if any(k not in cache for k in keys):
                    raise RuntimeError("scan16 lost selected key")
                n = candidate[bucket].visit(keys)
                x += m
                y += n
                a += m*SIZES[bucket]
                b += n*SIZES[bucket]
            ref = expected[name][phase]
            if (x,a) != (ref["misses"],ref["payload_bytes"]):
                raise ValueError("scan16 reference mismatch")
            phases[phase] = dict(scan16_misses=x, slru_misses=y, scan16_bytes=a,
                                 slru_bytes=b, delta_bytes=b-a)
        phases["total"] = total(phases.values())
        tasks[name] = phases
    if next(calls, None) is not None:
        raise ValueError("extra rows")
    totals = {phase:total([task[phase] for task in tasks.values()])
              for phase in ("prefill","decode","total")}
    return dict(route_sha256=REFERENCE, slots=STOCK, protected=[p.limit for p in candidate],
                tasks=tasks, totals=totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    print(json.dumps(compare(load(parser.parse_args().log)), indent=2))
