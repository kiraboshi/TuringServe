"""Offline eviction scan comparison and whole-trace fixed-route lower bound."""
import argparse
import heapq
import json
from collections import OrderedDict
from pathlib import Path

from pool_sensitivity import STOCK
from replay_routes import SIZES, access, load, replay


def oracle(groups, capacity):
    """Count mandatory loads with each simultaneous group protected."""
    following = {}
    future = [None]*len(groups)
    for i in reversed(range(len(groups))):
        keys = groups[i]
        if len(keys) > capacity or len(set(keys)) != len(keys):
            raise ValueError("invalid group")
        future[i] = tuple(following.get(k, len(groups)) for k in keys)
        for k in keys:
            following[k] = i
    resident = {}
    heap = []
    misses = 0
    for i, keys in enumerate(groups):
        # Temporarily remove selected hits and reserve the full group. No
        # selected key can be evicted or bypass insertion during this call.
        for k in keys:
            if resident.pop(k, None) is None:
                misses += 1
        while len(resident) + len(keys) > capacity:
            neg, victim = heapq.heappop(heap)
            if resident.get(victim) == -neg:
                del resident[victim]
        for k, when in zip(keys, future[i]):
            resident[k] = when
            heapq.heappush(heap, (-when, k))
        if len(heap) > capacity*4:
            heap = [(-v, k) for k, v in resident.items()]
            heapq.heapify(heap)
    return misses


def group(row):
    layer, op, _, _, ids = row
    base = (layer*3 + ("gate", "up", "down").index(op))*256
    return tuple(base + e for e in ids)


def phase(calls, count, pools, scan, totals):
    stats = dict(evictions=0, visits=0, misses=0, payload_bytes=0)
    for _ in range(count):
        row = next(calls)
        b = row[2]
        n = access(pools[b], STOCK[b], group(row), scan=scan, stats=stats)
        stats["misses"] += n
        stats["payload_bytes"] += n*SIZES[b]
        totals[b] += n
    stats["visits_per_eviction"] = (stats["visits"]/stats["evictions"]
                                    if stats["evictions"] else None)
    return stats


def simulate(rows, scan):
    pools = [OrderedDict() for _ in STOCK]
    totals = [0]*3
    calls = iter(rows)
    tasks = {}
    for task, steps in (("warmup", 15), ("19", 383), ("405", 383), ("791", 383)):
        tasks[task] = dict(prefill=phase(calls, 3, pools, scan, totals),
                           decode=phase(calls, steps*120, pools, scan, totals))
    if next(calls, None) is not None:
        raise ValueError("unexpected trailing calls")
    return dict(tasks=tasks, misses_by_class=totals)


def compare(rows):
    replay(rows, (5820, 1746, 1164), verify=True)
    policies = {s: simulate(rows, s) for s in (0, 4, 16)}
    classes = []
    for b, cap in enumerate(STOCK):
        groups = [group(row) for row in rows if row[2] == b]
        cold = len({key for keys in groups for key in keys})
        best = oracle(groups, cap)
        stock = policies[16]["misses_by_class"][b]
        if not cold <= best <= min(p["misses_by_class"][b] for p in policies.values()):
            raise ValueError("inconsistent bound")
        classes.append(dict(matrix_bytes=SIZES[b], slots=cap, compulsory=cold,
                            stock_misses=stock, stock_repeat=stock-cold,
                            oracle_misses=best, oracle_repeat=best-cold))
    return dict(policies=policies, whole_trace=classes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    print(json.dumps(compare(load(parser.parse_args().log)), indent=2))
