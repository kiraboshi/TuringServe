"""Offline feasible full-stream counts for the archived 56-token prefill."""
import json


def full_counts(layers, copied):
    # Each packed layer contributes any integer in [8,191]. Full contributes 256.
    for full in range(layers+1):
        packed = layers-full
        if 8*packed <= copied-256*full <= 191*packed:
            yield full


def bounds(unique, payload, small=24, large=15):
    """Staged layers only, after removing the cached final layer."""
    if any(type(n) is not int or n < 0 for n in (unique, payload, small, large)):
        raise ValueError("invalid counts")
    counts, excess, extra_layers = set(), [], set()
    for x in range(8*small, 256*small+1):
        y, rem = divmod(payload-306*4096*x, 332*4096)
        gap = x+y-unique
        if rem or not 8*large <= y <= 256*large or gap < 0:
            continue
        for a in full_counts(small, x):
            for b in full_counts(large, y):
                # Each full layer has 0..64 unselected experts copied.
                lo, hi = max(0, gap-64*a), min(gap, 64*b)
                if lo > hi:
                    continue
                counts.add(a+b)
                for pad in (lo, hi):
                    excess.append((306*(gap-pad)+332*pad)*4096)
                # Layers copying at least one unselected expert, across both types.
                extra_layers.update(range((gap+63)//64, min(gap, a+b)+1))
    if not counts:
        raise ValueError("no feasible staging layout")
    return dict(full_layers=sorted(counts), full_projections=[3*n for n in sorted(counts)],
                overcopy_layers=sorted(extra_layers), excess_bytes=[min(excess), max(excess)])


if __name__ == "__main__":
    print(json.dumps(bounds(3668-8, 4734001152)))
