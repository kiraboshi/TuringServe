"""Synthetic extrema for the archived 56-token aggregate. No runtime code."""
import unittest

from prefill_runs import estimate


def compare(layout, limit):
    unique, payload, runs, saved, extra = 0, 0, 0, 0, 0
    # All-packed witness from test_prefill_bounds, grouped by down type.
    for counts, down in (([96]*3+[95]*21, "IQ3_S"), ([92]*12+[91]*3, "IQ4_XS")):
        for n in counts:
            gaps = layout(n)
            selected = [0]
            for gap in gaps:
                selected.append(selected[-1]+gap+1)
            assert len(selected) == n and selected[-1] < 256
            ids = [selected[i % n] for i in range(56*8)]
            unique += n
            for fmt in ("IQ3_XXS", "IQ3_XXS", down):
                row = estimate(fmt, ids)
                unit = row["packed_bytes"] // n
                payload += row["packed_bytes"]
                runs += row["packed_runs"]
                for gap in gaps:
                    if 0 < gap <= limit:
                        saved += 1
                        extra += gap*unit
    return unique, payload, runs, saved, extra


class GapBounds(unittest.TestCase):
    def test_extrema(self):
        layouts = [
            (lambda n: [0]*(n-1), 2, 0, 0),
            (lambda n: [1]*(n-1), 1, 10863, 4683522048),
            # Distribute every unused expert over n-1 gaps of length one or two.
            (lambda n: [2]*(257-2*n) + [1]*(3*n-258), 2, 10863, 8188649472),
        ]
        for layout, limit, saved, extra in layouts:
            self.assertEqual(compare(layout, limit), (3660, 4734001152, 117+saved, saved, extra))

    def test_equal_run_counts_hide_gap_lengths(self):
        near = compare(lambda n: [1]+[0]*(n-2), 2)
        far = compare(lambda n: [3]+[0]*(n-2), 2)
        self.assertEqual(near[:3], far[:3])
        self.assertEqual(near[3:], (117, 50479104))
        self.assertEqual(far[3:], (0, 0))
