"""Offline PROJECT=2, DMA=0 accounting model. No CUDA calls or timing claims.

Archived project2 q4-io rows 1 and 17 have 40 reads but only 3 inline IDs
and 1 pair each. The synthetic prefill puts that group last for boundary
testing. Its actual position is not inferred from aggregate counts.
Only active groups have three projection slots. None denotes a hit. A miss batch
carries a synthetic event span in microseconds. Drain the preceding group
at the existing ID sync and query the final group once after sampling.
"""
from dataclasses import dataclass, replace
from math import isfinite
import unittest


@dataclass(frozen=True)
class Group:
    request: str
    phase: str
    step: int
    layer: int
    stream: str
    spans: tuple = (None, None, None)
    inline: int = 3
    pairs: int = 1
    status: str = "ready"


def account(groups, request, stream, prefill_steps=1, decode_steps=383):
    """Return phase totals only on complete, ordered, same-stream coverage."""
    totals = {phase: dict(groups=0, batches=0, span_us=0)
              for phase in ("prefill", "decode")}

    def drain(group):
        if group.status != "ready":
            raise ValueError("event pending or failed")
        bucket = totals[group.phase]
        bucket["groups"] += 1
        for span in group.spans:
            if span is not None:
                if type(span) not in (int, float) or not isfinite(span) or span < 0:
                    raise ValueError("invalid event span")
                bucket["batches"] += 1
                bucket["span_us"] += span

    rows = iter(groups)
    pending = None
    for phase, steps in (("prefill", prefill_steps), ("decode", decode_steps)):
        for step in range(steps):
            inline = pairs = 0
            for layer in range(40):
                if pending is not None:
                    drain(pending)
                group = next(rows, None)
                if group is None:
                    raise ValueError("incomplete step")
                if (group.request, group.phase, group.step, group.layer) != (
                        request, phase, step, layer):
                    raise ValueError("unexpected tag")
                if group.stream != stream:
                    raise ValueError("stream mismatch")
                layout = (group.inline, group.pairs, len(group.spans))
                if layout != (3, 1, 3) and not (phase == "prefill" and layout == (0, 0, 0)):
                    raise ValueError("projection accounting")
                inline += group.inline
                pairs += group.pairs
                pending = group
            expected = (3, 1) if phase == "prefill" else (120, 40)
            if (inline, pairs) != expected:
                raise ValueError("step projection totals")
    end = object()
    if pending is None or next(rows, end) is not end:
        raise ValueError("unexpected group count")
    drain(pending)
    return totals


def fixture(steps=1):
    rows = [Group("req", "prefill", 0, layer, "s", spans=(), inline=0, pairs=0)
            for layer in range(39)]
    rows.append(Group("req", "prefill", 0, 39, "s"))
    rows.extend(Group("req", "decode", step, layer, "s")
                for step in range(steps) for layer in range(40))
    return rows


class RequestSpans(unittest.TestCase):
    def test_final_flush_and_phase_attribution(self):
        rows = fixture(383)
        rows[39] = replace(rows[39], spans=(2, None, None))
        rows[-1] = replace(rows[-1], spans=(0, 3, 4))
        result = account(rows, "req", "s")
        self.assertEqual(result["prefill"], dict(groups=40, batches=1, span_us=2))
        self.assertEqual(result["decode"], dict(groups=15320, batches=3, span_us=7))

    def test_prefill_step_totals(self):
        rows = fixture()
        self.assertEqual(sum(g.inline for g in rows[:40]), 3)
        self.assertEqual(sum(g.pairs for g in rows[:40]), 1)
        for active in (0, 2, 40):
            bad = [replace(rows[39] if i < active else rows[0], layer=i)
                   for i in range(40)]
            with self.subTest(active=active), self.assertRaisesRegex(ValueError, "step projection"):
                account(bad + rows[40:], "req", "s", decode_steps=1)
        rows[0], rows[39] = replace(rows[39], layer=0), replace(rows[0], layer=39)
        account(rows, "req", "s", decode_steps=1)

    def test_trailing_none(self):
        rows = fixture()
        for extra in ([None], [None, rows[-1]]):
            with self.assertRaisesRegex(ValueError, "unexpected group count"):
                account(iter(rows + extra), "req", "s", decode_steps=1)

    def test_zero_misses(self):
        result = account(fixture(), "req", "s", decode_steps=1)
        for phase in result.values():
            self.assertEqual(phase, dict(groups=40, batches=0, span_us=0))

    def test_pending_or_failed_event(self):
        for index in (39, -1):
            for status in ("pending", "error"):
                rows = fixture()
                rows[index] = replace(rows[index], status=status, spans=(1, None, None))
                with self.subTest(index=index, status=status), self.assertRaisesRegex(
                        ValueError, "event pending"):
                    account(rows, "req", "s", decode_steps=1)

    def test_invalid_group(self):
        for change, reason in [
                (dict(request="other"), "tag"), (dict(phase="prefill"), "tag"),
                (dict(step=1), "tag"), (dict(layer=1), "tag"),
                (dict(stream="other"), "stream"), (dict(inline=2), "projection"),
                (dict(pairs=0), "projection"), (dict(spans=(1,)), "projection"),
                (dict(spans=(None, -1, None)), "span"),
                (dict(spans=(None, None, float("nan"))), "span")]:
            rows = fixture()
            rows[40] = replace(rows[40], **change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, reason):
                account(rows, "req", "s", decode_steps=1)

    def test_incomplete_duplicate_and_extra(self):
        rows = fixture()
        for bad in (rows[:-1], rows[:44]+rows[45:], rows[:44]+rows[43:],
                    rows+[rows[-1]]):
            with self.assertRaises(ValueError):
                account(bad, "req", "s", decode_steps=1)


if __name__ == "__main__":
    unittest.main()
