"""Check time to first nonempty content with a clock driven by stream events."""
import json
import unittest
from unittest.mock import patch

import cold_screen


def sse(delta, finish_reason=None, timings=None, **extra):
    row = {"model": cold_screen.MODEL, "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}
    if timings is not None:
        row["timings"] = timings
    row.update(extra)
    return b"data: " + json.dumps(row).encode() + b"\n"


class EventClock:
    """Event-driven clock: `at(ms)` sets the time before the next event is yielded."""

    def __init__(self):
        self.now = 1000.0

    def at(self, ms):
        self.now = 1000.0 + ms / 1000.0

    def monotonic(self):
        return self.now


def stream(events, clock, limit=384):
    """Yield SSE lines; advance the clock to the event's timestamp before each yield.

    events: list of (delta, finish_reason, ms, extra_dict_or_None).
    """
    timing = {"cache_n": 0, "predicted_n": limit, "predicted_ms": 5000}
    for delta, fr, ms, extra in events:
        clock.at(ms)
        yield sse(delta, fr, timing if fr else None, **(extra or {}))
    clock.at(events[-1][2] if events else 0)
    yield b"data: [DONE]\n"


def parse(events, limit=384):
    clock = EventClock()
    with patch.object(cold_screen, "time", clock):
        return cold_screen.parse_stream(stream(events, clock, limit), clock.now, limit)


class FirstContentBoundary(unittest.TestCase):
    def test_first_event_is_content(self):
        r = parse([({"content": "a"}, "length", 1.0, None)])
        self.assertEqual(r["text_sha256"], cold_screen.digest("a"))
        self.assertAlmostEqual(r["ttft_ms"], 1.0, places=6)

    def test_role_only_does_not_stop_clock(self):
        # role-only at 1 ms; content at 2 ms -> ttft is 2 ms, not 1 ms
        r = parse([
            ({"role": "assistant", "content": None}, None, 1.0, None),
            ({"content": "a"}, "length", 2.0, None),
        ])
        self.assertEqual(r["text_sha256"], cold_screen.digest("a"))
        self.assertAlmostEqual(r["ttft_ms"], 2.0, places=6)

    def test_progress_only_does_not_stop_clock(self):
        # progress event carries the role-only delta plus prompt_progress
        r = parse([
            ({"role": "assistant", "content": None}, None, 1.0,
             {"prompt_progress": {"total": 56, "cache": 0, "processed": 0, "time_ms": 0}}),
            ({"content": "a"}, "length", 2.0, None),
        ])
        self.assertEqual(r["text_sha256"], cold_screen.digest("a"))
        self.assertAlmostEqual(r["ttft_ms"], 2.0, places=6)

    def test_reasoning_only_does_not_stop_clock(self):
        r = parse([
            ({"reasoning_content": "think"}, None, 1.0, None),
            ({"content": "a"}, "length", 2.0, None),
        ])
        self.assertEqual(r["text_sha256"], cold_screen.digest("a"))
        self.assertAlmostEqual(r["ttft_ms"], 2.0, places=6)

    def test_empty_content_does_not_stop_clock(self):
        r = parse([
            ({"content": ""}, None, 1.0, None),
            ({"content": None}, None, 2.0, None),
            ({"content": "a"}, "length", 3.0, None),
        ])
        self.assertEqual(r["text_sha256"], cold_screen.digest("a"))
        self.assertAlmostEqual(r["ttft_ms"], 3.0, places=6)

    def test_whitespace_stops_clock(self):
        r = parse([
            ({"content": " "}, None, 1.0, None),
            ({"content": "a"}, "length", 2.0, None),
        ])
        self.assertEqual(r["text_sha256"], cold_screen.digest(" a"))
        self.assertAlmostEqual(r["ttft_ms"], 1.0, places=6)

    def test_role_progress_reasoning_empty_space_letter(self):
        # Codex's sequence: role, prompt_progress, reasoning, empty, space, letter at 1-6 ms.
        # First nonempty content is the space at 5 ms; hash is space+letter.
        r = parse([
            ({"role": "assistant", "content": None}, None, 1.0, None),
            ({"role": "assistant", "content": None}, None, 2.0,
             {"prompt_progress": {"total": 56, "cache": 0, "processed": 0, "time_ms": 0}}),
            ({"reasoning_content": "think"}, None, 3.0, None),
            ({"content": ""}, None, 4.0, None),
            ({"content": " "}, None, 5.0, None),
            ({"content": "a"}, "length", 6.0, None),
        ])
        self.assertEqual(r["text_sha256"], cold_screen.digest(" a"))
        self.assertAlmostEqual(r["ttft_ms"], 5.0, places=6)

    def test_missing_content_raises(self):
        for events in [
            [({"role": "assistant", "content": None}, "length", 1.0, None)],
            [({"reasoning_content": "think"}, "length", 1.0, None)],
            [({"content": ""}, "length", 1.0, None)],
            [({"content": None}, "length", 1.0, None)],
        ]:
            with self.subTest(events=events), self.assertRaises(ValueError):
                parse(events)


if __name__ == "__main__":
    unittest.main()
