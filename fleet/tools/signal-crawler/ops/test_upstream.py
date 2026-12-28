import unittest
from upstream import summarize

class Discovery(unittest.TestCase):
    def test_build_time(self):
        row = dict(number=31182, title="GGML-CUDA: Optimized build time of project ggml-cuda",
                   state="open", updated_at="2026-12-28T12:18:16Z")
        runtime = dict(row, number=2, title="CUDA prefill")
        ranked = summarize([row, runtime], {})["candidates"]
        self.assertEqual([(r["title"], r["priority"]) for r in ranked],
                         [(runtime["title"], 3), (row["title"], 1)])

    def test_replay(self):
        row = dict(number=1, title="CUDA\n prefill", state="open", updated_at="2026-12-20T01:00:00Z")
        first = summarize([row], {})
        self.assertEqual(first["candidates"][0]["change"], "first_seen")
        self.assertIsNone(first["candidates"][0]["prior_discovery"])
        known = summarize([row], {}, {"pr:ggml-org/llama.cpp#1"})["candidates"][0]
        self.assertTrue(known["prior_discovery"])
        self.assertEqual(known["change"], "first_seen")
        self.assertFalse(summarize([row], {}, set())["candidates"][0]["prior_discovery"])
        self.assertEqual(first["candidates"][0]["title"], "CUDA prefill")
        self.assertEqual(summarize([row],first["seen"])["candidates"][0]["change"], "unchanged")
        updated = dict(row, updated_at="2026-12-20T02:00:00Z")
        self.assertEqual(summarize([updated],first["seen"])["candidates"][0]["change"], "updated")
        self.assertEqual(summarize([dict(row,title="unrelated")], {})["candidates"], [])
        for rows in ([], [row,row], [dict(row,number=-1)]):
            with self.assertRaises(ValueError):
                summarize(rows, {})

if __name__ == "__main__":
    unittest.main()


class Quota(unittest.TestCase):
    def test_pause_preserves_snapshot_and_resumes(self):
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from urllib.error import HTTPError
        import upstream

        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {"XDG_STATE_HOME": root}), \
                patch("upstream.urlopen") as fetch, patch("upstream.time.time", return_value=100) as clock, \
                patch("upstream.Path.home", return_value=Path(root)):
            state = Path(root)/"signal-review"
            state.mkdir()
            snapshot = state/"upstream.json"
            snapshot.write_text('{"checked_utc":"old"}')
            fetch.side_effect = HTTPError("url", 403, "denied", {}, None)
            with self.assertRaises(HTTPError):
                upstream.main()
            fetch.side_effect = HTTPError("url", 403, "quota",
                                          {"X-RateLimit-Remaining":"0", "X-RateLimit-Reset":"200"}, None)
            upstream.main()
            upstream.main()
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual(snapshot.read_text(), '{"checked_utc":"old"}')
            clock.return_value = 201
            fetch.side_effect = None
            fetch.return_value.__enter__.return_value.read.return_value = (
                b'[{"number":1,"state":"open","title":"CUDA","updated_at":"2026-12-28T18:00:00Z"}]')
            upstream.main()
            self.assertEqual(fetch.call_count, 3)
            self.assertFalse((state/"upstream-retry-at").exists())
            self.assertIn("first_seen", snapshot.read_text())
