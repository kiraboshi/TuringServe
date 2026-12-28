import json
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



class Quota(unittest.TestCase):
    def test_pause_preserves_snapshot_and_resumes(self):
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from urllib.error import HTTPError
        import upstream

        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {"XDG_STATE_HOME": root, "INVOCATION_ID": "quota"}), \
                patch("upstream.urlopen") as fetch, patch("upstream.time.time", return_value=100) as clock, \
                patch("upstream.Path.home", return_value=Path(root)):
            state = Path(root)/"signal-review"
            state.mkdir()
            snapshot = state/"upstream.json"
            cached = dict(checked_utc="old", seen={"1":"2026-12-28T18:00:00Z"},
                          candidates=[dict(change="unchanged")])
            snapshot.write_text(json.dumps(cached))
            (state/"upstream-attempt.json").write_text(json.dumps(
                dict(outcome="success", checked_utc="old")))

            def check(outcome, retry=None):
                status = json.loads((state/"upstream-attempt.json").read_text())
                self.assertTrue(status["attempted_utc"])
                self.assertEqual(status["outcome"], outcome)
                self.assertEqual(status["retry_at"], retry)
                self.assertEqual(status["checked_utc"], json.loads(snapshot.read_text())["checked_utc"])
                if outcome != "success":
                    self.assertEqual(json.loads(snapshot.read_text()), cached)

            fetch.side_effect = HTTPError("url", 403, "denied", {}, None)
            with self.assertRaises(HTTPError):
                upstream.main()
            check("error")
            fetch.side_effect = HTTPError("url", 403, "quota",
                                          {"X-RateLimit-Remaining":"0", "X-RateLimit-Reset":"200"}, None)
            upstream.main()
            check("rate_limited", 201)
            clock.return_value = 150
            upstream.main()
            check("backoff", 201)
            self.assertEqual(fetch.call_count, 2)
            clock.return_value = 201
            fetch.side_effect = TimeoutError()
            with self.assertRaises(TimeoutError):
                upstream.main()
            check("error")
            fetch.side_effect = None
            fetch.return_value.__enter__.return_value.read.return_value = (
                b'[{"number":1,"state":"open","title":"CUDA","updated_at":"2026-12-28T18:00:00Z"}]')
            upstream.main()
            self.assertEqual(fetch.call_count, 4)
            self.assertFalse((state/"upstream-retry-at").exists())
            check("success")
            report = json.loads(snapshot.read_text())
            self.assertNotEqual(report["checked_utc"], "old")
            self.assertEqual(report["candidates"][0]["change"], "unchanged")


class Interrupted(unittest.TestCase):
    def test_retry_after_snapshot_replacement(self):
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import upstream

        for window in ("error", "running"):
            with self.subTest(window=window), tempfile.TemporaryDirectory() as root, \
                    patch.dict(os.environ, {"XDG_STATE_HOME": root, "INVOCATION_ID": "a"}), \
                    patch("upstream.urlopen") as fetch, patch("upstream.Path.home", return_value=Path(root)):
                state = Path(root)/"signal-review"
                row = dict(number=1, title="CUDA", state="open", updated_at="2026-12-28T18:00:00Z")
                read = fetch.return_value.__enter__.return_value.read
                read.return_value = json.dumps([row]).encode()
                upstream.main()
                with self.assertRaises(ValueError):
                    upstream.read_current(state, "b")
                os.environ["INVOCATION_ID"] = "b"
                row["updated_at"] = "2026-12-28T19:00:00Z"
                read.return_value = json.dumps([row]).encode()
                replace = os.replace

                def interrupt(src, dst):
                    if dst.name == "upstream-attempt.json" and json.loads(Path(src).read_text())["outcome"] == "success":
                        raise OSError("interrupted publication")
                    replace(src, dst)

                fault = (patch.object(Path, "unlink", side_effect=OSError("cleanup failed"))
                         if window == "error" else patch("upstream.os.replace", side_effect=interrupt))
                with fault, self.assertRaises(OSError):
                    upstream.main()
                self.assertEqual(json.loads((state/"upstream-attempt.json").read_text())["outcome"], window)
                with self.assertRaises(ValueError):
                    upstream.read_current(state, "b")
                os.environ["INVOCATION_ID"] = "c"
                upstream.main()
                self.assertEqual(upstream.read_current(state, "c")["candidates"][0]["change"], "updated")


    def test_missing_identity_and_legacy_status(self):
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import upstream

        for outcome in (None, "running", "error"):
            with self.subTest(outcome=outcome), tempfile.TemporaryDirectory() as root, \
                    patch.dict(os.environ, {"XDG_STATE_HOME": root, "INVOCATION_ID": ""}), \
                    patch("upstream.urlopen") as fetch, patch("upstream.Path.home", return_value=Path(root)):
                state = Path(root)/"signal-review"
                state.mkdir()
                row = dict(number=1, title="CUDA", state="open", updated_at="2026-12-28T18:00:00Z")
                snapshot = state/"upstream.json"
                snapshot.write_text(json.dumps(dict(checked_utc="old", seen={"1":row["updated_at"]})))
                if outcome:
                    (state/"upstream-attempt.json").write_text(json.dumps(dict(outcome=outcome)))
                previous = {p.name:p.read_bytes() for p in state.iterdir()}
                with self.assertRaises(ValueError):
                    upstream.main()
                self.assertEqual(previous, {p.name:p.read_bytes() for p in state.iterdir()})
                fetch.assert_not_called()
                os.environ["INVOCATION_ID"] = "current"
                fetch.return_value.__enter__.return_value.read.return_value = json.dumps([row]).encode()
                upstream.main()
                current = upstream.read_current(state, "current")
                self.assertEqual(current["candidates"][0]["change"], "unknown")

    def test_status_swap(self):
        import upstream
        from unittest.mock import patch
        from pathlib import Path
        old = b'{"invocation_id":"a","outcome":"success","checked_utc":"old"}'
        new = b'{"invocation_id":"b","outcome":"success","checked_utc":"new"}'
        snapshots = [old, b'{"checked_utc":"old"}', new, new, b'{"checked_utc":"new"}', new]
        with patch.object(Path, "read_bytes", side_effect=snapshots):
            self.assertEqual(upstream.read_current(Path("."), "b")["checked_utc"], "new")
        with patch.object(Path, "read_bytes", side_effect=snapshots):
            with self.assertRaises(ValueError):
                upstream.read_current(Path("."), "a")


if __name__ == "__main__":
    unittest.main()
