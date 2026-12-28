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
