import unittest
from upstream import summarize

class Discovery(unittest.TestCase):
    def test_replay(self):
        row = dict(number=1, title="CUDA\n prefill", state="open", updated_at="2026-12-20T01:00:00Z")
        first = summarize([row], {})
        self.assertEqual(first["candidates"][0]["change"], "first_seen")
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
