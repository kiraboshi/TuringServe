import unittest

from coding_fixture import OPTIONS, PREDICATES, requests, score


class CodingFixtureTest(unittest.TestCase):
    def test_answers(self):
        self.assertEqual([r["expected"] for r in requests("cold")], list("BDACB"))
        for i, answer in enumerate("BDACB"):
            self.assertTrue(score(i, answer))
            for other in ("A", "B", "C", "D", answer+" ", answer+".", "", None):
                if other != answer:
                    with self.assertRaises(ValueError):
                        score(i, other)

    def test_exact_options(self):
        self.assertEqual(OPTIONS, {"A": "0 < n <= limit", "B": "0 <= n < limit",
                                   "C": "0 <= n <= limit", "D": "0 < n < limit"})
        for letter, span in zip("BDAC", [(0, 9), (1, 9), (1, 10), (0, 10)]):
            self.assertEqual([n for n in range(-10, 21) if PREDICATES[letter](n)],
                             list(range(span[0], span[1]+1)))

    def test_transition(self):
        rows = list(requests("cold"))
        for i in range(1, 4):
            self.assertEqual(rows[i]["messages"][:-2], rows[i-1]["messages"])
            self.assertEqual(rows[i]["messages"][-2],
                             dict(role="assistant", content=rows[i-1]["expected"]))
            with self.assertRaises(ValueError):
                score(i, rows[i-1]["expected"])
        self.assertEqual(len(rows[-1]["messages"]), 2)
        self.assertEqual(rows[-1]["messages"][0], rows[0]["messages"][0])
        self.assertNotIn("limit", rows[-1]["messages"][1]["content"])

    def test_policies(self):
        cold = list(requests("cold"))
        for policy, flags in [("cold", [False]*5), ("always", [True]*5),
                              ("cold-opener", [False]+[True]*4)]:
            rows = list(requests(policy))
            self.assertEqual([r["cache_prompt"] for r in rows], flags)
            self.assertEqual([r["messages"] for r in rows], [r["messages"] for r in cold])
