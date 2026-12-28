import unittest

from prefix_screen import LOOKUPS, PREFIX, digest, pressure_delta, validate


def fixture():
    rows = []
    for arm in ("A1", "B1", "B2", "A2"):
        for index, key in enumerate(LOOKUPS):
            enabled = arm.startswith("B") and index > 0
            cached = (0, 256, 499)[index] if enabled else 0
            text = str(1000 + key*37)
            rows.append(dict(arm=arm, index=index, answer=text, text_sha256=digest(text),
                             prompt_sha256=digest(PREFIX + f"Item {key:02d} ="),
                             done=True, finish="stop", reuse=enabled,
                             timings=dict(cache_n=cached, prompt_n=500-cached, predicted_n=5)))
    return rows


class TestPrefix(unittest.TestCase):
    def test_psi(self):
        self.assertEqual(pressure_delta((1, [1, 2]), (3, [7, 8])), (2, [6, 6]))
        for end in [(1, [2, 3]), (2, [0, 3]), (2, [5])]:
            with self.assertRaises(ValueError):
                pressure_delta((1, [1, 2]), end)

    def test_partial_hit(self):
        validate(fixture())

    def test_missing_turn(self):
        with self.assertRaises(ValueError):
            validate(fixture()[:-1])

    def test_invalid_response(self):
        for bad in [dict(answer="2258 "), dict(prompt_sha256="stale"), dict(done=False),
                    dict(finish="length"), dict(reuse=False), dict(index=2)]:
            rows = fixture()
            rows[4].update(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate(rows)

    def test_inconsistent_totals(self):
        rows = fixture()
        rows[5]["timings"]["prompt_n"] += 1
        with self.assertRaises(ValueError):
            validate(rows)


if __name__ == "__main__":
    unittest.main()
