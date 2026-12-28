import unittest

from renderer_parity import FIXTURE, matrix, review


def synthetic():
    lines = [dict(template="mock", jinja=True, thinking=False, kwargs={})]
    for (key, cache, variant), _ in matrix():
        if variant == "invalid":
            lines.append(dict(both_rejected=True))
            continue
        suffix = variant == "no_generation"
        lines.append(dict(cache=cache, prompt=FIXTURE[key][0] + str(suffix),
                          ids=[key + int(suffix)] * (570 if key else 33),
                          before_user=13, before_think=-1))
    return lines


class ParityChecks(unittest.TestCase):
    def test_inert_thinking_is_reported(self):
        report = review(synthetic())
        self.assertFalse(report["fixtures"][17]["thinking_changes_bytes"])
        self.assertFalse(report["fixtures"][34]["thinking_changes_ids"])

    def test_drift_rejected(self):
        for field, value in (("before_user", 14), ("before_think", 2),
                             ("ids", [1] * 33), ("cache", False)):
            rows = synthetic()
            rows[6][field] = value
            with self.assertRaises(ValueError):
                review(rows)

    def test_missing_controls(self):
        rows = synthetic()
        rows[4] = rows[1]
        rows[9] = rows[6]
        with self.assertRaises(ValueError):
            review(rows)
        with self.assertRaises(ValueError):
            review(synthetic()[:-1])
