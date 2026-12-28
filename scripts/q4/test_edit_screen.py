import unittest

from edit_screen import check, digest, fixture


class EditTest(unittest.TestCase):
    def setUp(self):
        original, edited, self.old, self.new = fixture(48, 45)
        self.assertEqual(len(original), len(edited))
        self.assertEqual(sum(a != b for a, b in zip(original, edited)), 1)
        self.truth = dict(answer=self.new, text_sha256=digest(self.new), key=45,
                          prompt_sha256=digest(edited), edit_offset=512, raw_tokens=550,
                          finish="stop", done=True, reuse=False,
                          timings=dict(cache_n=0, prompt_n=570, predicted_n=5))
        self.hit = dict(self.truth, reuse=True,
                        timings=dict(cache_n=442, prompt_n=128, predicted_n=5))

    def test_valid(self):
        check(self.truth, self.new)
        check(self.hit, self.new, self.truth)

    def test_stale(self):
        stale = dict(self.hit, answer=self.old, text_sha256=digest(self.old))
        with self.assertRaises(ValueError):
            check(stale, self.new, self.truth)

    def test_crossed_edit(self):
        with self.assertRaises(ValueError):
            check(dict(self.hit, edit_offset=60), self.new, self.truth)

    def test_wrong_prompt(self):
        with self.assertRaises(ValueError):
            check(dict(self.hit, prompt_sha256="different"), self.new, self.truth)

    def test_uncached(self):
        with self.assertRaises(ValueError):
            check(dict(self.hit, reuse=False), self.new)

    def test_template_suffix_cannot_extend_safe_prefix(self):
        with self.assertRaises(ValueError):
            check(dict(self.hit, edit_offset=440), self.new, self.truth)
