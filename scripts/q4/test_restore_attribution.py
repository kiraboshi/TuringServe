import unittest

from restore_attribution import summarize

OFF = "0.15.536.631 I srv    load_model: prompt cache is disabled - use example"
ON = "srv    load_model: prompt cache is enabled, size limit: 512 MiB"
RESTORE = ("0.35.668.593 W slot update_slots: id  0 | task 26 | restored context checkpoint "
           "(pos_min = 89, pos_max = 89, n_tokens = 90, n_past = 90, size = 63.094 MiB)")


class Attribution(unittest.TestCase):
    def test_modes_and_events_are_independent(self):
        result = summarize([[OFF, OFF, RESTORE], [RESTORE], [], [ON], [ON, OFF]])
        self.assertEqual((result["files"], result["ram_off"], result["ram_enabled"],
                          result["ram_unknown"], result["context_restores"]), (5, 1, 1, 3, 2))
        self.assertEqual(result["ram_installation"], "unverified")

    def test_search_save_timer_even_together_do_not_prove_installation(self):
        lines = [ON, "srv  prompt_save:  - saving prompt with length 100",
                 "srv         load:  - found better prompt with f_keep = 1.000, sim = 0.900",
                 "srv get_availabl: prompt cache update took 3.14 ms"]
        for extra in ([], ["srv load: failed to restore state with size 300"]):
            result = summarize([lines + extra])
            self.assertEqual((result["save_attempts"], result["search_matches"],
                              result["update_timers"]), (1, 1, 1))
            self.assertEqual(result["ram_installation"], "unverified")
            self.assertEqual(result["context_restores"], 0)

    def test_ignore_echoes_truncation_and_flags(self):
        result = summarize([["private text " + OFF, "--cache-ram 0", "user " + RESTORE,
                             RESTORE[:-8], RESTORE.replace("task 26", "task -1")]])
        self.assertEqual(result["ram_unknown"], 1)
        self.assertEqual(result["context_restores"], 0)
        self.assertNotIn("private", str(result))
