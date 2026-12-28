import unittest
from validate_stage import validate


def witness(full=False):
    counts = iter(([248]*13+[26]*8+[25]*3) if full else ([96]*3+[95]*21))
    large = iter(([11]*3+[10]*12) if full else ([92]*12+[91]*3))
    for i in range(39):
        wide = i in (*range(16,24), *range(32,39))
        n = next(large if wide else counts)
        for op, size in zip(("gate","up","down"), (401408,401408,557056 if wide else 450560)):
            policy = "full" if n >= 192 else "packed"
            weight = size*(256 if n >= 192 else n)
            yield (f"q4-stage layer={i} projection={op} tokens=56 unique={n} policy={policy} "
                   f"expert_bytes={size} weight_bytes={weight} stage_calls=1 pinned=1 gap1=0 gap2=0")


def excerpt(full=False):
    slot = "0.01.010.100 I slot launch_slot_: id  0 | task 18 | "
    return [slot+"processing task, is_child = 0",
            slot+"new prompt, n_ctx_slot = 2048, n_keep = 0, task.n_tokens = 56",
            slot+"cached n_tokens = 0, memory_seq_rm [0, end)",
            slot+"init sampler, took 0.01 ms, tokens: text = 56, total = 56",
            *witness(full),
            "q4-io width=1 unique=3668 bytes=4734001152 reads=40 wait_us=10 cached=3 misses=0 "
            "bypass=0 direct=0 stage_us=0 naps_total=10 inline_ids=3 pairs=1",
            slot+"prompt eval time = 5.00 ms / 56 tokens (timing)",
            slot+"eval time = 1.00 ms / 1 tokens (timing)",
            slot+"total time = 6.00 ms / 57 tokens",
            slot+"graphs reused = 0",
            slot+"stop processing: n_tokens = 56, truncated = 0"]


class ValidateStage(unittest.TestCase):
    def test_endpoints(self):
        for full, count, excess in [(False,0,0),(True,13,130351104)]:
            row = validate(excerpt(full))
            self.assertEqual(row["full_layers"], count)
            self.assertEqual(row["excess_weight_bytes"], excess)
            self.assertEqual(row["stage_calls"], 117)

    def test_invalid_records(self):
        for i, old, new in [(4,"gate","up"), (4,"tokens=56","tokens=55"),
                            (4,"packed","full"), (4,"calls=1","calls=97"),
                            (5,"calls=1","calls=2"), (6,"450560","557056"),
                            (4,"pinned=1","pinned=0"), (4,"weight_bytes=","weight_bytes=1"),
                            (121,"3668","3667"), (121,"misses=0","misses=1"),
                            (121,"4734001152","4734001153"), (121,"cached=3","cached=2"),
                            (1,"task 18","task 19"), (-1,"truncated = 0","truncated = 1")]:
            rows = excerpt()
            self.assertIn(old, rows[i])
            rows[i] = rows[i].replace(old,new)
            with self.subTest(old=old), self.assertRaises(ValueError):
                validate(rows)

    def test_boundaries(self):
        rows = excerpt()
        for invalid in (rows[1:], rows[:-1], rows+rows, rows[:5]+rows[6:],
                        rows[:5]+rows[4:], rows[:5]+[rows[0]]+rows[5:],
                        rows[:122]+[rows[121]]+rows[122:], rows+[rows[4]]):
            with self.assertRaises(ValueError):
                validate(invalid)

    def test_fragmentation_and_decode_exclusion(self):
        rows = excerpt()
        for i in range(4,7):
            rows[i] = rows[i].replace("calls=1", "calls=96").replace("gap1=0", "gap1=95")
        rows.insert(122, "q4-io width=1 unique=320 bytes=0 reads=40 wait_us=10 cached=120 misses=0 "
                         "bypass=0 direct=0 stage_us=0 naps_total=50 inline_ids=120 pairs=40")
        for i, a, b in [(-4, "1 tokens", "2 tokens"), (-3, "57 tokens", "58 tokens"),
                        (-1, "n_tokens = 56", "n_tokens = 57")]:
            rows[i] = rows[i].replace(a,b)
        self.assertEqual(validate(rows)["stage_calls"], 117+3*95)
        self.assertEqual(validate(rows)["excluded_decode_rows"], 1)
        rows[122] = rows[122].replace("pairs=40", "pairs=0")
        with self.assertRaises(ValueError):
            validate(rows)

    def test_policy_specific_gaps(self):
        rows = excerpt(True)
        for i in range(4,7):
            rows[i] = rows[i].replace("gap2=0", "gap2=4")
        for i in range(43,46):
            rows[i] = rows[i].replace("calls=1", "calls=3").replace("gap1=0 gap2=0", "gap1=1 gap2=1")
        result = validate(rows)
        self.assertEqual(result["projection_gaps"]["full"], dict(gap1=0, gap2=12))
        self.assertEqual(result["projection_gaps"]["packed"], dict(gap1=3, gap2=3))
        self.assertEqual(result["packed_bridge_bytes"], 3*306*4096)

    def test_bad_gaps(self):
        for full, edits in [(True, ("gap2=0", "gap2=5")),
                            (False, ("gap1=0", "gap1=1")),
                            (False, ("calls=1", "calls=96")),
                            (False, (" gap2=0", ""))]:
            rows = excerpt(full)
            for i in range(4,7):
                rows[i] = rows[i].replace(*edits)
            with self.assertRaises(ValueError):
                validate(rows)
        rows = excerpt(True)
        rows[5] = rows[5].replace("gap1=0", "gap1=1")
        with self.assertRaises(ValueError):
            validate(rows)
