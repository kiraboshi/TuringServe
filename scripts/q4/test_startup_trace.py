import unittest

from startup_trace import PHASES, parse


def records(name, status="ok"):
    prefix = f"q4-startup scope=host phase={name} event="
    if status == "skip":
        return [prefix + "skip"]
    pinned = name == "pin" and status in ("ok", "partial")
    return [prefix + "begin", prefix + f"end status={status} host_us=42 "
            f"pinned_count={int(pinned)} pinned_bytes={4096 if pinned else 0}"]


BASE = [line for phase in PHASES[:-1] for line in records(phase)]


class StartupTrace(unittest.TestCase):
    def test_complete(self):
        rows = BASE + records("pin")
        result = parse(["other log"] + ["0.1 " + line + "\n" for line in rows])
        self.assertTrue(result["complete"])
        self.assertEqual(result["measured_host_us"], dict.fromkeys(PHASES, 42))

    def test_skips(self):
        result = parse(BASE[:-2] + records("load_all_data", "skip") + records("pin", "skip"))
        self.assertFalse(result["complete"])
        for phase in PHASES[-2:]:
            self.assertEqual(result["phases"][phase], {"status": "skipped"})

    def test_pin_diagnostics(self):
        for status in ("partial", "failed", "skipped"):
            result = parse(BASE + records("pin", status))
            self.assertFalse(result["complete"])
            self.assertNotIn("pin", result["measured_host_us"])
            row = result["phases"]["pin"]
            self.assertEqual((row["status"], row["host_us"]), (status, 42))
            self.assertEqual(row["pinned_bytes"], 4096 if status == "partial" else 0)

    def test_interruption(self):
        self.assertFalse(parse([])["complete"])
        for ending, status in [(BASE[:-1], "unmatched"),
                               (BASE[:-2]+records("load_all_data", "failed"), "failed")]:
            result = parse(ending)
            self.assertEqual(result["phases"]["load_all_data"]["status"], status)
            self.assertNotIn("load_all_data", result["measured_host_us"])
            self.assertEqual(result["phases"]["pin"]["status"], "missing")

    def test_emitter_bounds(self):
        rows = BASE + records("pin")
        for index, field, value in [
                (1, "host_us=42", 1 << 63),
                (-1, "pinned_bytes=4096", (1 << 34) + 1),
                (-1, "pinned_count=1", 1 << 64),
                (-1, "pinned_count=1", 4097)]:
            bad = rows.copy()
            bad[index] = bad[index].replace(field, field.split("=")[0] + "=" + str(value))
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "bounds"):
                parse(bad)
        rows[1] = rows[1].replace("host_us=42", f"host_us={(1 << 63) - 1}")
        rows[-1] = rows[-1].replace("pinned_bytes=4096", f"pinned_bytes={1 << 34}")
        self.assertTrue(parse(rows)["complete"])

    def test_reject_invalid(self):
        for rows in (BASE[1:], BASE+BASE, BASE[:1]+BASE, records("index", "skip"),
                     records("index", "failed")+records("init_mappings"),
                     BASE[:-2]+records("load_all_data", "skip")+records("pin"),
                     records("index", "partial"), BASE+records("pin")[:1]+["q4-startup"],
                     [BASE[0], BASE[1].replace("42", "-1")],
                     BASE+[records("pin")[0], records("pin")[1].replace("4096", "0")]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                parse(rows)
