import unittest
from audit_alternating import audit, pressure


def stopped():
    return [dict(event="hashes", t=0),
            dict(event="sample", t=0, free_mb=7600, cpu=65, gpu=54, ac=1, other=0,
                 slow=False, throttle=1),
            dict(event="pressure", t=5, seconds=5, memory=0, io=0),
            dict(event="verified", t=6, listener="127.0.0.1:1248", inodes={},
                 auth=True, lab=False, warmup=False, project=0, thinking=0),
            dict(event="pressure", t=12, seconds=5.000362582002708, memory=1167, io=215025),
            dict(event="cleanup", t=13, calls=0, launches=0, stops=0, key_removed=True,
                 clear=True, code=0)]


class Audit(unittest.TestCase):
    def test_post_ready(self):
        out = audit({"cold17": stopped()})
        self.assertEqual(out["stop"]["failed"], ["io"])
        self.assertEqual(out["stop"]["stage"], "post_ready")
        self.assertEqual(out["generations"], 0)
        self.assertEqual(out["latency_verdict"], "unassessed")

    def test_unrounded_limits(self):
        for resource, limit in (("memory", 50000), ("io", 100000)):
            window = stopped()[2]
            window[resource] = limit
            self.assertEqual(pressure(window, "off1", "pre_start")["failed"], [resource])
            window["seconds"] += 0.000001
            self.assertIsNone(pressure(window, "off1", "pre_start"))
        request = dict(event="result", seconds=0.5, memory_some_us=5000, io_some_us=10000)
        self.assertEqual(pressure(request, "off1", "request_0")["failed"], ["memory", "io"])

    def test_invalid_samples(self):
        for bad in (dict(seconds=4.99), dict(seconds=float("nan")), dict(memory=-1), dict(io=True)):
            with self.assertRaises(ValueError):
                pressure(dict(stopped()[2], **bad), "off1", "pre_start")

    def test_pre_start(self):
        rows = stopped()[:3]
        rows[-1]["memory"] = 50000
        self.assertEqual(audit({"cold17": rows})["stop"]["stage"], "pre_start")

    def test_inconsistent_stop(self):
        rows = stopped()
        for series in ({"cold34": rows}, {"cold17": rows[:-1]},
                       {"cold17": rows, "cold34": rows},
                       {"cold17": rows + [dict(event="request", t=14)]},
                       {"cold17": rows[:-1] + [dict(rows[-1], key_removed=False)]},
                       {"cold17": rows[:4] + [dict(rows[4], io=0), rows[5]]}):
            with self.assertRaises(ValueError):
                audit(series)
