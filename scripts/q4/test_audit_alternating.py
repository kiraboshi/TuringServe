import unittest
from audit_alternating import ARTIFACTS, MAPPED, audit, audit_arm, check_cold, pressure


def stopped():
    rows = [dict(event="hashes", t=0, files=ARTIFACTS.copy()),
            dict(event="sample", t=0, free_mb=7600, cpu=65, gpu=54, ac=1, other=0,
                 slow=False, throttle=1),
            dict(event="pressure", t=5, seconds=5, memory=0, io=0),
            dict(event="verified", t=6, listener="127.0.0.1:1248", inodes=dict.fromkeys(MAPPED, 42),
                 auth=True, lab=False, warmup=False, project=0, thinking=0),
            dict(event="pressure", t=12, seconds=5.000362582002708, memory=1167, io=215025),
            dict(event="cleanup", t=13, calls=0, launches=0, stops=0, key_removed=True,
                 clear=True, code=0)]
    return (rows[:3] + [dict(rows[1], t=5.5), rows[3], dict(rows[1], t=8.75)]
            + rows[4:] + [dict(rows[1], t=14)])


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
                       {"cold17": rows[:-2] + [dict(rows[-2], key_removed=False), rows[-1]]},
                       {"cold17": rows[:6] + [dict(rows[6], io=0)] + rows[7:]}):
            with self.assertRaises(ValueError):
                audit(series)

    def test_identity_and_runtime(self):
        for index, changes in ((0, dict(files={})), (4, dict(inodes={})),
                               (4, dict(inodes=dict.fromkeys(MAPPED, 0))),
                               (0, dict(files=dict(ARTIFACTS, extra="x")))):
            rows = stopped()
            rows[index].update(changes)
            with self.assertRaises(ValueError):
                audit({"cold17": rows})
        for index in (1, 3, 5, -1):
            rows = stopped()
            rows.pop(index)
            with self.assertRaises(ValueError):
                audit({"cold17": rows})

    def test_mapping_drift(self):
        baseline = {}
        audit_arm("cold17", stopped(), {}, baseline)
        rows = stopped()
        rows[4]["inodes"]["turing-route-test"] += 1
        with self.assertRaises(ValueError):
            audit_arm("cold34", rows, {}, baseline)

    def test_cold_lineage(self):
        cold = dict(task=0, restored=None, events=[["create", 0, 70, 441, 441, 442]])
        check_cold(cold)
        for changes in (dict(restored=200), dict(events=[]), dict(task=1),
                        dict(events=[["create", 0, 70, 441, 441, 443]]),
                        dict(events=[["restore", 0, 70, 441, 441, 442]])):
            with self.assertRaises(ValueError):
                check_cold(dict(cold, **changes))

    def test_monitor_gap(self):
        rows = stopped()
        rows[5]["t"] = 9.1
        with self.assertRaises(ValueError):
            audit({"cold17": rows})
