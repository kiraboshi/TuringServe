import unittest
from projection_pressure import classify, interval, startup


class ProjectionPressure(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(classify(1, 2), "both")
        self.assertEqual(interval(5, 49999, 99999), "pass")
        self.assertEqual(interval(5, 50000, 99999), "memory")
        self.assertEqual(interval(5, 49999, 100000), "io")
        self.assertEqual(interval(1.4437587029970018, 47297, 21546), "memory")

    def test_invalid(self):
        for args in ((0, 0, 0), (5, -1, 0), (5, True, 0), (float("nan"), 0, 0)):
            with self.assertRaises(ValueError):
                interval(*args)

    def test_startup_excludes_cooling_and_generation(self):
        def sample(wall, pid, total):
            data = {pid+"/io": None}
            for kind in ("memory", "io"):
                data["pressure/"+kind] = f"some total={total}\nfull total=0"
            return dict(wall=wall, proc=data)
        samples = [sample(0, "0", 0), sample(10, "0", 500000),
                   sample(15, "123", 550000), sample(16, "123", 900000)]
        self.assertEqual(startup(samples, 16), "memory")
