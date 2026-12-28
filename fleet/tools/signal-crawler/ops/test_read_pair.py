import tempfile
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

from read_pair import read_pair, SnapshotUnavailable
from social_review_diff import update, FIELDS


class Publication(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.report = self.root / "latest.txt"
        self.queue = self.root / "social-queue.json"
        self.stage = self.root / "stage"
        self.prepare(1)
        self.publish()

    def prepare(self, n):
        self.stage.write_text(
            f" generated_utc \n---\n 2026-12-28 18:00:0{n}+00\n(1 row)\n"
            + " | ".join(FIELDS)
            + f"\n---\nhttps://github.com/example/test | 3 | {n} | 10:00 | 11:00 | under_24h\n(1 row)\n")
        update(self.stage, self.queue)

    def publish(self):
        self.stage.replace(self.report)

    def test_stable(self):
        text, data = read_pair(self.root, attempts=1)
        self.assertEqual(text, self.report.read_text())
        self.assertEqual(data["all"][0]["linked_posts"], 1)

    def test_interrupted(self):
        self.prepare(2)
        with patch("read_pair.time.sleep") as wait:
            with self.assertRaises(SnapshotUnavailable) as caught:
                read_pair(self.root, attempts=3)
            self.assertEqual(wait.call_count, 2)
            self.assertIn("generation mismatch", str(caught.exception.__cause__))

    def test_retry_after_rename(self):
        self.prepare(2)
        with patch("read_pair.time.sleep", side_effect=lambda _: self.publish()) as wait:
            text, data = read_pair(self.root, attempts=2)
            wait.assert_called_once()
        self.assertEqual(data["all"][0]["linked_posts"], 2)
        self.assertEqual(text, self.report.read_text())

    def test_refresh_during_read(self):
        original = Path.read_text
        def race(path, **kwargs):
            text = original(path, **kwargs)
            if not self.stage.exists():
                self.prepare(2)
            return text
        with patch.object(Path, "read_text", race), self.assertRaises(SnapshotUnavailable) as caught:
            read_pair(self.root, attempts=1)
        self.assertIn("queue changed", str(caught.exception.__cause__))

    def test_same_time_conflict(self):
        self.report.write_text(self.report.read_text().replace("| 1 |", "| 9 |"))
        with self.assertRaises(SnapshotUnavailable):
            read_pair(self.root, attempts=1)

    def test_missing_and_malformed(self):
        self.queue.unlink()
        with self.assertRaises(SnapshotUnavailable):
            read_pair(self.root, attempts=1)
        self.queue.write_text("{")
        with self.assertRaises(SnapshotUnavailable):
            read_pair(self.root, attempts=1)


if __name__ == "__main__":
    main()
