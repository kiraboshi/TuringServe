import json
from unittest.mock import patch
import tempfile
import unittest
from pathlib import Path
from social_review_diff import compare, parse, update, FIELDS


def rows(*ids):
    return [{"url": f"https://github.com/example/{i}"} for i in ids]


class QueueTest(unittest.TestCase):
    def test_changes(self):
        a = compare(rows(1, 2), None, "a")
        self.assertEqual(a["counts"]["baseline"], 2)
        b = compare(rows(2, 3), a, "b")
        self.assertEqual(b["counts"]["continuing"], 1)
        self.assertEqual(b["counts"]["entered"], 1)
        self.assertNotIn(rows(1)[0]["url"], str(b))
        self.assertEqual(compare(rows(1), b, "c")["counts"]["resurfaced"], 1)
        for i in range(500):
            b = compare(rows(i), b, str(i))
        self.assertEqual(len(b["recent_hashes"]), 400)

    def test_snapshot(self):
        header = "generated_utc\n---\nnow\n" + "|".join(FIELDS) + "\n---\n"
        line = "https://github.com/example/1 | 1 | 2 | t | t | older\n"
        self.assertEqual(parse(header + "(0 rows)"), [])
        with self.assertRaises(ValueError):
            parse(header + line * 2 + "(2 rows)")
        with tempfile.TemporaryDirectory() as tmp:
            src, dest = Path(tmp)/"source", Path(tmp)/"report"
            src.write_text(header + line + "(1 row)")
            update(src, dest)
            before = dest.read_bytes()
            update(src, dest)
            self.assertEqual(dest.read_bytes(), before)
            src.write_text(header + line + "(2 rows)")
            with self.assertRaises(ValueError):
                update(src, dest)
            self.assertEqual(dest.read_bytes(), before)

    def test_failed_publish_then_retry(self):
        header = "generated_utc\n---\n{}\n" + "|".join(FIELDS) + "\n---\n"
        line = "https://github.com/example/2 | 1 | 2 | t | t | older\n"
        with tempfile.TemporaryDirectory() as tmp:
            src, dest = Path(tmp)/"source", Path(tmp)/"report"
            src.write_text(header.format("first") + "(0 rows)")
            update(src, dest)
            before = dest.read_bytes()
            src.write_text(header.format("second") + line + "(1 row)")
            with patch("social_review_diff.os.replace", side_effect=OSError("failed")):
                with self.assertRaises(OSError):
                    update(src, dest)
            self.assertEqual(dest.read_bytes(), before)
            update(src, dest)
            self.assertEqual(json.loads(dest.read_text())["counts"]["entered"], 1)
