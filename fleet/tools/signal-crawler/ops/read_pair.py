"""Read an internally consistent pair from the atomic-replace publisher.

A coherent snapshot may still be old. Freshness is a separate check.
"""
import json
from pathlib import Path
import time

from social_review_diff import FIELDS, generation, parse


class SnapshotUnavailable(RuntimeError):
    pass


def read_pair(directory, attempts=4, delay=0.05):
    directory = Path(directory)
    queue = directory / "social-queue.json"
    report = directory / "latest.txt"
    if attempts < 1 or delay < 0:
        raise ValueError("invalid retry policy")
    for i in range(attempts):
        try:
            before = queue.read_bytes()
            text = report.read_text(encoding="utf8")
            if before != queue.read_bytes():
                raise ValueError("queue changed during read")
            data = json.loads(before)
            lines = text.splitlines()
            if lines[0].strip() != "generated_utc":
                raise ValueError("invalid report header")
            if generation(lines[2].strip()) != generation(data["generated_utc"]):
                raise ValueError("generation mismatch")
            rows = parse(text)
            if (data["total"] != len(rows) or
                    [{k: row[k] for k in FIELDS} for row in data["all"]] != rows):
                raise ValueError("queue contents disagree")
            return text, data
        except (FileNotFoundError, ValueError, IndexError, KeyError, TypeError) as error:
            if i + 1 == attempts:
                raise SnapshotUnavailable("no consistent report and queue") from error
            time.sleep(delay)


if __name__ == "__main__":
    import sys
    _, snapshot = read_pair(sys.argv[1])
    print("Verified social snapshot", snapshot["generated_utc"], "links", snapshot["total"])
