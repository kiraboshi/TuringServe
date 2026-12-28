"""Count observed server records offline. Current logs cannot prove RAM hits."""
import argparse
import json
from pathlib import Path
import re

PREFIX = r"^(?:\d+\.\d+\.\d+\.\d+ [A-Z] )?"
SERVER = re.compile(PREFIX + r"srv\s+(\w+):\s+(.*)")
RESTORE = re.compile(
    PREFIX + r"slot\s+update_slots: id\s+\d+ \| task \d+ \| restored context checkpoint "
    r"\(pos_min = -?\d+, pos_max = -?\d+, n_tokens = \d+, n_past = \d+, "
    r"size = \d+(?:\.\d+)? MiB\)"
)
MARKERS = {
    ("prompt_save", "- saving prompt with length "): "save_attempts",
    ("load", "- found better prompt with "): "search_matches",
    ("get_availabl", "prompt cache update took "): "update_timers",
}


def summarize(logs):
    result = dict(files=0, ram_off=0, ram_enabled=0, ram_unknown=0,
                  context_restores=0, ram_installation="unverified",
                  save_attempts=0, search_matches=0, update_timers=0)
    for lines in logs:
        result["files"] += 1
        modes = set()
        for line in lines:
            line = line.rstrip("\r\n")
            if RESTORE.fullmatch(line):
                result["context_restores"] += 1
                continue
            match = SERVER.fullmatch(line)
            if not match:
                continue
            function, message = match.groups()
            if function == "load_model":
                if message == "prompt cache is disabled" or message.startswith(
                        "prompt cache is disabled - use "):
                    modes.add("ram_off")
                elif message.startswith("prompt cache is enabled, size limit: "):
                    modes.add("ram_enabled")
            for (name, prefix), key in MARKERS.items():
                if function == name and message.startswith(prefix):
                    result[key] += 1
        result[modes.pop() if len(modes) == 1 else "ram_unknown"] += 1
    return result


def read_logs(paths):
    for path in paths:
        with path.open(encoding="utf-8", errors="replace") as lines:
            yield lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(read_logs(args.logs)), sort_keys=True))
    except OSError:
        parser.error("unable to read all logs")
