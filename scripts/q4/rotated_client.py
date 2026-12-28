"""One guarded arm. The caller owns the private server and external safety checks."""
import repeat_decode
from rotated_project import ARMS, COUNTS, ROTATIONS, number, pressure, require, validate


def collect_arm(name, port, output, preflight):
    require(name in ARMS, "unknown arm")
    require(number(preflight["seconds"]) and preflight["seconds"] >= 5, "short preflight")
    pressure(preflight, preflight["seconds"])
    rotation = ROTATIONS[ARMS.index(name) // 4]
    sequence = (0, *rotation)
    position, previous = 0, 0

    def check(row):
        nonlocal position, previous
        require(position < len(sequence), "extra row")
        validate(row, position, sequence[position], previous)
        previous = row["end_s"]
        position += 1

    repeat_decode.run(port, output, fixtures=rotation, counts=COUNTS, on_row=check)
    require(position == len(sequence), "incomplete arm")
