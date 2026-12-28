"""Offline multi-turn code selection fixture. Never execute model output."""
import argparse
import json
from itertools import product

LIMIT = 10
OPTIONS = {
    "A": "0 < n <= limit",
    "B": "0 <= n < limit",
    "C": "0 <= n <= limit",
    "D": "0 < n < limit",
}
# Evaluate the four printed alternatives without eval or generated code.
PREDICATES = {
    "A": lambda n: 0 < n <= LIMIT,
    "B": lambda n: 0 <= n < LIMIT,
    "C": lambda n: 0 <= n <= LIMIT,
    "D": lambda n: 0 < n < LIMIT,
}
DOMAIN = tuple(range(-2, LIMIT + 3))
RULES = ((True, False), (False, False), (False, True), (True, True))
SYSTEM = "Choose the Python expression that meets the latest request. Reply with one uppercase option letter only."
HEADER = """Patch the return expression in this Python function.
Inputs are integers and limit is always 10.

def allowed(n, limit=10):
    return ...

Select from these replacements:
""" + "\n".join(f"{k}. {v}" for k, v in OPTIONS.items())
CHANGES = (
    "Allow zero and all positive integers below the limit. Reject the limit itself and everything outside this range.",
    "Change only the lower boundary. Zero is now invalid. Preserve the upper boundary.",
    "Change only the upper boundary. The limit itself is now valid. Preserve the lower boundary.",
    "Reverse the earlier zero restriction. Keep the most recent upper boundary.",
)
CONTROL = """A separate Python task. Which expression returns a new list containing the items of xs in reverse order without modifying xs? xs is a list of integers.
A. xs.reverse()
B. xs[::-1]
C. xs[:]
D. sorted(xs)
Reply with one uppercase option letter only."""


def unique(matches):
    result, = matches
    return result


def oracle(include_zero, include_limit):
    # Construct the allowed set directly, independently of the option predicates.
    accepted = set(range(1, LIMIT))
    if include_zero:
        accepted.add(0)
    if include_limit:
        accepted.add(LIMIT)
    return unique(k for k, fn in PREDICATES.items()
                  if {n for n in DOMAIN if fn(n)} == accepted)


def control_oracle():
    def correct(fn):
        for values in product((2, 0, 1), repeat=3):
            xs = list(values)
            expected = list(reversed(xs))
            result = fn(xs)
            if result is xs or result != expected or xs != list(values):
                return False
        return True
    funcs = [lambda xs: xs.reverse(), lambda xs: xs[::-1], lambda xs: xs[:], sorted]
    return unique(k for k, fn in zip("ABCD", funcs) if correct(fn))


def requests(policy):
    """Freeze canonical answers in history so every arm gets identical messages."""
    if policy not in ("cold", "always", "cold-opener"):
        raise ValueError("unknown cache policy")
    history = [dict(role="system", content=SYSTEM)]
    for i, (change, rule) in enumerate(zip(CHANGES, RULES)):
        history.append(dict(role="user", content=(HEADER+"\n" if not i else "")+change))
        answer = oracle(*rule)
        reuse = policy == "always" or (policy == "cold-opener" and i > 0)
        yield dict(turn=i, messages=list(history), cache_prompt=reuse, expected=answer)
        history.append(dict(role="assistant", content=answer))
    # Keep the slot but drop prior conversation turns to measure unrelated carryover.
    yield dict(turn=4, messages=[history[0], dict(role="user", content=CONTROL)],
               cache_prompt=policy != "cold", expected=control_oracle())


def score(turn, text):
    if type(turn) is not int or not 0 <= turn <= len(RULES):
        raise ValueError("invalid turn")
    expected = control_oracle() if turn == len(RULES) else oracle(*RULES[turn])
    if text != expected:
        raise ValueError(f"turn {turn}: expected exactly {expected!r}")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=("cold", "always", "cold-opener"))
    args = parser.parse_args()
    for request in requests(args.policy):
        print(json.dumps(request))
