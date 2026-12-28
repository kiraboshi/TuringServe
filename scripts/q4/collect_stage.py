"""Two-request diagnostic collector. No CLI, server startup or implicit transport.

The supervisor supplies a trusted process token and an independent SHA-256 of
the expected mapped artifacts, model and settings. observe() must recheck that
identity, effective flags, idle slot and external guards. log(count) returns
complete lines from startup through release count, waiting with a bounded
timeout. The injected transport must honor nap_transport.request's callbacks.
"""
from dataclasses import dataclass
from typing import Optional
import re
import time

from cold_screen import EXPECTED, MODEL, PROMPTS, digest, parse_stream
from cross_project import check_fixture
from review_decode_screen import number
from review_io import require
from validate_capture import intervals, psi
from validate_stage import validate


@dataclass(frozen=True)
class Identity:
    process: str
    profile_sha256: str
    build: str
    stage_env: Optional[str]
    io_env: str


def collect(*, mode, port, credential, expected, observe, log, pressure, preflight, transport):
    require(mode in ("OFF", "ON") and expected.build == mode and expected.io_env == "1"
            and expected.stage_env == ("1" if mode == "ON" else None), "trace configuration")
    require(expected.process and re.fullmatch("[0-9a-f]{64}", expected.profile_sha256), "identity")
    require(type(port) is int and 1 <= port <= 65535 and isinstance(credential, str)
            and credential and all(33 <= ord(c) <= 126 for c in credential), "invalid endpoint or credential")
    seconds = preflight.get("seconds")
    require(number(seconds) and seconds >= 5 and psi(preflight, seconds, preflight=True)["ok"],
            "preflight pressure")
    rows, diagnostics = [], []
    prefix = ()

    def checkpoint(count):
        nonlocal prefix
        lines = tuple(log(count))
        require(lines[:len(prefix)] == prefix, "log changed")
        spans = intervals(lines, count=count)
        require(f"TuringServe listening at http://127.0.0.1:{port} "
                "(lab API disabled, authentication enabled)" in lines, "listener profile")
        require(not any("TuringServe Web UI at " in line for line in lines), "unexpected UI")
        require(observe() == expected, "identity drift")
        prefix = lines
        return spans

    for i, limit in enumerate((16, 384)):
        payload = dict(model=MODEL, stream=True, temperature=0, seed=42, cache_prompt=False,
                       max_tokens=limit, messages=[dict(role="user", content=PROMPTS[0])])
        state = []
        before = wall = start = None

        def verify():
            nonlocal before, wall, start
            require(not state, "repeated verification")
            checkpoint(i)
            before = dict(pressure())
            wall, start = time.time(), time.monotonic()
            state.append("verified")

        def dispatched():
            require(state == ["verified"], "unverified dispatch")
            state.append("sent")

        with transport(port, credential, payload, verify, dispatched) as stream:
            require(state == ["verified", "sent"], "missing transport guard")
            row = parse_stream(stream, start, limit)
        end = time.monotonic()
        after = pressure()
        for kind in ("memory", "io"):
            for scope in ("some", "full"):
                key = f"{kind}_{scope}_us"
                require(type(before[key]) is int and type(after[key]) is int
                        and 0 <= before[key] <= after[key], "pressure counter")
                row[key] = after[key] - before[key]
        row.update(position=i, prompt_sha256=digest(PROMPTS[0]), wall=wall, start_s=start, end_s=end,
                   match=(row["text_sha256"] == EXPECTED[0]) if i else None)
        check_fixture(row, i, rows[-1]["end_s"] if rows else 0)
        require(all(type(row["timings"][k]) is int for k in ("prompt_n", "predicted_n", "cache_n")),
                "invalid counts")
        require(psi(row, end-start)["ok"], "request pressure")
        spans = checkpoint(i+1)
        diagnostics.append(validate(spans[i], project2=True, warmup=i == 0, trace=mode == "ON"))
        rows.append(row)
    return dict(mode=mode, rows=rows, warmup=diagnostics[0], measured=diagnostics[1])
