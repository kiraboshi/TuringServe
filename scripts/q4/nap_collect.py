"""Review-only collector. Supervisor supplies transport, hardware samples and stop action."""
import os
import threading
import time
from pathlib import Path

from cold_screen import EXPECTED, MODEL, PROMPTS, digest, parse_stream
from nap_screen import check_clock, integer, number, pressure, require, validate
from process_counters import parse_stat
from repeat_decode import pressure as psi


def cpu(pid, expected_start, origin, clock=time.monotonic):
    begin = clock()
    raw = Path(f"/proc/{pid}/stat").read_bytes()
    end = clock()
    stat = parse_stat(raw, pid)
    require(stat["starttime"] == expected_start and begin < end, "process changed or read ambiguous")
    fields = raw.rpartition(b") ")[2].split()
    user, system = fields[11:13]
    require(user.isdigit() and system.isdigit(), "invalid CPU fields")
    return dict(pid=pid, start_ticks=expected_start, utime=int(user), stime=int(system),
                begin_s=begin-origin, end_s=end-origin)


class Monitor:
    """Start before launch, finish after cleanup. External watchdog must cover blocked calls."""
    def __init__(self, sample, abort, deadline, clock=time.monotonic):
        self.sample, self.abort, self.deadline, self.clock = sample, abort, deadline, clock
        self.done = threading.Event()
        self.failure = None
        self.last = self.baseline = None
        self.thread = threading.Thread(target=self.watch, daemon=True)

    def poll(self):
        start = self.clock()
        row = self.sample()
        now = self.clock()
        first = self.last is None
        require(now < self.deadline and now - (start if first else self.last) <= 1, "monitor gap")
        stamps = row["sampled_s"]
        for key in ("cpu", "gpu", "ac", "other", "slow", "throttle", "free_mb"):
            require(number(stamps[key]) and start <= stamps[key] <= now
                    and (first or stamps[key] - self.stamps[key] <= 1), "stale sensor")
        self.stamps = dict(stamps)
        require(row["ac"] is True and row["other"] is False and row["slow"] is False,
                "power, competing work or thermal slowdown")
        require(number(row["cpu"]) and 0 < row["cpu"] < (79 if first else 94)
                and number(row["gpu"]) and 0 < row["gpu"] < (65 if first else 83)
                and integer(row["throttle"]), "temperature or counter")
        if first:
            require(integer(row["free_mb"]) and row["free_mb"] > 7000, "VRAM")
            self.baseline = row["throttle"]
        require(row["throttle"] == self.baseline, "throttling")
        self.last = now
        return row

    def start(self):
        self.poll()
        self.thread.start()

    def watch(self):
        try:
            while not self.done.wait(0.4):
                self.poll()
        except Exception as error:
            self.failure = error
            self.abort()

    def check(self):
        now = self.clock()
        require(self.failure is None and self.thread.is_alive() and not self.done.is_set()
                and now < self.deadline and now - self.last <= 1, "monitor unavailable")

    def finish(self):
        self.done.set()
        self.thread.join(timeout=1)
        require(not self.thread.is_alive() and self.failure is None, "monitor failure")
        self.poll()


def collect(pid, start_ticks, monitor, request, allocation, save, *,
            arm_deadline, clock=time.monotonic, wall=time.time, read=psi, sleep=time.sleep):
    """Call after verified readiness. request(payload, before_send) returns a context-managed SSE stream."""
    hz = os.sysconf("SC_CLK_TCK")
    require(hz == 100 and integer(pid) and pid and integer(start_ticks) and start_ticks, "identity or Hz")
    monitor.check()
    initial = read()
    ready = clock()
    sleep(5)
    elapsed = clock()-ready
    pre = dict(seconds=elapsed, **{k: v-initial[k] for k, v in read().items()})
    save("preflight", pre)
    require(elapsed >= 5, "short preflight")
    pressure(pre, elapsed)
    origin = clock()
    anchor = wall()
    require(clock()-origin <= 0.001, "clock pairing")
    arm_deadline(origin + 120)
    previous = None
    rows = []
    last_wall = 0
    for pos, fixture in enumerate((0, 0, 1, 2)):
        limit = 384 if pos else 16
        payload = dict(model=MODEL, stream=True, temperature=0, seed=42, cache_prompt=False,
                       max_tokens=limit, messages=[dict(role="user", content=PROMPTS[fixture])])
        initial = read()
        stat = cpu(pid, start_ticks, origin, clock)
        if previous:
            require(all(stat[k] >= previous[k] for k in ("utime", "stime")), "CPU regression")
        if pos == 1:
            before = stat
            save("before", before)
        monitor.check()
        stamp = wall()
        start = clock()
        require(start-origin < 120 and abs(stamp-anchor-(start-origin)) <= 0.01
                and stamp > last_wall, "request deadline or clock")
        require(stat["end_s"] < start-origin and start-origin-stat["begin_s"] <= 0.1,
                "CPU read gap")
        sends = []

        def before_send():
            monitor.check()
            elapsed = clock() - origin
            require(not sends and start-origin <= elapsed < 120
                    and elapsed-stat["begin_s"] <= 0.1, "dispatch deadline or CPU gap")
            sends.append(elapsed)

        with request(payload, before_send) as stream:
            require(len(sends) == 1, "missing dispatch check")
            row = parse_stream(stream, start, limit)
        end = clock()
        after = cpu(pid, start_ticks, origin, clock)
        require(all(after[k] >= stat[k] for k in ("utime", "stime")), "CPU regression")
        previous = after
        require(end-origin < after["begin_s"] and after["end_s"]-(end-origin) <= 0.1
                and after["end_s"] <= 120, "response deadline or CPU read gap")
        delta = {k: v-initial[k] for k, v in read().items()}
        row.update(position=pos, prompt_sha256=digest(PROMPTS[fixture]), wall=stamp,
                   start_s=start-origin, send_s=sends[0], end_s=end-origin, **delta,
                   match=row["text_sha256"] == EXPECTED[fixture] if pos else None)
        save("row", row)
        monitor.check()
        validate(row, pos, fixture, rows[-1]["end_s"] if rows else 0)
        last_wall = check_clock(anchor, row, last_wall)
        rows.append(row)
        if not pos:
            slots, pinned = allocation()
            require((slots, pinned) == (10920, 12656), "allocation")
    save("after", after)
    require(after["utime"] + after["stime"] > before["utime"] + before["stime"],
            "empty measured CPU interval")
    return dict(origin_s=origin, origin_wall=anchor, clk_tck=hz, before=before, after=after,
                slots=slots, pinned_mib=pinned, rows=rows, preflight=pre)
