import time,os,json,math
from nap_collect import cpu,psi,integer,check_clock
from r114_opener import history_check,KINDS,fixture,signature,evidence,validate,digest,MODEL,require,pressure

def parse_stream(lines, start, limit):
    chunks, stops = [], []
    timing = first = None
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        part = json.loads(data)
        if "error" in part or part.get("model", MODEL) != MODEL:
            raise ValueError("unexpected server response")
        if part.get("timings"):
            timing = part["timings"]
        for choice in part["choices"]:
            if choice["index"] != 0:
                raise ValueError("multiple choices")
            content = choice.get("delta", {}).get("content")
            if content:
                if stops:
                    raise ValueError("content after finish")
                first = first or time.monotonic()
                chunks.append(content)
            if choice.get("finish_reason") is not None:
                stops.append(choice["finish_reason"])
    else:
        raise ValueError("missing [DONE]")
    if first is None or stops != ["stop"] or not timing:
        raise ValueError(f"missing content, stop or timings ({stops})")
    ms = timing["predicted_ms"]
    if not math.isfinite(ms) or ms <= 0:
        raise ValueError("invalid duration")
    return dict(text_sha256=digest("".join(chunks)), finish=stops[0], done=True,
                ttft_ms=(first-start)*1000, timings=timing)


def collect(pid, start_ticks, monitor, request, allocation, save, *,
            arm_deadline, size, hint, log, clock=time.monotonic, wall=time.time, read=psi, sleep=time.sleep):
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
    for pos,kind in enumerate(KINDS):
        payload,answer=fixture(size,hint,pos)
        limit=16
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
        row.update(position=pos, kind=kind, prompt_sha256=signature(payload["messages"]), request_sha256=signature(payload), evidence=evidence(log.read_text(),pos), wall=stamp,
                   start_s=start-origin, send_s=sends[0], end_s=end-origin, **delta,
                   match=row["text_sha256"] == digest(answer))
        save("row", row)
        monitor.check()
        validate(row, pos, size, hint, rows[-1]["end_s"] if rows else 0)
        last_wall = check_clock(anchor, row, last_wall)
        rows.append(row)
        history_check(rows)
        if not pos:
            slots, pinned = allocation()
            require((slots, pinned) == (10920, 12656), "allocation")
    save("after", after)
    require(after["utime"] + after["stime"] > before["utime"] + before["stime"],
            "empty measured CPU interval")
    return dict(size=size,hint=hint,origin_s=origin, origin_wall=anchor, clk_tck=hz, before=before, after=after,
                slots=slots, pinned_mib=pinned, rows=rows, preflight=pre)
