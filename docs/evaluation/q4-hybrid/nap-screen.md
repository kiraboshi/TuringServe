# Mode 2 host sleep screen

See the [benchmark review checklist](benchmark-review.md) for offline tests and live evidence requirements.

## Prior evidence

The private nap archives include 150 versus 0 (a–d), 150 versus 100 (bd/be) and 100 versus 50 µs (bi/bj). The middle comparison already tested the proposed durations in mode 2. Its launcher selected blocking CUDA waits, a 3600 MiB cap, cache statistics and additional experimental switches including DOWN_DMA and CONV4. All four logs recorded 8730 slots. The measured visible hashes matched across arms at each position. Each arm generated 3 × 384 tokens after warmup.

| Chronological archive | Requested µs | Sum of server decode ms | Recorded process CPU seconds |
|---|---:|---:|---:|
| bd150 | 150 | 24995.78 | 11.65 |
| bd100 | 100 | 24720.26 | 11.76 |
| be100 | 100 | 24736.74 | 11.62 |
| be150 | 150 | 24972.93 | 11.41 |

In the two adjacent comparisons 100 µs reduced decode time by 1.10% and 0.95% while CPU increased by 0.095 and 0.182 ms per generated token. These figures use the three logged server evaluation times and the JSONL completion CPU total. The old summaries lack full endpoint and pressure evidence. Their prompt counts (53, 52, 40) also differ from the fixtures below. Treat this as evidence of a possible tradeoff only.

### Earlier 150 versus 0 µs comparison

The a–d launcher selected **PROJECT=0**, blocking waits, expert statistics, a 3600 MiB cap and a 12900 MiB pin budget. All four server logs confirm blocking waits, 12656 MiB registered, 8730 slots, split pools and slabs enabled, and admission disabled. Requested sleep comes from the launch labels and script. Actual sleep duration was unmeasured. Temperature zero, seed 42 and cache_prompt false were common to the four clients.

| Archive | Requested µs | Decode ms for 1152 tokens | Server tokens/s | Sampled CPU peak °C |
|---|---:|---:|---:|---:|
| a150 | 150 | 30709.33 | 37.51 | 82 |
| b0 | 0 | 31194.30 | 36.93 | 90 |
| c0 | 0 | 31404.67 | 36.68 | 91 |
| d150 | 150 | 30717.34 | 37.50 | 83 |

Exclude each 16-token warmup from timing. All 12 measured requests had 384 generated tokens, zero cached tokens and prompt counts 53, 52 and 40 by position. The four visible SHA-256 values including warmup matched across arms by position. No measured request was dropped. Every arm failed the historical speed target of at least 50 tokens/s on every measured request. No sampled GPU slowdown or package throttle increment was recorded.

Compared with zero sleep, 150 reduced server decode time by 1.55% (0.421 ms/token) in a vs b and 2.19% (0.597 ms/token) in d vs c. All six matched positions favored 150. Sampled CPU peaks were 8 °C lower in each comparison. Starting temperatures differed and the archive lacks process CPU ticks, so CPU time per token and any CPU saving are unknown. The first GPU samples in b, c and d exceeded 65 °C. These were client samples after launch, insufficient to reconstruct the current prelaunch gate. No arm has the complete pressure and identity evidence required for the proposed screen.

Keep these measurements separate from the mode 2 comparisons. The three archives cannot establish a dose-response curve or select a sleep duration for the 4500 MiB profile. The later [live attempt](#live-attempt-stopped-during-loading) ended before measurement.

### Earlier 100 versus 50 µs comparison

The bi/bj archive used mode 2 with the same 3600 MiB cap, blocking waits, cache statistics and 8730 allocated slots. Compared with bd/be the launcher also enabled QKCONV and switched the library override from conv4-v1 to qkconv-v1. Keep the two sweeps separate. Each of the four bi/bj arms matched the other three on all four visible hashes including warmup.

| Chronological archive | Requested µs | Sum of three 384-token decode times (ms) | Process CPU seconds |
|---|---:|---:|---:|
| bi100 | 100 | 24618.60 | 12.25 |
| bi50 | 50 | 24413.52 | 11.61 |
| bj50 | 50 | 24714.05 | 12.26 |
| bj100 | 100 | 24592.94 | 12.04 |

With 100 first, 50 reduced aggregate decode time by 0.83% and used 0.556 fewer CPU ms per generated token. With 50 first, it increased time by 0.49% and used 0.191 more CPU ms per token. Only the second prompt favored 50 in both orders. CPU differences use the recorded completion totals divided by 1152 generated tokens, including server work outside decode. The archive lacks the new per-read process identity and timing evidence. Both aggregate metrics reversed direction and these two pairs give no consistent reason to prefer 50.

## Host sleep granularity

One standalone [C++17 probe](../../../scripts/q4/nap_clock.cpp) timed the [same sleep call](../../../ggml/src/ggml-cuda/moe_cache.cuh#L547) on Linux 6.12.122+deb13-amd64 with GCC 14.2.0. CLOCK_MONOTONIC reported 1 ns resolution. The probe thread reported 50,000 ns timer slack via PR_GET_TIMERSLACK. No scheduling or timer settings changed.

| Requested µs | Median elapsed µs | p95 µs | p99 µs | Maximum µs |
|---:|---:|---:|---:|---:|
| 50 | 102.6865 | 105.340 | 111.642 | 394.347 |
| 100 | 152.7150 | 155.866 | 163.036 | 420.473 |
| 150 | 202.7620 | 206.380 | 213.135 | 477.298 |

Each round visits all six permutations of the three durations. Discard ten warmup rounds and retain 1000 rounds, giving 6000 observations per duration. The median averages the central two samples. The upper percentiles use nearest ranks. The probe stops on a clock error or a ten-second budget overrun.

Median elapsed time exceeded each request by about 53 µs. Adjacent medians remained about 50 µs apart. Clock resolution describes the reported clock tick. Wakeup latency also depends on scheduling and timer handling. This run cannot isolate the contribution of slack or establish the server thread's settings. The host interval includes wakeup and clock read overhead. In the model path queued GPU work can progress during sleep before stream synchronization, so these values cannot predict a decode saving. The live comparison remains pending.

```sh
c++ -O2 -std=c++17 -pthread scripts/q4/nap_clock.cpp -o /tmp/q4-nap-clock
/tmp/q4-nap-clock
```

## Proposed bounded check

The open question is whether the tradeoff persists on the [project2 profile](paired-projection.md#remaining-decode-cost-in-project2) with tracing off. Use four fresh private processes in order 150, 100, 100, 150. The sleep value is cached in a function-local static. Hold the installed binary, mapped libraries, model, command, pinning, power profile and effective environment fixed except for NAP_US. Keep blocking, statistics, tracing and prior experimental overrides unset. Use one slot, no speculation, context 2048, batches 128/128 and CPU expert placement. Require 10920 slots and 12656 MiB registered after warmup.

Limit the entire series to 12 minutes and each arm to 180 seconds including startup and cleanup, with at most 120 seconds from client origin through the last CPU read. No retries or partial scoring. Each arm runs one uncached 16-token lighthouse warmup then lighthouse, cloud and library in fixed order at 384 tokens each. Use [repeat_decode](../../../scripts/q4/repeat_decode.py) settings, seed 42 and temperature zero. Require prompt counts 56, 56, 52, 59, zero cached tokens, matching prompt and visible output SHA-256 references, length termination and complete streams. This checks visible text and counts. Token IDs, logits and numerical parity remain untested.

Before launch require independent review of the collector and scorer, exclusive ownership, verified manifest and mappings, private free loopback port, AC, no foreign GPU work, CPU below 79 °C, GPU below 65 °C and over 7000 MiB free. Monitor at least once per second through cleanup. Stop on missing coverage, AC loss, contention, CPU ≥94 °C, GPU ≥83 °C, throttle increment, thermal slowdown, deadline or any failed check. Require memory and I/O PSI some below 1% and 2% respectively over a five-second or longer ready-idle preflight and each request including warmup. Validate immediately before continuing. Confirm process exit and resource release between arms. Preserve private logs on failure. The offline scorer checks pressure and a guard attestation. Independent review of raw monitor coverage, allocation, flags, identity, deadlines and cleanup remains necessary.

## Private input and scoring

Run `python3 scripts/q4/nap_screen.py SCREEN.jsonl` offline. Write one object per launch in order. The [synthetic tests](../../../scripts/q4/test_nap_screen.py) illustrate the schema. Existing response logs alone lack CPU endpoints.

* `env` is the exact projection of the verified environment onto the [scorer settings](../../../scripts/q4/nap_screen.py), with string values. Record integer `slots`, `pinned_mib`, `clk_tck` and boolean `guards_ok`. Only attest after independent guard review.
* `preflight` contains seconds, memory_some_us and io_some_us. `rows` contains the four repeat_decode records with request pressure deltas. Record absolute monotonic `origin_s` on one boot. All request and CPU read times are relative to that origin.
* Read the server process /proc/PID/stat immediately before the first measured request and after the third stream completes. For `before` and `after` record monotonic begin_s and end_s around the read. Keep each outer boundary within 100 ms of its request. Record integer pid, start_ticks (field 22), utime and stime (fields 14 and 15). Parse after the final closing parenthesis of comm. Verify process lifetime and same PID and start ticks across reads. Each launch needs a fresh identity.
* CPU ms/token = 1000 × (Δutime + Δstime) / (CLK_TCK × 1152). This covers server threads during prefill, decode, streaming and gaps, excluding warmup, startup, client and monitor processes. The host reports SC_CLK_TCK = 100. Each field advances in 10 ms units. One tick contributes 0.00868 ms/token. Under truncation, each field delta has less than one tick of quantization error, giving less than 0.01737 ms/token per arm and 0.03473 per contrast. Read timing, accounting lag and unrelated activity add uncertainty beyond rounding.

Report both 100 minus 150 contrasts (arm 2 minus 1 and 3 minus 4), all six matched prompt differences and CPU cost. Negative decode deltas favor 100. Mixed signs or ties are inconclusive. Flag a CPU increase beyond the rounding bound separately even if decode improves. Two pairs cannot justify a default change or a claim about untested prompt orders.

## Review requirements and clock binding

Record absolute monotonic `launch_s` immediately before process creation and `cleanup_s` after verified resource release. Bracket the wall clock `origin_wall` with monotonic reads at client origin within 1 ms. Pair each request's wall start with its monotonic start. The scorer requires wall time within 10 ms of origin_wall + start_s, strictly separated wall intervals, and a wall-minus-monotonic offset stable within 50 ms across the series. It enforces both absolute deadlines, strict CPU brackets and nonoverlapping launch lifetimes. These checks catch accidental replay and clock discontinuities. Independently retain the raw record of each process and request because consistent timestamps alone cannot authenticate evidence.

The verdict requires all six matched prompt deltas to be strictly negative for 100 or strictly positive for 150. Any tie or mixture is inconclusive even with favorable arm means. Each contrast independently flags an increase of at least four integer CPU ticks, since the rounding uncertainty is strictly below four. Keep this cost visible regardless of the decode verdict.

The [review-only collector and monitor](../../../scripts/q4/nap_collect.py) have no launch command or live transport. The [tests](../../../scripts/q4/test_nap_collect.py) inject synthetic rows, clocks, process records and telemetry. Before a live run an independent supervisor must provide the following.

1. Verify exclusivity, manifest, profile, idle slot and server PID/start ticks. Start Monitor before creating the process. Supply an absolute deadline equal to the earlier arm or series cutoff. Its sample callback must persist raw timestamps and fresh CPU/GPU temperatures, AC status, foreign compute detection, thermal slowdown, throttle count and free MiB. Fail closed on unreadable sensors. The abort callback must stop the owned attempt immediately. Monitor checks sample completion gaps up to one second. An independent watchdog must also interrupt blocked sampling, requests and cleanup, including the 120-second client limit.
2. Call collect after readiness with a bounded private SSE request callback, allocation verifier and durable private save callback. The collector checks live SC_CLK_TCK and reads the process identity with each CPU sample, including around warmup. It checks pressure and exactness on each returned row before proceeding. A failed check must propagate to the supervisor, stop the series and preserve partial artifacts. Keep unrelated clients out of the CPU window.
3. Keep monitoring through exit and resource release, then call finish. Attach the launch and cleanup times, verified environment projection and reviewed guard attestation to the returned arm. Check clock continuity between arms before continuing. A collector return alone cannot authorize another launch. Hardware integration, stop latency and raw evidence still require independent review.

The collector now requires an `arm_deadline` callback. It must synchronously install the absolute monotonic origin + 120 s cutoff in an independent watchdog before warmup. The watchdog must already cover startup and preflight. Each monitor sample must include `sampled_s`, a mapping from each sensor field to its own monotonic observation time within the current poll. Consecutive observations of each field must be at most one second apart. Never timestamp cached values as fresh. The collector rejects zero aggregate measured CPU ticks before returning. A failed attempt stays invalid even when a subsequent recovery observation succeeds.

## CPU rehearsal findings

A private supervised CPU fixture exercised authenticated IPv4 loopback with real hardware telemetry and synthetic SSE content, CPU totals and allocation evidence. The server accepted four requests on success and one each on a stalled response and disconnect. Dispatch and server acceptance counts agreed. In all three cases the owned child exited, the listener closed and the PID was absent from the GPU compute list. A separate 16-poll telemetry check measured 141.64 ms median read duration, 152.96 ms maximum and 553.14 ms maximum same-sensor gap with 400 ms sleeps. This short idle observation cannot predict cadence under inference load.

In the fault rehearsal the supervisor signaled the owned process through its PID handle before joining the worker. With a scaled 200 ms client cutoff the signal came about 210 ms after rehearsal start. A persistent sensor stall triggered the signal at about 1.01 s and remained classified as lost coverage after a separately bounded recovery check. The recovery check retained the previous sample time. An unrelated child remained alive. The [portable transport tests](../../../scripts/q4/test_nap_transport.py) cover authenticated delivery, rejection and zero dispatch after a failed guard. These tests do not certify live model readiness, load-time sensor latency or the process launch configuration. No model was loaded.

### Dispatch and readiness review

The collector now requires a transport callback immediately before sending each POST, after the supervisor grant, connection and listener checks. It rechecks monitor health and elapsed time since the CPU read began. Store the callback time relative to client origin as `send_s`. The scorer requires start_s ≤ send_s < end_s and measures the first measured request's 100 ms CPU bracket through send_s. This timestamp precedes the HTTP library call and cannot establish kernel transmission time.

A follow-up CPU rehearsal exercised the private adapter with real sensor polling and a synthetic authenticated server. The supplied guard and monitor both ran. Guard rejection and a 130 ms verification delay each resulted in zero sends. Invalid allocation evidence, a stalled stream and a disconnect stopped at one send each. The successful arm sent four. Each case verified key removal, process exit, listener closure and absence of the CPU fixture PID from the GPU compute list. The fixture used simulated CPU totals, preflight timing and allocation records. Offline checks of both sleep profiles verified the two shard hashes, executable and library manifest, loader resolution and command settings. No model process was started. Loaded sensor cadence, actual device memory release, runtime mappings and model readiness remain unverified.

### Series review gate

The offline scorer validates completed arms in order via `summarize_prefix`. Automated checks on pending records require `pending=True` and leave guards_ok false. The CLI still requires four independently attested arms before returning a verdict. Retain the original private records separately.

The private wrapper checks lease ownership throughout sampling, fixes the command settings and file identities across launches except for the requested sleep and per-arm credential path, and checks raw guard evidence before advancing. A final bounded observation after key deletion and release verification uses the prior sensor timestamps. Lost coverage invalidates the series. Synthetic checks exercised a complete four-arm sequence and stopped before a second attempt on missing evidence, changed settings or lease replacement. An intentionally delayed cleanup exceeded its remaining sample budget and was rejected. An authenticated CPU fixture exercised final sampling with hardware telemetry. These checks do not establish loaded cadence or performance.

## Live attempt stopped during loading

The first 150 µs arm stopped during model loading, before authenticated readiness, preflight or warmup. The watchdog signaled the owned process about 21.38 seconds after the supervisor granted startup. At that point the oldest observation in the last complete sensor poll was 1.005 seconds old, exceeding the one-second coverage limit. Across 43 complete polls, the highest recorded CPU and GPU temperatures were 69 °C and 55.12 °C. Those readings cannot establish conditions in the missing interval or explain the stall.

The initial one-second wait for process exit timed out. The credential was removed and the lease stayed reserved. Subsequent independent checks twice found no server process, no listener on the test port, no GPU compute process and 7790 MiB free. The lease was then cleared. Recovery did not restore continuous coverage.

Zero POSTs were dispatched. The three remaining arms were skipped, with no retry or partial score. No comparison of sleep durations or CPU costs is available for this profile. Keep the current setting unchanged. Before any future series, isolate per-sensor latency during loading and verify bounded cleanup independently while retaining the same guard limits.

### Offline sampler delay review

The last completed poll spent **224.88 ms in the GPU telemetry query phase**, up from a 58.63 ms median over the preceding 42 polls. The supervisor received that poll with **249.93 ms already elapsed** on its oldest reading. The one-second watchdog uses the observation time, so only 750.07 ms remained. The [monitor](../../../scripts/q4/nap_collect.py) waits 400 ms after a poll before polling again. That left at most about 350 ms for the next poll, including scheduling, lease checks, two sequential GPU queries and delivery. Each query had its own 350 ms subprocess timeout. Those individual timeouts cannot guarantee the overall deadline.

| Elapsed interval (ms) | Earlier median | Earlier maximum | Final completed poll |
|---|---:|---:|---:|
| AC read start to GPU query start | 1.82 | 5.45 | 1.97 |
| GPU query start to compute-list query start | 58.63 | 99.82 | 224.88 |
| Compute-list query start to record timestamp | 22.82 | 76.49 | 22.86 |
| Record timestamp to supervisor receipt | 0.22 | 1.37 | 0.22 |
| Oldest observation to supervisor receipt | 85.18 | 132.70 | 249.93 |

The table pairs each of 43 complete sensor rows with its corresponding supervisor receipt in order. Each interval uses monotonic timestamps. The query phases include process creation, scheduling and parsing. The record timestamp precedes the private file write. Across 42 transitions the largest gap from a record timestamp to the next AC read start was 401.47 ms. The completed evidence therefore locates the largest final increase in the first GPU query phase. It cannot identify what blocked the next poll. No subsequent phase start or timeout was recorded. The 1,004.62 ms signal age includes watchdog detection latency.

**Next engineering step.** Preserve the one-second cutoff. Log phase starts and ends independently of completed rows, schedule from the oldest observation and cap each blocking call by the remaining shared budget. Exercise a slow first query followed by a stalled second query in a CPU fixture before considering another live series. Keep termination and later resource recovery as separate events.

**Recovery evidence.** The original supervisor log ends at worker join. A separate redacted observation at 18:22:53 UTC on 2026-12-28 confirmed no server process, listener, GPU compute process, credential or lease, with 7790 MiB free. This later snapshot cannot establish the precise exit time or fill the telemetry gap.

### Offline deadline-aware sampler prototype

The [prototype](../../../scripts/q4/nap_sampler.py) schedules the next poll for 400 ms after the oldest observation in the last accepted row. It skips sleep if already past that target. The expiry stays at the earlier of that observation plus **one second** and the outer deadline. The first poll starts its budget at sampler creation. No phase resets the budget. Each GPU query gets at most 350 ms and every phase must finish before the shared cutoff. Only a fully validated and delivered row advances the reference time.

* Replaying the four rounded final phase durations above at higher precision (1.9717, 224.8835, 22.8611 and 0.2164 ms) gives a 249.9327 ms receipt age. The next wait falls to 150.0673 ms. The next poll starts with 600 ms available, compared with 350.0673 ms under a fixed post-poll delay.
* With an injected 1.9717 ms host phase and 340 ms first GPU query, the compute-list query gets at most 258.0283 ms. A simulated 300 ms return is rejected. The test clock deliberately advances past the deadline to exercise late-return handling. A separate CPU-only test blocks the GPU callback on an event and verifies the watchdog reports the active phase before the test releases the worker.

Run `python3 -m unittest discover -s scripts/q4 -p 'test_nap_sampler.py'` from the repository root. The tests use injected values only. The sampler records phase starts, ends and terminal failures in memory. A failed poll invokes the supplied abort callback and prevents another poll. Persist these records in an independent supervisor before any live integration. A timed-out Python worker may continue until its callback returns. The caller still needs independent termination, cleanup and coverage checks. A higher polling frequency can itself add load. The prototype leaves the live monitor unchanged and cannot establish whether the original missing poll would have completed.

### Disposable worker cleanup rehearsal

The [CPU-only subprocess tests](../../../scripts/q4/test_nap_worker.py) accept one complete poll, then block the GPU query on a pipe or delay delivery for five seconds on the second poll. The parent enforces expiry independently of the child. The abort callback records the failed phase before killing the owned worker and allowing one second for a bounded join. Both tests confirmed worker exit, removal from active children and return of the blocked reader thread. A further poll was rejected in both cases.

The prototype now validates a candidate poll separately. Only on-time delivery commits its sensor timestamps and coverage origin. On either fault the previous accepted state survived unchanged. The one-second coverage deadline still applies during delivery. Reproduce with `python3 -m unittest discover -s scripts/q4 -p 'test_nap_worker.py'`.

The disposable worker has no descendants. This rehearsal cannot establish cleanup of an external query process tree, cancellation of an already committed side effect, or timely termination during an uninterruptible driver wait. The live supervisor still needs independent workload termination before waiting for sampler cleanup. A join timeout must retain the lease pending independent verification. No live adapter or model was exercised.

### Delivery acknowledgement contract

The [offline sampler](../../../scripts/q4/nap_sampler.py) passes a copy of the validated row and the remaining phase budget in seconds to `deliver(row, timeout_s)`. Return the Python boolean `True` only after the receiver confirms acceptance of that specific row. The adapter must match the acknowledgement to the current poll. Sending bytes, placing a record in a local queue or receiving a reply for an earlier poll is insufficient.

A negative or missing acknowledgement, any other return type (including integer 1), a transport exception or a late reply terminates the sampler. The first failure records the delivery phase and exception class, invokes the abort callback once and propagates the error. No retry is allowed. Accepted sensor timestamps and the coverage origin remain unchanged. A lost acknowledgement can leave the receiver's state unknown even if it stored the row. Retain that ambiguity in the evidence and never use the unconfirmed row to renew coverage.

The [injected cases](../../../scripts/q4/test_nap_sampler.py) cover first-poll rejection and failure after one accepted row, including broken pipe, EOF and timeout. The [subprocess double](../../../scripts/q4/test_nap_worker.py) forwards its acknowledgement to the sampler. Live receiver correlation and durable storage remain outside these tests.

### Supervisor acknowledgement gap

**The private supervisor used for the stopped attempt cannot confirm a persisted sample before renewal.** The adapter appends and closes a raw sensor record before monitor validation. It checks the write length but does not sync the file. After validation the worker sends a one-way freshness message containing the oldest observation timestamp and the throttle baseline. The parent checks chronology and immediately advances its coverage timestamp. It receives neither the full row nor an acceptance receipt. The later evidence audit runs after the arm. The existing request/reply helper checks the operation name only and is unused for freshness.

For integration, bind every poll to a fresh per-launch session, increasing sequence and digest of the exact sample packet including observation timestamps. Use a dedicated telemetry channel or one dispatcher so concurrent control replies cannot be consumed by the wrong reader. Reject mismatched, duplicate, late and negative replies. The authoritative supervisor must verify the row and persist the matching acceptance record before it advances coverage. Budget that work against the previous oldest timestamp plus one second and the outer cutoff. Keep a separate watchdog able to terminate the owned workload while storage or transport blocks. Record receipt and actual renewal separately because a late write can survive a rejected poll.

The [CPU-only contract test](../../../scripts/q4/test_nap_ack.py) uses a synthetic receiver and a temporary journal. It verifies the previous origin is still current at file sync, reads back the accepted bindings and rejects a stale first reply, wrong session, wrong digest, negative status, simulated sync error and late acknowledgement. All six failures leave the accepted monitor and coverage origin unchanged. Run `python3 -m unittest discover -s scripts/q4 -p 'test_nap_ack.py'` from the repository root. This example does not test a live channel, receiver authentication, crash recovery or filesystem durability across power loss. The private supervisor remains unchanged.

### Independent persistence watchdog rehearsal

The [CPU-only fixture](../../../scripts/q4/test_nap_persistence.py) places the disposable workload and journal writer in separate spawned processes. The parent owns termination. Workload control replies and telemetry receipts use separate pipes. The first packet receives a matching post-sync receipt and an explicit renewal. Coverage advances to the oldest observation, preserving the one-second deadline.

The second write pauses after flush and before file sync. The control reply cannot satisfy the pending telemetry receipt. At expiry the parent signals and reaps the workload while the writer remains blocked. Only then does the test release the writer to force a late sync. Replay reads the saved events and journal and finds **two synced rows, one accepted renewal**. It rejects an attempted renewal after abort, a late renewal even with the abort event omitted, and a mismatched receipt.

Run `python3 -m unittest discover -s scripts/q4 -p 'test_nap_persistence.py'` from the repository root. The gate simulates blocked persistence without inducing a kernel stall. The fixture writes the event log after cleanup. Live integration still needs independently retained termination and acceptance evidence, bounded handling of partial pipe messages, and cleanup of any stuck writer or descendants. A file sync alone cannot certify process lifetime, power-loss recovery or live timing. No change was made to the live supervisor.

### Partial reply and stuck writer limits

The first rehearsal assumed that a readable control pipe held a complete message. A blocking receive after a readiness check can still wait for the rest of a frame. The [follow-up fixture](../../../scripts/q4/test_nap_persistence.py) uses a local socket pair, nonblocking reads and one absolute cutoff across header and payload. It caps payloads at 4096 bytes and rejects EOF, zero length and oversized frames.

With 200 ms left on a synthetic one-second budget, a writer sent either one header byte or a complete header and two of twelve payload bytes, then slept. Both cases expired without a complete reply. The parent signaled and reaped the disposable workload before killing and reaping the still-blocked writer. Complete framing alone never authenticates or accepts a sample. The live control channel still uses a different protocol. Its integration needs bounded sends and receives, validation of the complete receipt, independent watchdog coverage and a retained lease if any exit cannot be verified. Sleeping children do not reproduce uninterruptible filesystem or driver waits.

The send rehearsal uses a deliberately oversized 1 MiB synthetic request and a 4096-byte requested socket send buffer. An unread peer and a peer that drained once at 150 ms both left a strict prefix on the wire at the original 300 ms cutoff. The latter allowed further progress without resetting the deadline. A separate round trip passed one deadline through send and receive and rejected a retry after expiry without emitting another byte. These checks cover both directions in the CPU socket fixture only. Discard a connection after a partial send to avoid interpreting a retry as the tail of the old frame. The 100 ms scheduling tolerance in the test grants no extra coverage.
