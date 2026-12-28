# Qwen4 performance decisions on the 8 GiB SM75 laptop

See the [cold prefill review](prefill-review.md) for the fixed-budget comparisons and trace limits.

Keep defaults unchanged. For long, uncached answers, the strongest measured option is a session with `TURINGSERVE_Q4_PROJECT=2`. For repeated lookups on one table, the largest first-visible gain came from changing when the client starts reuse. These recommendations answer different latency questions. The rankings reflect confidence in the workload-specific action.

Scope is the two-shard Qwen4-35B-A3B-UD-Q2_K_XL [installed configuration](identity.json), CPU expert offload and a single active slot. Installed source ancestry remains incomplete. The later isolated CUDA build has separate evidence.

| Rank | Workload and action | Measured evidence | Limit |
|---|---|---|---|
| 1 | For 384-token uncached decode, try mode 2 against stock 0 for one supervised session. | [Six contrasts](cross-abba.json) across two launch directions favored 2. Throughput rose 3.55–5.32% for lighthouse, 2.27–4.00% for cloud guide and 2.81–3.25% for library code. All 12 measured outputs matched and passed pressure gates. | Fixed prompt order and both inner launches on mode 2. One excluded warmup exceeded pressure limits. No sustained or general quality claim. |
| 2 | For closely related table lookups, use two checkpoints, open with reuse off and enable it on follow-ups. | [First order](opener1.jsonl) and [reverse](opener2.jsonl) both restored 442 versus 13 tokens at 48 rows. First visible text on the switch took 842 versus 3608 ms and 906 versus 3547 ms. All 60 answers across sizes matched. | The unrelated follow-up favored always-on reuse. Some controls and one small-table switch were contended. The sequence repeated item 34 without returning to 17. |
| 3 | For cold 48–80 row prefill, retain physical microbatch 128 over 64. | [Fixed-budget comparisons](README.md#fixed-budget-repeat-in-reverse-launch-order) favored 128 in all four eligible pairs across two orders. | Four of eight pairs were excluded. Only one eligible pair covered 80 rows. |
| 4 | Retain split expert pools at the tested equal cap. | [Counter evidence](README.md#paired-counter-results) showed 42.9% fewer logical payload bytes and 42.8% fewer misses across two eligible positions. | Only one separate timing pair qualified (+6.0%). Physical bandwidth and repeatable speed gains remain unknown. |

For rank 1, use the [session settings and rollback](README.md#session-only-reproduction-and-rollback). The tested allocation was 10,920 expert slots at 4500 MiB. Stop the process and remove overrides to return to ordinary settings. For rank 2, restore the original client flags when the table session ends. A changed answer or failed safety guard ends the comparison.

### When does mode 2 help the client?

**For long responses, the archived advantage appeared at completion.** Across six historical comparisons, PROJECT=2 finished 198–455 ms earlier over 384 tokens. First visible text improved in three comparisons and regressed in three. For library code the first text arrived slightly later in both orders. There is no basis here to select mode 2 for short answers or faster first text.

| Fixture | First text saved AB / BA (ms) | Completion saved AB / BA (ms) | Completion reduction AB / BA |
|---|---:|---:|---:|
| Lighthouse | 3.8 / 7.7 | 455 / 310 | 4.77% / 3.29% |
| Cloud guide | 15.2 / −7.6 | 374 / 198 | 3.76% / 2.01% |
| Library code | −2.7 / −7.4 | 305 / 261 | 2.92% / 2.49% |

Positive values mean less time with mode 2. AB subtracts B1 from A1 and BA subtracts B2 from A2. Client completion uses monotonic end minus start for each streamed request, excluding process startup and warmup. First text is part of that interval. The [server decode comparison](README.md#cross-prompt-replication-results) uses a different clock and denominator.

The reader reports server prompt time and the unattributed residual (client time to first visible text minus server prompt time) under `saved_ms.prompt_ms` and `saved_ms.residual_ms`. Both use A minus B. Across six contrasts, mean first-text savings of 1.495 ms split arithmetically into 1.929 ms of prompt savings and −0.435 ms of residual savings, rounded independently. In the AB library comparison, first text arrived 2.716 ms later despite 1.654 ms less server prompt time. The 4.370 ms increase in the residual cannot identify a cause because the clocks cover different intervals.

All 12 measured requests passed their pressure bands. **Neither adjacent launch pair qualifies under the stricter retrospective filter.** B1 exceeded both bands during warmup and B2 needed a second preflight. Keep the fixed-order results descriptive and the default unchanged. No short-response crossover or rotated-order conclusion follows.

To reproduce with the private trace-off archive, run `python3 scripts/q4/cross_latency.py ROOT` where ROOT contains crossA1, crossB1, crossB2 and crossA2. The [reader](../../../scripts/q4/cross_latency.py) checks the fixed references, mode, timing and recorded pressure windows. It does not establish runtime provenance. No staging diagnostics enter this comparison.

## Regressions and unresolved questions

* **Avoid blocking CUDA waits.** [B2 versus A2](README.md#results) fell from 39.801 to 37.682 decode tokens/s, about 5.3% slower, with higher temperatures. B1 was contended.
* **Keep the combined projection result intact.** [Inline versus stock](slot-abba.json) favored inline in five qualifying contrasts but lost one cloud comparison to I/O pressure. [Pairing versus inline](inc-abba.json) reversed direction on library code and lost one cloud comparison. These studies cannot assign the combined gain to either component.
* **Leave pool sizes and pacing alone.** [Pool redistribution](README.md#equal-byte-allocation-sensitivity-on-the-older-route-trace) had mixed simulated effects below 0.2% in magnitude. [Repeated decode](README.md#repeat-after-cooldown) showed no consistent position slowdown. An idle gap was not tested.
* **Keep correctness separate.** The [uncached coding baseline](coding1.jsonl) chose C instead of B before any reuse. Visible hash matches on the library prompt do not resolve that failure.
* **No alternating-session conclusion.** The installed renderer returned 404 before generation. The [isolated smoke](https://github.com/kiraboshi/TuringServe/blob/151ddbabf2613cd512fc6b2aeed5da2548624303/docs/evaluation/q4-hybrid/route-sm75.md) verified six input pairs. The [isolated alternating series](https://github.com/kiraboshi/TuringServe/blob/151ddbabf2613cd512fc6b2aeed5da2548624303/docs/evaluation/q4-hybrid/alternating-sm75.md) passed two cold references and stopped before the first comparison at 4.300188% I/O pressure. Neither run demonstrates checkpoint survival through a return or displaced-branch recovery from RAM.

## Rotated prompt test, stopped during warmup

**Does mode 2 still improve uncached decode when prompt position changes?** Every earlier cross-prompt launch ran lighthouse, cloud guide, library code in that order. Prompt reuse was disabled, but previous prompts could still affect expert residency. Change the sequence while preserving the same three reference hashes.

1. Use two blocks of four fresh private processes. Run cloud guide → library code → lighthouse in block one and library code → lighthouse → cloud guide in block two. Each block uses modes 2, 0, 0, 2 so the candidate occupies the outer launches. Pair adjacent launches within each block. Report the two rotations separately. The original sequence is historical context only.
2. Freeze the installed identity, original warmup and sampling parameters, split cap, 10,920 slots, trace-off settings and zero prompt reuse. Bind references and prompt counts to fixture identity independently of position. Validate the reordered scorer offline first. Bound the study to eight warmups and 24 measured responses with no retries. Use the [existing process guards](README.md#session-only-reproduction-and-rollback), exclusive lock and cleanup checks. Require strict unrounded memory and I/O PSI some below 1% and 2% respectively on preflight, warmups and measured requests.
3. Compare server decode ms/token within each pair and report first-visible and wall time separately. Require all 12 paired contrasts to favor mode 2, exact visible hashes, matching token counts and clean guards for a positive screen. Stop on a failed gate. Mixed directions or missing pairs leave the claim unresolved. Even a pass covers these rotations only. Nonlinear launch drift, unseen prompts and pairing attribution remain open.

The initial review was offline. The later guarded run below left defaults unchanged.

### Frozen rotation preflight and scoring contract

The frozen plan keeps the installed profile and the isolated route experiment separate. The [offline scorer](../../../scripts/q4/rotated_project.py) accepts one root with the eight fresh launch directories below. No historical launch can fill a missing arm.

| Directories in time order | PROJECT | Measured fixture order after the lighthouse warmup |
|---|---|---|
| r1_1, r1_2, r1_3, r1_4 | 2, 0, 0, 2 | Cloud guide, library code, lighthouse |
| r2_1, r2_2, r2_3, r2_4 | 2, 0, 0, 2 | Library code, lighthouse, cloud guide |

Before any future launch, independently review the scorer and validate the client against synthetic responses. Acquire the exclusive lock, verify the installed manifest, reserve private loopback port 1248, check AC, no competing compute PID, CPU below 79 °C, GPU below 65 °C and more than 7000 MiB free. Use the linked session profile with tracing off and change only PROJECT. Verify flags, process mappings, startup and monitored safety limits independently for each arm. Check allocation after warmup and require identical capacity. Retain private sample logs and confirm process exit and resource release between arms. Abort on a failed gate and preserve partial evidence. No replacement runs.

Each directory must contain these private inputs.

* `env` contains one effective setting per line. The scorer checks PROJECT, Q4_POOLS=1 and EXPERT_CACHE_MB=4500 under the TURINGSERVE prefix.
* `preflight.jsonl` contains exactly one observation after readiness and before warmup. Record monotonic `seconds` of at least five and integer `memory_some_us` and `io_some_us` counter deltas. Historical percentage-only logs cannot be substituted.
* `results` contains four JSON lines in [repeat_decode](../../../scripts/q4/repeat_decode.py) format. Use fixture indices (1,2,0) then (2,0,1), with counts (56,52,59) indexed by fixture. Position zero is always the original 16-token lighthouse warmup. Require zero cache, exact prompt and output hashes, complete streams and 384 generated tokens per measured request. Apply strict pressure limits to preflight and every request immediately. The existing stream collector alone does not enforce these limits.

Run `python3 scripts/q4/rotated_project.py ROOT` offline. The scorer rejects incomplete inputs, shared evidence files, overlapping request windows and failed preflight or response checks. Each block compares launch 1 minus 2 and 4 minus 3 at matched positions. Negative decode deltas favor mode 2. A tie or reversal makes the set inconclusive. First-visible and wall-time differences remain descriptive. A passing score still requires independent verification of identity, thermal samples, allocation, exclusive ownership and cleanup.

### Timing and immediate stop checks

The [single-arm client](../../../scripts/q4/rotated_client.py) accepts the arm name, private port, output stream and one preflight observation. It checks that observation before contacting the server. The collector flushes each parsed row before invoking the scorer's validator synchronously. A failed warmup hash, pressure limit or impossible duration raises before the next POST. The external runner remains responsible for the actual preflight measurement, monitoring, allocation and cleanup. Synthetic tests mock the transport and parsed responses.

The server records `predicted_ms` from a microsecond clock divided by 1000. Compare it to `1000 × (end_s − start_s)` with a 0.001 ms allowance for clock precision. Across 68 archived timed, cross, incremental and inline rows including warmups, the smallest client duration minus server decode duration was 594.755626 ms. The largest absolute difference between `predicted_ms × predicted_per_second / 1000` and predicted tokens was below 6 × 10⁻¹⁴ tokens. These checks establish historical units. They do not substitute for new launch evidence.

### Rotation stop record

The first launch (r1_1, mode 2) passed the 5.001464333-second readiness gate with 3,205 µs of memory stalls and 12,031 µs of I/O stalls. The original lighthouse warmup matched its reference hash with 56 evaluated tokens, zero cached and 16 generated. The subsequent row check stopped collection immediately.

| Warmup interval | Memory PSI some | I/O PSI some |
|---|---|---|
| 1.443758703 s | 47,297 µs (3.275963%, fails <1%) | 21,546 µs (1.492355%, passes <2%) |

One slot check and one authenticated completion were issued on private loopback. UI and lab were disabled. The installed executable and mapped libraries matched the reference manifest. Tracing was off. The allocator reported 10,920 slots, 4498.8 MiB allocated, 5415.2 MiB free beforehand and 12,656 MiB registered.

The 38 samples showed no throttle increment. Two fell inside the warmup. A 6.003-second gap during model loading exceeded the runner's 3.5-second retrospective coverage limit. That check normally runs after a complete arm and was identified separately during offline review of this partial run. Guard coverage is incomplete for that interval. The server exited with code zero, and key, port, process and lock cleanup were verified.

**No measured responses or paired contrasts.** The warmup pressure failure ended the series without a retry. No rotated prompt was submitted. The fixed-order results above remain the only evidence for the three-prompt mode 2 versus 0 comparison.

### Pressure eligibility across projection runs

A clean final preflight did not guarantee a clean warmup. Across the four completed trace-off series, 12 of 16 launches passed their first window and all 16 passed their last. Nine warmups and 48 of 52 measured requests passed. Only seven launches passed on the first window, warmup and every measured request. No four-launch block cleared all three stages under that stricter retrospective rule.

| Series | First preflight | Final preflight | Warmups | Measured requests | All stages on first attempt |
|---|---:|---:|---:|---:|---:|
| Repeated lighthouse 0220 | 4/4 | 4/4 | 3/4 | 14/16 | 2/4 |
| Three prompts 0220 | 3/4 | 4/4 | 3/4 | 12/12 | 2/4 |
| Pairing increment 1221 | 3/4 | 4/4 | 1/4 | 11/12 | 1/4 |
| Inline only 0110 | 2/4 | 4/4 | 2/4 | 11/12 | 2/4 |
| Stopped rotation, first launch only | 1/1 | 1/1 | 0/1 | None attempted | 0/1 |

The approximate startup interval runs from the last prelaunch sample to the last sample before warmup, including model loading and preflight waits. All 16 historical intervals exceeded both thresholds. These sampled intervals overlap preflight and were never eligibility gates. The rotation audit lacks equivalent startup PSI counters. Its monitoring gap remains a separate limitation.

For the completed series, five of 21 preflight windows failed before a later pass. Of seven failing warmups, three exceeded only memory and four exceeded both limits. Of four failing measured requests, one exceeded only memory, two only I/O and one both. The stopped rotation adds one memory-only warmup failure. These are system-wide stall observations and cannot identify a responsible operation.

Reproduce the [aggregate and per-arm classifications](projection-pressure.json) with `python3 scripts/q4/projection_pressure.py ROOT`, where ROOT contains the original private night and rotation1 directories. Historical preflights use archived percentages. Requests and the rotation preflight use counter deltas divided by elapsed time, requiring memory below 1% and I/O below 2% before rounding. Counts are per request, not paired contrasts. The breakdown preserves the earlier studies' measured-row decisions and explains why their results cannot guarantee completion under the newer stop rule.

### Retrospective sensitivity and host reads

**Historical acceptance.** The four completed studies allowed preflight waits, excluded warmups from timing and compared eligible measured rows at matched positions. Under those rules the fixed-order three-prompt mode 2 versus 0 study retained all six comparisons.

**Stricter retrospective filter.** Require both launches of each original adjacent pair to pass the first preflight, warmup and every measured row. Do not form new pairs across launches. Only slotB2 and slotA2 survive among eight pairs. That is one direction of inline mode 1 versus stock 0. It cannot independently validate mode 2 or establish a two-direction inline effect. This sensitivity analysis leaves the historical scores intact.

**Host-cache evidence.** The [process read breakdown](projection-reads.json) uses the 16 completed projection launches. Run `python3 scripts/q4/projection_reads.py ROOT` on the same archive as the pressure breakdown. The stopped rotation has no corresponding process read samples.

* From the first available server process sample to the last before warmup, process `read_bytes` increased by 1.77–14.08 GiB per launch. These intervals include startup and readiness waits, omit any earlier reads, and have 12–30 samples each. The largest gap was 3.76 seconds.
* Between the last sample before warmup and first sample after it, 12 of 16 intervals recorded increased reads, ranging up to 20.05 MiB. All 16 brackets overlapped the next measured request. Sampling extended 0.21–0.98 seconds before warmup and 0.02–0.93 seconds past it.
* Nine warmups contained only one timestamped process sample, yielding no internal delta. Seven contained two. Three of those seven showed a positive partial delta. Sample timestamps precede collection of the process counters. Neither a positive nor a zero delta isolates the warmup, a specific file or a particular expert miss.
* The archive contains process `io` and `statm`, with no process `stat` minor or major fault counts. System disk counters and PSI cannot fill that gap.

The largest observed read volumes occurred during startup. The evidence cannot establish that file-backed stalls limit decode or justify adding a host cache. A future diagnostic would need synchronized process byte and fault counters bracketing prefill and decode separately, plus file-level and miss-time evidence. Keep logical pinned transfers separate from storage reads.

### Optional Linux process counters for a separate diagnostic

Use `python3 scripts/q4/process_counters.py PID --seconds 1` only for an identified local diagnostic process. This reads two samples without signaling the target. The interval controls the sleep between samples. Keep the output private because it contains process identifiers and monotonic timestamps.

The collector holds one process directory open, checks PID and start time in clock ticks, and brackets every stat, io and stat read with monotonic nanoseconds. It uses process minor and major faults (fields 10 and 12) and start time (field 22), excluding child counters. Missing records, an exited process, identity changes, decreasing counters and overlapping or ambiguous read intervals fail the check.

The byte delta spans the two io observations. For each fault type the lower bound uses the second sample's first stat minus the first sample's last stat. The upper bound uses the outer stat reads. These bounds reflect asynchronous sampling. A zero value cannot exclude cache hits or prior reads. A positive delta cannot identify a particular file, operation or stall. For future attribution, record workload boundaries on the same monotonic clock and keep unrelated requests outside the observation interval. Do not mix this diagnostic with timed runs.

### Offline phase check and positive control

For a saved pair of samples, use a complete event list from the same monotonic clock. Each event has a unique phase label for the target, begin time and end time in nanoseconds. This synthetic example assumes the first sample spans 10–15 ns and the second spans 30–35 ns. The executable example is in [test_phase_boundaries](../../../scripts/q4/test_process_counters.py).

```python
events = [("setup", 1, 9), ("touch", 17, 25), ("cleanup", 36, 40)]
delta = phase_difference(before, after, "touch", events)
# Raises ValueError because a second event overlaps the observed interval.
phase_difference(before, after, "touch", events + [("other", 20, 22)])
```

The target must lie strictly between the complete samples. Other events must lie outside the entire observation envelope, including the reads themselves. Missing or duplicated targets, boundary ties and reversed intervals fail. This check cannot detect omitted activity.

Run `python3 -m unittest discover -s scripts/q4 -p 'test_process_counters.py'` on Linux for the synchronized control. A child reserves 8 MiB of private anonymous memory and waits for the parent to finish sampling. It touches each page, acknowledges completion and waits for the second sample before exiting. The test requires a positive lower bound on minor faults. It makes no assumption about exact counts or storage activity. This tests collection separately from model execution.

See the [paired projection dispatch and route layout review](paired-projection.md) for source assumptions, counter interpretation and [early versus late mode 2 decode costs](paired-projection.md#remaining-decode-cost-in-project2).
