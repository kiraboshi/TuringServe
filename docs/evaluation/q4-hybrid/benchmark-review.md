# Benchmark review checklist

Run these offline checks from the repository root. The [collector tests](../../../scripts/q4/test_nap_collect.py) use synthetic evidence, the [transport tests](../../../scripts/q4/test_nap_transport.py) use local loopback and the [scorer tests](../../../scripts/q4/test_nap_screen.py) exercise ordering, units and failure cases.

```sh
python3 -m unittest discover -s scripts/q4 -p 'test_nap*.py' -v
```

Use the [mode 2 sleep protocol](nap-screen.md) for the thresholds below. Set workload-specific limits before applying this checklist elsewhere.

- [ ] **Freeze the comparison.** Record binary, library and model identities, settings, prompt order and output references. Change one variable. Use fresh processes in ABBA order and compare matched positions in both directions. Preserve failures. Never replace a failed arm.
- [ ] **Gate warmup.** Require five seconds of ready-idle pressure data. Check memory and I/O PSI some below 1% and 2% respectively at preflight, warmup and every request. Validate uncached counts, visible hashes, complete streams and allocation before advancing. Exclude warmup from timing. Visible equality leaves token and logit parity open.
- [ ] **Separate clocks.** Report server decode ms/generated token, first-visible latency and wall duration separately. Pair wall and monotonic readings. Record requested sleeps in µs and measured median and tail. [Host wakeup latency](nap-screen.md#host-sleep-granularity) can overlap GPU work. Never add enqueue and synchronization counters to infer decode time.
- [ ] **Account for CPU.** Verify PID and start ticks at both ends. Divide the change in user plus system ticks by live CLK_TCK, then multiply by 1000 and divide by measured tokens. Include prefill and streaming in the CPU window. At 100 Hz and 1152 tokens, flag a paired increase of four ticks or more. Report this cost even when decode improves.
- [ ] **Stop on lost coverage.** Monitor from before launch through key removal and release. Check every sensor timestamp, enforce a one-second maximum gap and arm an independent watchdog before warmup. On failure stop the owned process before blocking joins and send no further requests.
- [ ] **Prove release.** Independently verify process exit, listener closure, GPU client removal and key deletion even after telemetry expires. Retain the exclusive lock if release is uncertain. A later healthy sample cannot repair a coverage gap.
- [ ] **Review before scoring.** Keep raw profiles, mappings and guard records private. After independent attestation, run `python3 scripts/q4/nap_screen.py SCREEN.jsonl`. Require all six prompt differences to agree. A tie, reversal or partial series gives no winner.

**Live evidence still needed.** The CPU fixture cannot prove loaded sensor cadence, actual runtime mappings and allocation, sustained GPU memory recovery, or a latency and CPU benefit for the proposed mode 2 comparison.
