# Shared-prefix opener experiment

Set `"shared_prefix_opener": true` only on the first cached chat request of a same-slot session where later questions edit the end of a long text prompt. Leave the field absent on follow-ups. Keep `cache_prompt` enabled throughout. The default is false.

With at least two checkpoints, a known user boundary and a non-SWA recurrent or full-rollback context, the server targets a second checkpoint at prompt length minus the smaller of batch and microbatch capacity. The target must clear the configured minimum spacing from the user boundary. Media and pre-think boundaries retain their existing policy. If the target checkpoint is absent, ordinary prompt-end handling still applies. The hint never authorizes reuse. Token matching and rollback rules remain unchanged.

For 570 and 922 input tokens with both capacities at 128, the candidate boundaries are 442 and 794. These are placement predictions. The opener can cost an extra prefill batch, and appended turns can lose prompt-end reuse.

Compare default and hinted openers in both orders on fresh slots with two checkpoints. Check actual saved and restored positions, visible output parity, first text and total opener-plus-follow-up latency. Include exact repeats, changed questions, edits immediately before and after the boundary, unrelated tables, short inputs and ordinary appended turns. Reject any restore past the common prefix. Compare with the existing uncached-opener policy separately.

## Immediate exact-repeat regression

Run `python3 -B -m unittest discover -v -s scripts/q4 -p 'test_opener*.py'` from the repository root with a C++17 compiler. All four tests passed. The CPU fixture extracts the server's opener, exact-tail and checkpoint predicates. It models two recurrent checkpoints, a framing boundary of 13, minimum spacing of 256 and a tail of 128. The second checkpoint represents the opener save or the prompt end. Each repeat starts from that pair before any changed question.

| Prompt tokens | Selected checkpoint, hint off | Selected checkpoint, hint on |
|---:|---:|---:|
| 397 | 13 | 13 |
| 398 | 13 | 270 |
| 570 | 13 | 442 |
| 922 | 13 | 794 |

At 397 tokens the target equals 13 + 256, so it fails the strict spacing test. An identical request has no remaining suffix and disables exact-tail rollback. In this fixture the end checkpoint has a minimum position of length minus one and fails the strict position comparison. Immediate append does allow exact-tail rollback.

Separate assertions check hint eligibility alone for request media, cached media, sliding-window attention, a pre-think boundary, disabled prompt caching, the default flag and one checkpoint. These cases make no prediction about restored length. In isolated source copies the fixture rejected a non-strict checkpoint position comparison, non-strict spacing and omission of the cache-enabled check.

The table describes synthetic checkpoint selection only. Actual cache counts, generated output and elapsed time require separate server evidence.

## R114 private experiment

This topic branch includes diagnostic logging of task-local token counts, the common prefix before reuse, cache and hint flags and disk snapshot state. It is an experimental build. The public Python files provide a collector for an existing supervised harness and an offline scorer. They do not launch a server or attest monitoring coverage.

The fixed comparison uses four fresh launches in hint-off, on, on, off order. Use one slot, 48 rows, two checkpoints, spacing 256, batch and microbatch 128, PROJECT=2, demand mapping, 150 µs routing pause and a fixed expert budget of 4500 MiB. Each launch has six requests. The first is an unrelated uncached warmup. The cached opener must reuse zero tokens. A changed lookup, its exact repeat and an appended chat turn follow. The last request is an unrelated control.

The primary measurement sums request wall times for opener, changed lookup, repeat and append. The secondary total omits append. Report each request's first content and wall time separately, including controls. CPU counters span opener through the unrelated control. Report adverse outcomes. Do not infer immediate repeat, immediate append, boundary edits or other sizes from this sequence.

The evidence reader requires a live checkpoint at restore time, replays invalidations and FIFO evictions, and bounds reuse by the pre-policy token prefix. For this recurrent text fixture it conservatively excludes a logged restore if checkpoint length, restored past and reported cached count differ. Exact tail reuse can occur without a checkpoint restore. Only score complete, separately attested copies. The original pending records remain unchanged.

The first attempt stopped after one completed baseline. The next process reached the listener but its five-second preflight recorded 963471 µs of I/O some pressure in 5.000100 s, above the strict 2% threshold. No hint-on request was dispatched. This is an exclusion with no paired result. Aggregate pressure does not identify the responsible workload.

Run the portable synthetic checks from the repository root.

```sh
python3 -B -m unittest discover -s scripts/q4 -p 'test_r114*.py'
python3 -B -m unittest discover -s scripts/q4 -p 'test_opener*.py'
```
