# Where PROJECT=2 saved time in Qwen4

In one ABBA block (0 → 2 → 2 → 0) on an RTX 2070 Super Max-Q, PROJECT=2 saved **1.190 seconds** of client time, or **2.28%**. About **1.148 seconds** of that saving came from shorter server decode time. The remaining difference changed sign across launch orders, so the result gives little reason to attribute the gain to faster prefill or client handling.

| Launch order | Client time saved | Estimated decode time saved | Remaining difference |
|---|---:|---:|---:|
| Mode 0 then 2 | 907 ms | 790 ms | 117 ms |
| Mode 2 then 0 | 283 ms | 358 ms | −75 ms |
| Both pairs | 1,190 ms | 1,148 ms | 42 ms |

The [archived 0015 results](https://github.com/kiraboshi/TuringServe/blob/e4013f9a1e2944ef1f2029bc73e8fd797d6bde0b/docs/evaluation/q4-hybrid/context1024-0015.md) cover two distinct padded 1,024-token prompts repeated in each process, giving four uncached requests per mode with 384 output tokens each. Client time includes only measured requests and excludes startup, warmup, cooldown and gaps between requests. Total client time fell from 52.161 to 50.971 seconds. For each pair, divide 768 by each mode’s reported decode rate and subtract mode 2 time from mode 0 time. The aggregate uses 1,536 tokens per mode. Published rates and times are rounded. The remainder includes everything outside reported decode and cannot isolate any one cause.

For the next offline comparison, separate changes in baseline speed from changes in mode 2 speed. In [R110](https://github.com/kiraboshi/TuringServe/blob/e4013f9a1e2944ef1f2029bc73e8fd797d6bde0b/docs/evaluation/q4-hybrid/r110.md), mode 2 reached 42.93–43.07 tokens/s, close to 43.00–43.20 in 0015. Mode 0 moved from 39.66–39.89 to 41.18–42.35. The smaller relative gain in 0015 therefore coincided with a faster baseline. Different prompts and runners prevent attributing that difference to context length alone.

This analysis uses completed runs only. The 128- and 768-output comparisons remain incomplete. No new benchmark ran.

## Cross-check and next target

The published prefill rates imply a saving of about 42 ms across 4,096 prompt tokens per mode. That accounts for the aggregate remainder within rounding. Counting it again as client overhead would double-count the same saving.

Prioritize per-token decode work for the uncached workloads tested in 0015 and R110. For known shared-prefix edits, investigate retaining the reusable checkpoint without displacing one needed by retries. Keep the opener hint opt-in. In the [checkpoint comparison](https://github.com/kiraboshi/TuringServe/blob/e4013f9a1e2944ef1f2029bc73e8fd797d6bde0b/docs/evaluation/q4-hybrid/r120p.md), editing one token before the checkpoint eliminated the extra reuse. In [session 14](https://github.com/kiraboshi/TuringServe/blob/e4013f9a1e2944ef1f2029bc73e8fd797d6bde0b/docs/evaluation/q4-hybrid/r123-id14.md), retries consumed roughly half the edit saving and reverse-order controls slowed by 3.70%, exceeding the 2% limit. The cause of the control slowdown is unknown.

## First decode question

How much time does the host spend waiting for expert IDs after the cache warms? In a [separate archived trace](https://github.com/kiraboshi/TuringServe/blob/e4013f9a1e2944ef1f2029bc73e8fd797d6bde0b/docs/evaluation/q4-hybrid/paired-projection.md), logical expert traffic fell 46.5% between the first and last 96 steps. Mean time across 40 ID waits fell only 8.6%, to 9.999 ms per step. That interval includes queued GPU work and synchronization. It cannot be treated as recoverable idle time.

The [earlier host sleep comparison](https://github.com/kiraboshi/TuringServe/blob/e4013f9a1e2944ef1f2029bc73e8fd797d6bde0b/docs/evaluation/q4-hybrid/nap-screen.md) provides a useful check. Reducing requested sleep from 150 to 100 µs saved about 0.24 and 0.21 ms per output token in two comparisons, while adding about 0.10 and 0.18 ms of CPU time per token. The earlier runs used different cache settings and prompts and lacked complete pressure evidence. Keep the current setting. Distinguish synchronization costs from cache traffic before choosing a change.

### What the counters can establish

The late-window average of 9.999 ms across 40 ID reads is about 250 µs per read. The trace has no separate queue timer. It counts requested sleeps without measuring their actual duration. Staging records host enqueue time, and logical payload measures requested data volume. Neither measures PCIe transfer time. Do not add the timers to estimate total decode cost or treat 250 µs as removable latency.

Separately, R110 process CPU usage fell from 18.85 to 17.08 and from 19.06 to 17.02 ms per token. Those reductions of 9.39% and 10.70% describe CPU consumption. They do not measure elapsed time saved.

## Decode time and CPU tradeoff

The [R110 per-request records](https://github.com/kiraboshi/TuringServe/blob/e4013f9a1e2944ef1f2029bc73e8fd797d6bde0b/docs/evaluation/q4-hybrid/r110-metrics.json) show lower decode time for all six matched comparisons. The smallest saving was 1.04 ms per generated token and the largest was 2.22 ms. Each request generated 384 tokens.

| Change | Decode time change, ms/token | Process CPU change, ms/token |
|---|---:|---:|
| R110 mode 0 to 2, 4,500 MiB | −1.773 / −1.995 | −1.771 / −2.040 |
| bd/be sleep 150 to 100 µs, 3,600 MiB | −0.239 / −0.205 | +0.095 / +0.182 |
| bi/bj sleep 100 to 50 µs, 3,600 MiB | −0.178 / +0.105 | −0.556 / +0.191 |

Each cell shows the two launch orders. Negative values mean less time. Only the R110 change reduced both measures in both orders. Both sleep comparisons used mode 2, but bi/bj also changed the library and convolution settings relative to bd/be. These comparisons cannot determine the best sleep duration for the R110 profile.

## How much of the edit saving did retries consume?

The hint let the edit reuse 442 tokens instead of starting over. Each retry restored only 442 of the 570 tokens restored by default. The table uses the published turn deltas from the [R122 pilot](https://github.com/kiraboshi/TuringServe/blob/e4013f9a1e2944ef1f2029bc73e8fd797d6bde0b/docs/evaluation/q4-hybrid/r122.md) and [R123 session 14](https://github.com/kiraboshi/TuringServe/blob/e4013f9a1e2944ef1f2029bc73e8fd797d6bde0b/docs/evaluation/q4-hybrid/r123-id14.md). Positive savings mean the hint was faster.

| Session and hint order | Edit saved | Retries cost | Share consumed | Edit saving after retries | Whole session saved |
|---|---:|---:|---:|---:|---:|
| R122 off then on | 3,108 ms | 687 ms | 22.1% | 2,421 ms | 3,072 ms |
| R122 on then off | 2,922 ms | 742 ms | 25.4% | 2,180 ms | 2,305 ms |
| R123 session 14 off then on | 2,763.20 ms | 1,359.98 ms | 49.2% | 1,403.22 ms | 1,422.79 ms |
| R123 session 14 on then off | 2,738.87 ms | 1,367.87 ms | 49.9% | 1,371.00 ms | 995.90 ms |

In session 14, all other turns combined saved 19.57 ms in the first order and cost 375.10 ms in reverse order. These totals include the controls and cannot isolate their contribution. The 3.70% reverse-order control slowdown independently blocks advancement. R122 was a separate pilot. Comparing these scripts cannot establish a general cost per retry.

## Can the same opener retain both checkpoints?

**Unproven under the existing budget.** R122 used two checkpoint slots and reported spacing of 256 tokens. The two useful positions, 442 and 570, are 128 tokens apart. Retaining both alongside the 13-token framing checkpoint would require a third slot. Keeping just the pair fits the count limit, but the published results do not show that the save policy permits that pair or that both survive until needed.

A later checkpoint at length 570 after an edit can contain different tokens. To establish coexistence, the evidence would need to identify both snapshots of the same unchanged opener before the retry, show which checkpoint the retry and edit each restore, and account for memory and eviction of the framing checkpoint. The measurements support keeping the current settings.

The [earlier two-checkpoint study](https://github.com/kiraboshi/TuringServe/blob/e4013f9a1e2944ef1f2029bc73e8fd797d6bde0b/docs/evaluation/q4-hybrid/README.md#L53-L66) recorded both positions 441 and 569 with 11,100 expert slots. It began with an uncached opener. All four reuse-enabled follow-ups restored 442 tokens and processed 128. The study did not show a retry restoring 570 followed by an edit restoring 442 in the same run. Recording both positions alone cannot establish that behavior.

## What changed in the decode path?

In the [published traces](https://github.com/kiraboshi/TuringServe/blob/e4013f9a1e2944ef1f2029bc73e8fd797d6bde0b/docs/evaluation/q4-hybrid/paired-projection.md#L67-L75), every mode recorded 40 ID reads and 120 operations entering the cache path per step. Two counters changed between modes 0 and 2. Inline tables rose from 0 to 120 and projection pairs from 0 to 40. Mode 1 already used 120 inline tables without pairing. Within one mode 2 lighthouse response, [mean staging enqueue time](https://github.com/kiraboshi/TuringServe/blob/e4013f9a1e2944ef1f2029bc73e8fd797d6bde0b/docs/evaluation/q4-hybrid/paired-projection.md#L110-L117) fell from 211.79 µs per step in the first 96 decode steps to 137.89 µs in the last 96. This comparison measures variation within a response.

The [component comparisons](https://github.com/kiraboshi/TuringServe/blob/e4013f9a1e2944ef1f2029bc73e8fd797d6bde0b/docs/evaluation/q4-hybrid/DECISIONS.md#L21) favored inline tables in five qualifying contrasts. Adding pairing gave mixed results on library code. A stricter retrospective filter left only one launch order of mode 1 versus mode 0. Treat the R110 speedup as a combined result. The evidence does not isolate the contribution of pairing.

### Component results by launch order

I recomputed the historical comparisons from the [inline results](https://github.com/kiraboshi/TuringServe/blob/e4013f9a1e2944ef1f2029bc73e8fd797d6bde0b/docs/evaluation/q4-hybrid/slot-abba.json) and [pairing results](https://github.com/kiraboshi/TuringServe/blob/e4013f9a1e2944ef1f2029bc73e8fd797d6bde0b/docs/evaluation/q4-hybrid/inc-abba.json). Each value is the higher mode’s decode time minus the lower mode’s in ms/token. A negative value favors the higher mode.

| Change | Launch order | Lighthouse | Cloud | Library |
|---|---|---:|---:|---:|
| Inline tables | 0 then 1 | −0.709 | Excluded | −0.513 |
| Inline tables | 1 then 0 | −0.647 | −0.674 | −0.445 |
| Add pairing | 1 then 2 | −0.200 | Excluded | −0.219 |
| Add pairing | 2 then 1 | −0.288 | −0.233 | +0.149 |

Cloud comparisons failed the I/O pressure check at 2.748% and 4.015%, respectively. Both studies reported inconclusive results. Under the stricter retrospective filter requiring clean initial preflight, warmup and all measured requests in both launches, only the second row survives. The library reversal weakens the evidence for a consistent pairing benefit. These measurements cannot establish which component has more room for optimization. These separate comparisons cannot be added to predict the combined gain.
