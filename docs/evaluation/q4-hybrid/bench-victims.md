# Scan-16 victim selection on CPU

Keep the runtime unchanged. Tracking the current minimum heat in a local integer saved a median 0.116 ms with the default sparse index and 0.093 ms with the opt-in direct index over 139,692 projection calls. That scales to about 0.10 and 0.08 microseconds per 120 calls respectively. No server latency measurement was made.

The reference follows the current cache scan in `moe_cache.cuh` at 276670b. The candidate stores the best aged heat instead of rereading the provisional victim. Both stop on an already cold slot, age each visited nonzero slot once and prefer the earliest candidate on ties. A newly decremented zero cannot end the scan because later slots must still age and an already cold slot takes priority.

Before timing, both index modes replayed the historical 8,730-slot and split 10,920-slot configurations. Each call matched on the eight insertion slot IDs (−1 for no insertion), misses, evictions, visits and payload. Final keys, occupancy, heat and list links matched. Historical miss counts matched on every call at 8,730 slots. Every timed round reproduced the eight scan-16 phase totals at 10,920 slots.

| Index | Reference median ms | Local median ms | Paired delta ms, Q1 / median / Q3 | Lower CPU pairs |
|---|---:|---:|---:|---:|
| Sparse | 56.214 | 56.113 | −0.370 / −0.116 / −0.030 | 19/24 |
| Direct | 15.937 | 15.773 | −0.313 / −0.093 / +0.178 | 15/24 |

[All 96 samples](bench-victims.json) use Linux thread CPU nanoseconds for full replay including both index passes, list updates and counters. Cache construction, destruction and decision recording are outside timing. Two excluded warmup pairs precede 24 measured pairs per index, alternating reference-first and local-first. Deltas subtract reference within each pair. Sparse order medians differ by 0.141 ms, larger than the pooled median saving. The direct interquartile range crosses zero. Frequency, sibling activity and code layout may affect these small differences. This test cannot attribute the delta exclusively to the selection loop.

## Reproduction

Use GCC 14.2.0 on Linux and the same archived route diagnostic verified by `replay_routes.py`. The fixture stays local. This run used logical CPU 2 and the powersave governor. From the repository root run

```sh
g++ -std=c++20 -O3 -Wall -Wextra -Werror scripts/q4/bench_eviction.cpp -o /tmp/bench-victims
taskset -c 2 python3 scripts/q4/bench_victims.py "$ROUTE_LOG" /tmp/bench-victims
```
