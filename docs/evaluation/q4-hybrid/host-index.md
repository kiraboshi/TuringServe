# Qwen4 host expert index

Set `TURINGSERVE_Q4_DIRECT_INDEX=1` with the 40-layer cache configuration
to try a host lookup change. The default remains the sparse map. One matrix
lookup per operation binds a 256-entry slot table for both cache passes.
Eviction clears the previous key before publishing the new slot. The first
120 bases use up to 120 KiB of table payload plus map overhead. Extra bases
and out-of-range IDs retain sparse lookup. The cache mutex, base-pointer
lifetime assumptions, admission, heat, eviction policy and device copies
are unchanged.

## CPU experiment

From `scripts/q4`, compile and run the standalone test and replay using a
local archived route diagnostic matching the digest in `replay_routes.py`.

```sh
g++ -std=c++17 -O2 -fsanitize=undefined test_slot_index.cpp -o /tmp/test-slot-index
/tmp/test-slot-index
g++ -std=c++20 -O3 bench_eviction.cpp -o /tmp/bench-index
python3 -c 'import sys; from bench_eviction import encode, Path; print(encode(Path(sys.argv[1])),end="")' "$ROUTE_LOG" | taskset -c 3 /tmp/bench-index --index
```

The output columns are round, mode (0 sparse, 1 direct) and thread CPU
nanoseconds. Adjust CPU affinity for the host. The 8,730-slot replay checks
each observed miss count in both modes. Each timed 10,920-slot replay
checks per-phase misses, evictions, scan visits and payload against the
existing scan-16 reference. Allocation of the cache itself precedes timing.
Lazy page creation is included. Matrix addresses are synthetic.

In 24 alternating-order pairs over 139,692 calls, median thread CPU time
was 63.376 ms sparse and 16.639 ms direct. The direct index used less CPU
in 24 pairs. Median paired savings were 46.702 ms, or about 40 microseconds
per 120 calls. The replay excludes GPU work, synchronization, transfers and
server overhead. No end-to-end gain has been measured. The SM75 CUDA
translation unit compiled. A linked server run and output parity check
remain outstanding.
