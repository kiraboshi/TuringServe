# Fixed 75% segmented LRU on archived Qwen4 routes

Segmented LRU reduced cached matrix payload by 845,144,064 bytes (2.62%) across the trace. Task 791 regressed by 98,189,312 bytes. Keep the runtime unchanged. This is a causal replay on one route sequence with no timing or model execution.

| Task | Scan 16 bytes | Segmented LRU bytes | Cached prefill delta | Decode delta | Total delta |
|---|---:|---:|---:|---:|---:|
| Warmup | 2,272,329,728 | 2,272,329,728 | 0 | 0 | 0 |
| 19 | 9,804,005,376 | 9,500,753,920 | 0 | −303,251,456 | −303,251,456 |
| 405 | 10,767,089,664 | 10,127,007,744 | −557,056 | −639,524,864 | −640,081,920 |
| 791 | 9,357,410,304 | 9,455,599,616 | +1,359,872 | +96,829,440 | +98,189,312 |
| All | 32,200,835,072 | 31,355,691,008 | +802,816 | −845,946,880 | −845,144,064 |

Deltas subtract scan 16. [Phase counts and bytes](segmented-lru.json) include three cached prefill projections per task, 15 warmup decode steps and 383 decode steps per subsequent task. Streamed prefill traffic is outside the captured routes.

Both policies start cold and retain state across all 139,692 projections. The 4500 MiB layout has 7,280, 2,184 and 1,456 slots. Protected limits are 5,460, 1,638 and 1,092. Probation can use unused protected space during fill. Hits refresh or promote in route order. A promotion beyond the limit moves the least recently used protected entry to the newest probation position. Misses always load into probation, evicting its oldest entry only when the pool is full. There is no bypass, future information or parameter search.

All hits are processed before insertion. Each segment can hold at least eight entries, so current hits remain protected and new insertions cannot evict each other within a projection. Each call verifies all eight keys remain resident. The historical layout reproduces every observed miss count. The stock split replay checks every phase against the published scan-16 reference.

## Reproduce

From the repository root with the locally archived route log matching the canonical digest, run

```sh
python3 -B scripts/q4/segmented_lru.py "$ROUTE_LOG" > /tmp/slru.json
diff -u docs/evaluation/q4-hybrid/segmented-lru.json /tmp/slru.json
python3 -B -m unittest discover -s scripts/q4 -p 'test_segmented_lru.py'
PYTHONPATH=scripts/q4 python3 -B -c 'from pathlib import Path; import sys; from test_segmented_lru import verify_archive; verify_archive(Path(sys.argv[1]))' "$ROUTE_LOG"
```

The last command compares each projection's miss count with a single-list implementation that explicitly pins the selected group. The seeded small-pool test also compares segment ordering after each operation.
