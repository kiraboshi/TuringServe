# Qwen4 on an 8 GiB RTX 2070 Super Max-Q

## Blocking CUDA waits

This test measures a single laptop in hybrid graphics mode on AC power with the performance profile. The model was Qwen4-35B-A3B UD-Q2_K_XL in two GGUF shards. The [identity manifest](identity.json) identifies the installed Linux executable (version 12, embedded revision 0c06eee), libraries, launcher and shards. The harness branch started at fb75916. The installed build's complete source provenance is unknown. Results apply to those binaries only.

Two preliminary attempts ended without timed outputs. The first hit a 50-second startup timeout during concurrent shard hashing. The second loaded successfully but its pressure average stayed above the gate. For the four subsequent runs, I finished all hashing first and checked recent Linux PSI counter deltas over five seconds before warmup. The preflight limits were 1% memory and 2% I/O stall time (some). These are local screening thresholds. They do not certify comparable pressure during generation.

### Reproduction

Use a private server with one slot, a free GPU and your normal safety monitor. The client sends synthetic prompts and creates a new results file. It does not start, stop or supervise the server. Restart the server between runs in A B B A order. Leave TURINGSERVE_CUDA_BLOCKING unset for A and set it to 1 for B. Confirm the server reports blocking waits enabled for B. Check the actual cache and pin allocations each time.

    export TURINGSERVE_Q4_POOLS=1 TURINGSERVE_Q4_SLABS=1 TURINGSERVE_Q4_ADMIT=0
    export TURINGSERVE_Q4_PIN_MB=12900 TURINGSERVE_Q4_CACHE_LAYERS=40
    export TURINGSERVE_Q4_NAP_US=150 TURINGSERVE_Q4_PROJECT=0
    export TURINGSERVE_EXPERT_CACHE_MB=auto TURINGSERVE_FUSE_EXPERTS=1
    export TURINGSERVE_CPU_TARGET_C=87 TURINGSERVE_GPU_TARGET_C=78
    turing-serve -m "$FIRST_SHARD" --alias Qwen4-35B-A3B --host 127.0.0.1 --port 1248 \
      -c 2048 -np 1 -t 6 -tb 6 -b 128 -ub 128 -ngl 999 --mmap --no-repack \
      -fa on -ctk q8_0 -ctv q8_0 --jinja --reasoning off --metrics \
      --no-warmup --cache-ram 0 --ctx-checkpoints 1 \
      -ot 'token_embd\.weight=CPU,^blk\.[0-9]+\.ffn_(up|down|gate|gate_up)_exps\.weight$=CPU'

From the repository root in another shell, choose a new filename each time.

    python3 scripts/q4/test_cold_screen.py
    python3 scripts/q4/cold_screen.py --port 1248 A1.jsonl

Each run warms up on 16 tokens and measures three uncached 384-token responses. The reference hashes cover the joined UTF-8 visible text. They do not establish generated token-ID or likelihood equivalence. The model and prompt format must match the fixtures. Decode throughput divides 1,152 by summed server decode seconds. Wall throughput includes prefill, streaming and intervening slot checks. TTFT measures the first visible text. PSI percentages use the samples bracketing the measured requests, so they may include a small amount of warmup and shutdown. The client uses monotonic timing. The local sampler used wall timestamps for alignment.

### Results

| Run | Decode tok/s | Wall tok/s | TTFT by prompt (ms) | Memory / I/O PSI (%) | Peak CPU / GPU (°C) |
|---|---:|---:|---|---|---|
| [A1 stock](stock3.json) | 40.376 | 37.768 | 659, 624, 685 | 0.55 / 1.09 | 78 / 74.22 |
| [B1 blocking](block1.json) | 37.477 | 35.068 | 659, 684, 768 | 2.55 / 3.47 | 85 / 78.06 |
| [B2 blocking](block2.json) | 37.682 | 35.241 | 665, 673, 777 | 0.71 / 1.44 | 89 / 78.78 |
| [A2 stock](stock4.json) | 39.801 | 37.231 | 612, 679, 706 | 0.80 / 1.28 | 84 / 77.78 |

All 12 visible hashes matched. Every run registered 12,656 MiB of mapped expert weights, allocated 11,100 expert slots and had at least 730 MiB free VRAM in the measurement samples. There was no recorded CPU package throttle increment or GPU thermal slowdown. The monitor stopped on loss of AC power, GPU contention, CPU at 94 °C, GPU at 83 °C or a thermal event.

Keep the stock setting. B1 was contended during generation. B2 and A2 had similar measured pressure, with B2 about 5.3% slower and hotter. GPU temperatures approached the 78 °C pacing target. This short screen cannot isolate a driver cost or establish a sustained rate. A profile with different kernels, cache allocations or power targets needs its own controls.
