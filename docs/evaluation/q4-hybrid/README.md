# Qwen4 on an 8 GiB RTX 2070 Super Max-Q

See the [workload decisions and proposed follow-up](DECISIONS.md) for a ranked summary. The [prefill handoff](prefill-handoff.md) links the offline example, evidence, diagnostic build and tests.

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

## Repeated lookups on a single slot

Run the following from the repository root against a fresh private server. Use the stock command above, then repeat with only the checkpoint count changed from one to two. The server has no shared RAM prompt cache. The experiment exercises the active slot.

    python3 scripts/q4/test_prefix_screen.py
    python3 scripts/q4/prefix_screen.py --port 1248 prefix1.jsonl

The fixture asks for item 17 in a synthetic 48-row table, switches to item 34, then repeats that second request exactly. Each prompt uses 570 tokens. The expected answers are 1629, 2258 and 2258. Each A1, B1, B2, A2 sequence starts with an uncached opener. Only the two B follow-ups request reuse. This tests switching reuse on after a cold opener. It cannot measure a changed tail after a cache-enabled opener. The first opener also pays initialization costs and is excluded from follow-up comparisons.

The validator checks ordering, visible answers, raw hashes, stops, completion of the stream, token counts and prompt accounting against the corresponding cold case. A cache miss is a valid observation. Inspect cache_n to determine whether the request actually reused tokens.

With [one checkpoint](prefix1.jsonl) every request processed all 570 prompt tokens. On the exact repeats the server checked a snapshot at position 569 against the same threshold and replayed the entire prompt. The current source in tools/server/server-context.cpp skips intermediate snapshots for one checkpoint on a non-SWA hybrid text request. The exact repeat needs logits, so its checkpoint must leave at least one token to process. Do not relax the snapshot validity check without verifying recurrent state and logits.

With [two checkpoints](prefix2.jsonl), even the opener with cache_prompt=false created an intermediate snapshot at position 441. The flag controls reading a previous prompt and does not guarantee that the server saves no state. The logs show a 63.094 MiB snapshot restored on all four B follow-ups. A second snapshot at position 569 was also recorded. Both profiles retained 11,100 expert slots. The active GPU sample minimum was 728 MiB free in each run.

| Checkpoints | Turn | A1 / A2 first visible text (ms) | B1 / B2 first visible text (ms) | B cached / processed tokens |
|---|---|---:|---:|---:|
| 1 | Changed item | 3631 / 3605 | 3769 / 3741 | 0 / 570 |
| 1 | Exact repeat | 3602 / 3698 | 3768 / 3897 | 0 / 570 |
| 2 | Changed item | 3683 / 3671 | 871 / 846 | 442 / 128 |
| 2 | Exact repeat | 3816 / 3698 | 868 / 838 | 442 / 128 |

All 24 answers matched the fixture, with five generated tokens each. In the two-checkpoint run median follow-up TTFT was 3,690 ms without reuse and 857 ms with reuse. The 442-token restoration is directly observed. Both runs had elevated stalls. Approximate PSI some over the lookup period through cleanup was 2.65% memory and 2.76% I/O with one checkpoint, 2.09% and 2.64% with two. Treat the timings as descriptive. The short synthetic sequence does not establish a general speedup or decode improvement.

For a follow-up, repeat the two-checkpoint test under low pressure with diverse prompt lengths and an always-cached opener. Check quality, host memory cost, concurrent slots and interleaved clients before changing a default.

### Warm replication

The [two-checkpoint repeat](prefix3.jsonl) used a separate uncached item-17 lookup, an eight-second pause and the five-second preflight gate. To reproduce the measurement on Linux, add `--warm-psi` to the prefix client command. This option implements the wrapper protocol used for the repeat. Each row includes monotonic seconds relative to the first measured request and differences of the Linux PSI some counters in microseconds. Divide each counter by 10,000 times the request duration in seconds to obtain the percentage of time with stalls.

Across all 12 requests, memory and I/O stalls were 0.50% and 0.84%. All answers and hashes matched. All four B follow-ups again restored 442 tokens and processed 128. Median first visible text was 3,680 ms cold and 851 ms with reuse. Two requests exceeded a preflight band during generation. B1 repeat reached 1.27% memory and 7.37% I/O, and A2 changed item reached 2.81% and 2.25%. Keeping those observations visible, the low-pressure A1/B1 changed-item pair measured 3,670 and 841 ms. The low-pressure B2/A2 exact-repeat pair measured 851 and 3,689 ms. Each pair is a single observation. The repeated cache counts provide stronger evidence than a precise latency ratio.

### Offline checks

Run the three-turn scorer against the original 12-row sequences from the repository root.

    python3 scripts/q4/prompt_reuse_ttft.py --selftest
    python3 scripts/q4/prompt_reuse_ttft.py --results docs/evaluation/q4-hybrid/prefix3.jsonl

Exit 0 means the workload checks passed and reuse occurred on the expected turns. Exit 1 reports unmet expectations such as the valid negative result in prefix1. Exit 2 indicates invalid input. The scorer reads embedded per-request pressure deltas from prefix3 or accepts a separate paired boundary file with `--boundaries`. It is specific to the three-turn experiment. The four-turn length experiment uses different flags and controls.

### Always-enabled reuse

Run `python3 scripts/q4/length_screen.py --port 1248 lengths.jsonl` against the stock profile with two checkpoints. The recorded run used one uncached 48-row item-17 warmup and the same preflight as the warm replication. Each size has four cache-disabled requests followed by the same four with reuse enabled from the opener. The last question asks for the minutes in two hours. It shares the chat framing but none of the table content. This is a fixed-order diagnostic with one observation per condition.

[All 24 responses](lengths1.jsonl) matched their expected answers and paired visible hashes. The evidence adds the server task number and the token counts of checkpoints created and restored to the client output. Run `python3 scripts/q4/score_lengths.py docs/evaluation/q4-hybrid/lengths1.jsonl` to compare the cached counts with each unrelated control.

| Rows | Prompt tokens | Cold opener snapshot | Always-on opener snapshots | Restored on change / repeat / unrelated |
|---|---:|---:|---:|---:|
| 16 | 218 | 90 | 13, 218 | 13 / 13 / 13 |
| 48 | 570 | 442 | 13, 570 | 13 / 13 / 13 |
| 80 | 922 | 794 | 13, 922 | 13 / 13 / 13 |

Always-on reuse showed no benefit beyond the shared chat framing in token counts. At 48 rows, cold and always-on changed-item TTFT were 3,752 and 3,679 ms. Exact repeats took 3,734 and 3,805 ms. Some 16- and 80-row requests exceeded the pressure bands. Avoid drawing a speed conclusion from this fixed order.

The earlier 442-token restoration depended on the opener being uncached. A two-checkpoint setting by itself does not reproduce that result. A useful next experiment is to preserve a snapshot before the last prompt chunk on a cache-enabled opener while checking the cost to normal multi-turn conversations.

### Matched opener policy

See the [offline replay breakdown](opener-replay.md) for server prefill, client latency, pressure exclusions and unrelated-question costs.

The [30-request replication](opener1.jsonl) puts the same unrelated, uncached question before each sequence (index −1). This matches the immediately preceding request without restarting the process. Only the table opener's cache flag varies within a size. Both policies enable caching for the next three requests. The 48-row test reverses the order of policies. Use the same warmup and server as the length sweep.

    python3 scripts/q4/opener_screen.py --port 1248 opener.jsonl
    python3 scripts/q4/score_openers.py opener.jsonl

| Rows | Cached tokens on both lookups, opener off / on | Changed item TTFT off / on (ms) | Exact repeat TTFT off / on (ms) |
|---|---:|---:|---:|
| 16 | 90 / 13 | 810 / 1521 | 806 / 1507 |
| 48 | 442 / 13 | 842 / 3608 | 842 / 3523 |
| 80 | 794 / 13 | 868 / 5624 | 871 / 5572 |

All 30 responses passed the answer, visible hash, count and stream checks. Each uncached opener saved a snapshot 128 tokens before the end. Each cached opener saved the 13-token boundary and the prompt end. Restores matched the server's cached counts. The unrelated question restored zero after the uncached-opener sequence and 13 after the always-on sequence. The latter was faster on that unrelated question, so benefits depend on continuity of the workload.

The 16-row always-on changed-item request had memory/I/O stalls of 1.17% and 10.05%. Treat its timing as contended. The other changed-item and exact-repeat requests were within the preflight bands. With only one pair per size these are observations for a single-slot, repeated-table workload. For this workload, try two checkpoints and set cache_prompt false on the first table request, then true on the follow-ups. Keep production defaults unchanged pending a wider conversation test.

### Checking the length sweep against a local server log

Use the server log from the same run as the enriched evidence file. The raw server log stays local. For the published length sweep, the verifier expects one warmup launch with task ID 0 followed by the 24 measured launches in order. It compares both checkpoint lists for every measured task, including empty lists. The 30-request opener experiment uses a different sequence.

    python3 scripts/q4/verify_task_log.py --selftest
    python3 scripts/q4/verify_task_log.py --log "$LENGTHS1_LOG" --evidence docs/evaluation/q4-hybrid/lengths1.jsonl

Exit 0 means the records agree. Exit 1 reports discrepancies. Exit 2 indicates missing or invalid input. Run score_lengths.py separately to check the answers and request flags.

For the matched opener run use the separate verifier below. It checks the warmup, 30 measured launches, six reset requests, opener and reuse flags, and agreement between cached counts and restored checkpoints. This check assumes the single-slot opener fixture with at most one restore per request. Use score_openers.py for the prompt and answer checks.

    python3 scripts/q4/verify_opener_log.py --selftest
    python3 scripts/q4/verify_opener_log.py --log "$OPENER1_LOG" --evidence docs/evaluation/q4-hybrid/opener1.jsonl

### Reversed opener order

[Reverse run evidence](opener2.jsonl) uses the same six resets and reverses the order of the two opener policies at every size. To repeat it, add `--reverse` to opener_screen.py, score_openers.py and verify_opener_log.py and use fresh paths for the output and log. The recorded run used a copy of the original client with only the order condition inverted.

| Rows | Changed item TTFT off / on (ms) | Repeat TTFT off / on (ms) |
|---|---:|---:|
| 16 | 812 / 1481 | 892 / 1521 |
| 48 | 906 / 3547 | 847 / 3635 |
| 80 | 895 / 5808 | 875 / 5582 |

All 30 answers passed again. Both orders restored 90, 442 and 794 tokens respectively after an uncached opener, versus 13 after an enabled opener. All 12 changed-item and exact-repeat requests in the reverse run were within the pressure bands. Five other requests exceeded at least one band, including three resets, the 16-row uncached opener and one unrelated question. These results support the policy for repeated lookups in this fixture. The unrelated control continued to favor always-on reuse.

### Same-length edits to a queried value

Run `python3 scripts/q4/edit_screen.py --port 1248 edits.jsonl` on a private server with two checkpoints. The [recorded run](edit1.jsonl) used the same warmup and pressure preflight as the opener tests. Each group asks for the edited value without reuse, loads the original table uncached, then asks for the edited value with reuse enabled. The user prompt changes by one raw token and the full prompt length stays fixed. The client stops on an incorrect answer.

| Rows | Item | Original → edited | Raw edit offset | Logged threshold | Restored / processed |
|---|---|---|---:|---:|---:|
| 48 | 05 | 1185 → 8185 | 75 | 90 | 0 / 570 |
| 48 | 45 | 2665 → 8665 | 515 | 530 | 442 / 128 |
| 80 | 77 | 3849 → 8849 | 867 | 882 | 794 / 128 |
| 80 | 05 | 1185 → 8185 | 75 | 90 | 0 / 922 |

All 12 visible answers matched exactly. Both early edits caused full replay. Both late edits restored the original intermediate checkpoint and returned the updated value. This checks four edits far from the boundary. It leaves adjacent-token edits and other templates untested.

The evidence adds launch IDs, checkpoint events and the server's logged comparison threshold to the client rows. For plain contiguous text without sliding-window attention or other prefix adjustments, server-context.cpp computes the threshold as the common prefix length minus one, clamped at zero. The inferred rendered offsets are 91, 531, 883 and 91. These are inferred from that code path. The server did not expose rendered token sequences directly. The live guard initially included all template overhead in its upper bound. The published client and offline recheck use the stricter raw offset, assuming the template preserves internal token alignment. All four cases passed that recheck.

Two 48-row uncached truth requests and the 80-row late-edit reuse request exceeded a pressure band. This is a correctness screen with no speed claim.

### Editing at the checkpoint boundary

The [boundary sweep](boundary1.jsonl) changes item 37 from 2369 to 8369 in a 48-row table. One additional space on each of zero, one or two later rows shifts the snapshot without moving the edit. For each padding level, the client gets uncached edited truth, loads the original uncached and requests the edit with reuse. All nine answers matched. The edited requests returned 8369 in every case.

| Added spaces | Snapshot length C | Inferred first changed index | Cached / processed | Decision |
|---:|---:|---|---:|---|
| 2 | 444 | C−1 | 0 / 572 | Full replay |
| 1 | 443 | C | 443 / 128 | Restored through the last unchanged token |
| 0 | 442 | C+1 | 442 / 128 | Restored the snapshot |

Indices start at zero. A snapshot of length C contains indices 0 through C−1. The stored user token arrays show one change at raw index 427. They exclude the chat template. The server compared every snapshot against threshold 442. Under the plain-text assumptions above, this implies a common prefix of 443 tokens. The rendered index is inferred. Raw index 427 alone cannot classify either nonzero restore as safe or stale. The independent answer and uncached truth checks do not rely on that inference.

For a changed tail, the non-SWA allow_exact_tail path in server-context.cpp permits equality when the snapshot ends before the next position. An unchanged full-prompt repeat has different logits requirements. This single-slot example does not establish behavior on other templates or state types. All nine requests were within the pressure bands.

Use the two-checkpoint server and the same single warmup as the earlier edit run. For the log join, record exactly the warmup and nine measured launches. The exported file includes task IDs, checkpoint comparisons and replay decisions. Without a log, the scorer reads the already enriched file.

    python3 scripts/q4/boundary_screen.py --port 1248 raw.jsonl
    python3 scripts/q4/score_boundary.py raw.jsonl --log "$BOUNDARY_LOG" --export joined.jsonl
    python3 scripts/q4/score_boundary.py docs/evaluation/q4-hybrid/boundary1.jsonl

### Physical microbatch size and cold prefill

Run the stock server command with one checkpoint, a fixed logical batch of 128, and `-lv 4` for startup diagnostics. Set `-ub` to 128 or 64 before launch. A preliminary 128 run used lower verbosity and was excluded because the runtime batch sizes were absent from the log. Both measured launches had speculative decoding disabled. Verify the log entries for n_batch, n_ubatch, expert slots and registered weights before comparing.

    python3 scripts/q4/microbatch_screen.py --port 1248 --warm-psi prefill.jsonl

The recorded runs used a fresh process each, one separate uncached item-17 warmup on 48 rows, an eight-second pause and the five-second pressure gate. The client measures item 34 in 48, 80, 80 and 48 rows in that order. Both sizes require the visible answer 2258, five generated tokens, zero cached tokens and a complete stop. Compare server prompt_ms first and client first visible text second. Each request records monotonic boundaries and Linux pressure deltas. Exclude a position from paired timing if either request reaches 1% memory or 2% I/O stalls.

| Launch | Expert cache | Physical batch | Slots | Prompt ms in request order |
|---|---|---:|---:|---|
| [A2](mbA2.json) | Automatic | 128 | 11,100 | 3673, 5918, 5635, 3617 |
| [B1](mbB1.json) | Automatic | 64 | 11,250 | 5039, 8681, 8286, 5254 |
| [B2](mbB2.json) | 4500 MiB | 64 | 10,920 | 5602, 8785, 8662, 5436 |
| [A3](mbA3.json) | 4500 MiB | 128 | 10,920 | 3570, 5549, 5650, 3521 |

Both automatic launches changed expert capacity along with microbatch size. Keep them descriptive. For the fixed pair, set TURINGSERVE_EXPERT_CACHE_MB=4500 before each launch. Both allocated 4498.8 MiB. All 16 measured answers passed, with no recorded thermal slowdown. Peak sampled CPU/GPU temperatures across launches were 89/75.91 °C.

    python3 scripts/q4/compare_microbatch.py docs/evaluation/q4-hybrid/mbA3.json docs/evaluation/q4-hybrid/mbB2.json

The comparator consumes the published packets, which combine the client rows with verified runtime settings. A3 exceeded the memory band at zero-based positions 0 and 2. B2 exceeded the I/O band at positions 0 and 1, including 2.0023% at position 0. Only the last 48-row pair qualified. Server prefill took 3521 ms at 128 versus 5436 ms at 64, and first visible text took 3546 versus 5466 ms. Neither 80-row pair qualified. Keep 128 for this setup. One qualifying pair cannot establish a general latency ratio or a decode result.

### Fixed-budget repeat in reverse launch order

[A4 at 128](mbA4.json) ran before [B3 at 64](mbB3.json), both with 10,920 expert slots. All eight answers matched. A4 position 1 exceeded the pressure bands (2.48% memory and 4.03% I/O). Every B3 request stayed within both limits.

| Position | Rows | Prompt ms at 128 / 64 | First text ms at 128 / 64 | Paired comparison |
|---:|---:|---:|---:|---|
| 0 | 48 | 3757 / 5163 | 3787 / 5214 | Include |
| 1 | 80 | 5793 / 8514 | 5824 / 8541 | Exclude |
| 2 | 80 | 5856 / 8440 | 5881 / 8465 | Include |
| 3 | 48 | 3596 / 5168 | 3620 / 5192 | Include |

    python3 scripts/q4/compare_microbatch.py docs/evaluation/q4-hybrid/mbA4.json docs/evaluation/q4-hybrid/mbB3.json

Across the two fixed-budget launch orders, four of eight pairs qualified. All four favored 128. Only one qualifying pair covered 80 rows. Retain the 128-token physical batch for these cold prompts. The [separate single-slot trace](trace1/README.md) was excluded from all performance comparisons.

### Offline multi-turn coding fixture

Generate one JSON line per request with `python3 scripts/q4/coding_fixture.py cold-opener`. The other policies are `cold` and `always`. Only send the messages and cache_prompt fields to the server with the standard deterministic settings. Keep turn and expected in the evaluator. The first live attempt is recorded below.

The first four turns select a Python range check. Each user change flips exactly one boundary, invalidating the previous answer. A reference set of accepted integers identifies the unique correct option. Prior assistant turns contain the canonical answer to keep inputs identical across arms. Stop on a wrong, missing or extra character before continuing history. The final request retains the identical system message on the same slot and replaces all prior user and assistant turns with a list-reversal task. Its oracle checks order and mutation across 27 lists. No model output is executed.

For a live comparison, start each policy from the same uncached reset. Compare each turn with its matching cold request, including exact visible text, prompt hash, finish reason, token counts and cached versus processed prompt tokens. Check actual checkpoint restores against logs. Keep the unrelated question separate. This tests following changing constraints in a fixed conversation, with no claim about free-form code generation or timing.

### Code-selection baseline failure

The [first attempt](coding1.jsonl) stopped at turn 0 of the cold policy. The separate uncached reset returned 120. The model then selected C, accepting 10, although the prompt explicitly rejects 10. The reference B accepts 0 through 9. The response finished normally with stop and the stream terminator, 144 prompt tokens, two predicted tokens and zero cached tokens. No later turn ran. This is a baseline correctness failure. It provides no evidence for or against cache reuse.

The client constructs each request from the ordered role/content messages and records the SHA-256 of that list serialized as compact, key-sorted UTF-8 JSON. Offline reconstruction matched the recorded hash. The server reported peg-native chat formatting. The wire payload and rendered template were not captured independently. The exact-letter test is unchanged.

The runner uses the two-checkpoint server and records each completed response before checking correctness. It exits on the first mismatch. The recorded launch used an external warmup and pressure monitor. To reproduce the warmup and pressure gate in the client use the following command on a private Linux server.

    python3 scripts/q4/coding_screen.py --port 1248 --warm-psi coding-attempt.jsonl

### Repeated cold decode

To check whether decode slows across requests, hold prompt content constant. Run the stock profile with verbosity 4, one slot, one checkpoint, speculation off and automatic expert capacity. The recorded launch had 11,100 slots. Use the five-second pressure gate before warmup. With an external hardware monitor active, run the following on Linux.

    python3 scripts/q4/repeat_decode.py --port 1248 repeat.jsonl

Position 0 is a separate 16-token warmup. Positions 1–4 use the same 56-token lighthouse prompt back to back, temperature zero, seed 42, no prompt reuse and 384 generated tokens per request. The client checks the fixed visible-text reference from cold_screen.py, explicit zero cached tokens, length finish and stream terminator. A cold prompt does not flush the expert cache.

[First sequence](decode1.jsonl). The evidence joins per-request Linux PSI counter deltas with server task IDs, progress entries (decoded count and reported tokens/s) and hardware samples whose timestamps fell within each request. The elapsed times use a monotonic clock. The sample join uses wall time. Clock ranges describe samples and may miss brief excursions.

| Position | ms/token | Decode tok/s | Memory / I/O some (%) | Sampled SM MHz | Pressure gate |
|---|---:|---:|---:|---:|---|
| 1 | 23.805 | 42.01 | 0.166 / 0.355 | 1710–1830 | Pass |
| 2 | 22.986 | 43.50 | 8.382 / 8.437 | 1680–1815 | Exclude |
| 3 | 23.113 | 43.27 | 0.102 / 0.450 | 1665–1815 | Pass |
| 4 | 23.686 | 42.22 | 1.405 / 0.865 | 1650–1785 | Exclude |

The warmup had 2.011% memory stalls and is excluded independently of its short length. All four measured hashes matched. CPU throttle counts were stable and there was no GPU thermal slowdown flag. No monotonic slowdown was established. Two qualified positions are insufficient to establish a trend.

### Repeat after cooldown

The [second sequence](decode2.jsonl) used the same runtime settings and reference, again with 11,100 slots. All four output hashes matched. The warmup exceeded both pressure bands and is excluded. Both sequences assign hardware samples using each request's own start timestamp, so startup and idle samples before the request are excluded.

| Position | ms/token | Decode tok/s | Memory / I/O some (%) | Sampled SM MHz | Pressure gate |
|---|---:|---:|---:|---:|---|
| 1 | 23.434 | 42.67 | 0.735 / 1.074 | 1665–1785 | Pass |
| 2 | 23.921 | 41.80 | 1.374 / 2.930 | 1650–1815 | Exclude |
| 3 | 23.640 | 42.30 | 3.760 / 1.667 | 1635–1800 | Exclude |
| 4 | 23.547 | 42.47 | 0.051 / 1.290 | 1620–1800 | Pass |

The eligible positions in the first run rose from 42.01 to 43.27 tok/s. The repeat went from 42.67 to 42.47 tok/s. This single-prompt check did not establish consistent slowing across request positions. The restricted coverage leaves smaller effects unresolved. No idle-gap comparison was run.

### Offline review

    python3 scripts/q4/review_decode_screen.py --selftest
    python3 scripts/q4/review_decode_screen.py --run docs/evaluation/q4-hybrid/decode1.jsonl

The scorer also accepts a directory containing raw `results` and `samples` JSONL files. It joins samples by each request's wall start plus monotonic duration. Portable packets use request-relative offsets. A separate 16-token warmup must precede all four measured positions. The scorer compares the measured responses against fixture 0 in `cold_screen.py`. It reports a within-run change only when every position passes validation and the 1% memory and 2% I/O limits. Exit 0 indicates a valid packet even if pressure excluded some positions. Exit 1 indicates invalid evidence and exit 2 indicates an input error. Check runtime identity, allocation and thermal logs separately.

## Equal-cap expert pools

The earlier transfer experiment changed both pool layout and transfer grouping in its sustained comparison. This screen isolated the layout switch with grouped transfers on. Repeat the identical-prompt protocol above on two fresh servers, first [split](poolA.jsonl) and then [unsplit](poolB.jsonl). Set `TURINGSERVE_EXPERT_CACHE_MB=4500` and `TURINGSERVE_Q4_DMA=0`, changing only `TURINGSERVE_Q4_POOLS` from 1 to 0. Keep 40 layers, slabs on, project and admission off, tracing unset, 128/128 batches, one slot and no speculation. Each server received its own 16-token warmup.

Before timing each arm, the executable, seven mapped project libraries and launcher matched the SHA-256 values in [identity.json](identity.json). Both model shards were mapped by name and inode using the earlier shard hashes as provenance. The shards were not rehashed during this screen. Complete installed source provenance remains unknown.

Both logs reported 5415.2 MiB free immediately before allocation and 12656 MiB pinned. The reviewed allocator reserves 640 + 200 MiB, leaving more than the requested cap. The byte counts below are computed from slot layout and agree with the rounded log values. The binary logs only one decimal place in MiB.

| Layout | Slots | Computed bytes | Logged MiB |
|---|---:|---:|---:|
| Split | 10920 | 728 × (10 × 401408 + 3 × 450560 + 2 × 557056) = 4717346816 | 4498.8 |
| Unsplit | 8417 | 8417 × 560560 = 4718233520 | 4499.7 |

| Position | Split tok/s | Unsplit tok/s | Split memory / I/O % | Unsplit memory / I/O % | Pair |
|---|---:|---:|---:|---:|---|
| 1 | 40.06 | 40.36 | 6.721 / 7.676 | 0.315 / 1.334 | Exclude |
| 2 | 42.11 | 39.72 | 0.467 / 0.831 | 0.903 / 1.425 | Pass |
| 3 | 41.67 | 40.79 | 1.993 / 2.325 | 0.037 / 0.320 | Exclude |
| 4 | 42.14 | 40.55 | 1.265 / 1.408 | 0.011 / 0.424 | Exclude |

All eight measured outputs matched the fixed reference. The CPU throttle count stayed constant and the GPU reported no thermal slowdown. Only position 2 qualified in both runs. Split was 6.0% faster on that pair. A single pair in one launch order cannot establish a repeatable layout advantage. Defaults remain unchanged.

## Offline expert traffic audit

In the older 3000 MiB transfer screen, size pools reduced decode matrix payload by 28.2%. Almost all the difference came from fewer matrix misses (28.1% fewer), with only 0.12% less payload per miss. Grouped transfers alone left both counts unchanged. This describes the archived workloads. The 4500 MiB poolA and poolB logs have neither detailed I/O nor cumulative cache counters. Their traffic is unknown.

The [per-request summary](io-summary.json) retains the 16-token warmup separately as the first entry for each profile. Each table row below combines only the two subsequent 96-token requests. The first generated token follows prefill, leaving 95 decode steps per request and 190 per profile. Each complete step has 40 layers × 8 distinct experts × 3 matrices = 960 matrix lookups. The miss denominator is therefore 182400 per profile. Divide total payload by 190 for bytes/step and by total misses for bytes/miss. MB is decimal.

| Archived profile | Slots | Misses | Miss % | MB/step | Bytes/miss |
|---|---:|---:|---:|---:|---:|
| baseline | 5611 | 37476 | 20.55 | 85.13 | 431608 |
| pools | 7275 | 26936 | 14.77 | 61.12 | 431109 |
| slabs | 5611 | 37476 | 20.55 | 85.13 | 431608 |
| admit (48) | 7275 | 30357 | 16.64 | 68.96 | 431611 |
| both (lower effective allocation, 2824.1 MiB) | 6855 | 29063 | 15.93 | 65.94 | 431099 |

### What the counters measure

In [moe_cache.cuh](../../../ggml/src/ggml-cuda/moe_cache.cuh), TURINGSERVE_EXPERT_CACHE_STATS prints cumulative hits and misses every 600 cache calls. These snapshots lack byte totals and need not coincide with request boundaries. TURINGSERVE_Q4_IO=1 emits a q4-io record at layer 39 down projection. On the cached path, bytes sums local misses times the actual matrix size, including bypass copies. The cached field counts matrix operations, not hits. Streaming also adds bytes without corresponding cache misses. The payload excludes routing IDs and does not measure physical PCIe traffic or elapsed DMA time. The newer direct counter covers grouped pinned-source copies and is a subset of bytes. The archived logs omit it, so direct_bytes is null. The stage_us field includes host enqueue work. ID wait time can include earlier stream work.

### Smallest diagnostic

    python3 scripts/q4/review_io.py /path/to/server.log

Use existing single-slot, non-speculative logs with this model and layout. The parser requires one distinguishable prefill record per task, followed by exactly predicted tokens minus one records with width 1, unique 320 and cached 120. Even a prefill record can end at width 1. Mixed or missing steps, overlapping requests, truncation and unsupported layouts invalidate the summary. Task boundaries are inferred from serial server logging. Check output hashes, prompt counts, effective flags and pressure separately.

If a new workload needs these counts, use one separate diagnostic capture with TURINGSERVE_Q4_IO=1 and the same reference fixture. Keep timed runs uninstrumented. Trace mode can enable CUDA timing events even with DMA overlap off on the split path. If attribution by matrix class becomes necessary, the smallest engine addition would be opt-in per-size miss counters at the existing local_misses update, reset and emitted alongside q4-io. Require their sum and size-weighted sum to reproduce misses and bytes on fully cached steps. No engine change is needed for aggregate payload.

## Historical route replay at 4500 MiB

A separate synthetic Qwen4-35B-A3B UD-Q2_K_XL run logged eight ordered expert IDs and a miss count per cached projection. The original instrumented server used 8730 split slots at a 3600 MiB cap, PROJECT=2 and a different workload. Its single 16-token warmup preceded three 384-token responses with 53, 52 and 40 prompt tokens. This cannot explain the observed timings of the later repeated 56-token prompt.

The [replay](../../../scripts/q4/replay_routes.py) verifies the canonical record digest and task boundaries, then reproduces all 139692 recorded per-call miss counts before changing capacities. It touches hits before inserting misses, caps heat at seven and ages up to 16 tail candidates on eviction. The key is layer, projection and expert. One cache starts empty per layout and persists through all four tasks. Each task begins with three cached layer-39 prefill projections. They update state separately from the 15 warmup or 383 measured decode steps. Each measured task contributes 383 × 120 × 8 = 367680 decode lookups.

| Simulated layout | Slots | Task 19 misses | Task 405 misses | Task 791 misses | Decode bytes |
|---|---:|---:|---:|---:|---:|
| Split | 7280 + 2184 + 1456 | 22774 | 24918 | 21602 | 29921705984 |
| Unsplit | 8417 | 34959 | 43264 | 32356 | 47748292608 |

The [per-task aggregates](route-replay.json) include the warmup first. Across the three measured requests the simulation predicts 69294 versus 110579 misses and 37.3% lower payload for split. The simulation holds routes and cache eligibility fixed and charges actual matrix sizes in both layouts. It cannot predict latency, pressure or router changes. Only the original split configuration has per-call ground truth. The raw server log stays local. Reproduction requires that specific archived log.

    python3 scripts/q4/replay_routes.py /path/to/route-1.log

Rejected alternatives include the DeepSeek trace (six IDs per layer, IDs up to 383), graph-only Q4TRACE summaries and partial Q4TRACE1 training records (layers 32–38 have 1175 rows each, layer 39 has 1184, no task alignment). Aggregate q4-io counts cannot reconstruct eviction order.

### Current fixture diagnostic plan

No matching 10920 or 8417 slot q4-io capture was found in the checked benchmark archives. The installed CUDA library contains TURINGSERVE_Q4_IO and the summary format. For direct counts on the newer fixture, use the equal-cap protocol above with TURINGSERVE_Q4_IO=1 on both fresh servers. Keep the original 16-token warmup and four independent 384-token requests in order. No route dump is needed. Do not compare traced timings.

* Check binary and library identities, single slot, 128/128, 40 layers, slabs enabled, DMA, project, admission and speculation off. Require free-before above 5340.1 MiB, correct pool flag, allocation and slot counts. Stop on clipping, output mismatch or guard failure.
* Retain exclusive GPU use, AC power, cooling, CPU below 94 °C, GPU below 83 °C, no throttle rise or GPU thermal slowdown. Apply the same five-second pressure preflight and 1% memory / 2% I/O request gates. Keep excluded counts labeled separately.
* Verify the fixed fixture hash, 56 prompt tokens, zero reuse, length finish and stream completion with review_decode_screen.py. Require review_io.py to recover one prefill row per request, 15 warmup steps and 383 steps per measured task. Check matched positions and actual flags before comparing misses and payload. Fail closed on missing, mixed or unassigned records.

### Paired counter results

The subsequent [aggregate capture](io-aggregate.json) used the protocol above, split first. All eight measured responses matched the fixed reference. The only setting changed between runs was pool layout. The operator console showed one above-limit five-second window before the unsplit preflight passed. These preflight deltas were not retained in the aggregate. No thermal guard fired. Both runs had 5415.2 MiB free before allocation and matched the required slots and allocations.

The separate warmups each recorded 4980 misses and 2144608256 payload bytes over 15 decode steps. Each measured row below covers 383 decode steps and 367680 matrix lookups per layout. All prefill rows were excluded. Split positions 2 and 3 exceeded the pressure bands, so only positions 1 and 4 qualify for paired comparison.

| Position | Split misses | Unsplit misses | Split bytes | Unsplit bytes | Paired payload reduction |
|---|---:|---:|---:|---:|---:|
| 1 | 13421 | 21615 | 5771984896 | 9311780864 | 38.0% |
| 2 | 11428 | 21793 | 4901191680 | 9386393600 | Excluded |
| 3 | 11428 | 21793 | 4901191680 | 9386393600 | Excluded |
| 4 | 11428 | 21793 | 4901191680 | 9386393600 | 47.8% |

Across the two qualifying positions, split pools reduced reported decode matrix payload by **42.9%** (10673176576 versus 18698174464 bytes). Misses fell **42.8%** (24849 versus 43408 per 735360 lookups). Bytes per miss were similar at 429521 versus 430754. Direct pinned-source bytes accounted for all reported decode payload. Neither layout recorded admission bypasses.

These are logical copy counts for one repeated prompt and one launch order. They do not measure physical bus traffic or establish a speedup. The equal-cap timing screen above was separate. Defaults remain unchanged.

### Miss counts by size on the repeated prompt

Run `python3 scripts/q4/review_io.py --bounds server.log` on each diagnostic log. For each decode step the parser enumerates integer counts compatible with its miss total and payload, subject to at most 640 small, 192 medium and 128 large copies. Nineteen medium copies weigh exactly as much as thirteen small and six large copies. Summing each class's per-step extrema yields marginal bounds. The three minima or maxima need not be jointly attainable.

| Layout and position | Unambiguous steps of 383 | 401408 bytes | 450560 bytes | 557056 bytes |
|---|---:|---:|---:|---:|
| Split 1 | 289 | 7278–9319 | 2383–5366 | 777–1719 |
| Split 4 | 322 | 6593–7789 | 2371–4119 | 716–1268 |
| Unsplit 1 | 200 | 10810–15373 | 3157–9826 | 979–3085 |
| Unsplit 4 | 200 | 10980–15465 | 3253–9808 | 1005–3075 |

The small class has fewer misses with split pools at both positions even at the extremes. The other ranges overlap. Counts alone cannot tell us the benefit of adding another slot.

### Equal-byte allocation sensitivity on the older route trace

Keep the stock 7280/2184/1456 split. The [offline screen](pool-sensitivity.json) transferred one or two minimum equal-byte bundles between each pair of size classes in either direction. All twelve alternatives and stock hold 4717346816 bytes. Selection minimized task 19 decode payload with ties favoring stock then lexicographic slot counts. The frozen choice exchanged 55 large slots for 68 medium ones. Both simulations start from warmup and carry state through every prefill and request. Tasks 405 and 791 are sequential checks on a previously examined trace.

| Task | Stock bytes | 7280/2252/1401 bytes | Change |
|---|---:|---:|---:|
| 19 (selection) | 9804005376 | 9785491456 | −0.189% |
| 405 | 10763010048 | 10754228224 | −0.082% |
| 791 | 9354690560 | 9368453120 | +0.147% |

The last two requests together moved 4980736 more simulated bytes with the selected layout. This small, inconsistent result gives no reason for a GPU trial. To reproduce with the archived log, save the first command's output before scoring the later tasks.

    python3 scripts/q4/pool_sensitivity.py route-1.log > frozen.json
    python3 scripts/q4/pool_sensitivity.py route-1.log --frozen frozen.json

### Eviction scan work at 4500 MiB

The earlier scan grid used 3600 MiB and omitted visit counts. This [offline comparison](eviction.json) uses the same historical routes and stock split capacities (7280/2184/1456) for all policies. Each starts empty and retains state across requests. Each operation touches all selected hits before inserting misses. The heat scan visits candidates from the least recent end, stopping at the first entry with zero heat before decrement. Hits saturate at seven. Each inspected candidate counts once, including a terminating zero. Plain LRU chooses the tail without inspecting heat. Common tail selection and free-slot fills contribute zero scan visits. The denominator counts full-pool evictions only.

| Decode task | Policy | Payload bytes | Visits | Evictions | Visits / eviction |
|---|---|---:|---:|---:|---:|
| 19 | Stock 16 | 9804005376 | 57534 | 17116 | 3.361 |
| 19 | Scan 4 | 9806716928 | 46781 | 17122 | 2.732 |
| 19 | LRU | 9813803008 | 0 | 17138 | 0 |
| 405 | Stock 16 | 10763010048 | 95650 | 24918 | 3.839 |
| 405 | Scan 4 | 10767646720 | 73591 | 24928 | 2.952 |
| 405 | LRU | 10772930560 | 0 | 24939 | 0 |
| 791 | Stock 16 | 9354690560 | 90223 | 21602 | 4.177 |
| 791 | Scan 4 | 9353756672 | 67635 | 21601 | 3.131 |
| 791 | LRU | 9358491648 | 0 | 21611 | 0 |

Across these three decode tasks, stock averaged 3.825 visits per eviction. Scan 4 averaged 2.954, cutting total visits 22.76% while increasing payload by 0.0214%. Plain LRU increased payload by 0.0786%. These are algorithmic work counts. There is no CPU time or end-to-end speed measurement to justify changing the default.

The separate warmup decode moved 2261450752 bytes with no evictions. The three cached prefill projections per task moved 10878976, 0, 4079616 and 2719744 bytes in sequence for every policy. Prefill evictions were 0, 0, 9 and 6. Visits on the last two prefills were 17 and 17 for stock, 20 and 18 for scan 4 and zero for LRU. Ratios with no evictions are undefined.

### Whole-trace lower bound with future knowledge

For this calculation only, include warmup and the cached prefill operations along with measured decode. For each class require all eight selected matrices to reside simultaneously, mandatory insertion on every miss, no bypass, fixed capacity, fixed routes and no prefetch. On each operation reserve the selected group and evict unselected entries whose next use is farthest away. The usual exchange argument applies within each equal-size class. Evicting a nearer-use entry instead cannot help before its next use, when the farther-use entry can be exchanged back. Independent pools allow the three minima to be added. A compulsory miss is the first reference to a matrix and expert pair. All other misses are repeats.

| Matrix bytes | Compulsory | Stock repeats | Stock total | Oracle repeats | Oracle total |
|---|---:|---:|---:|---:|---:|
| 401408 | 16320 | 33325 | 49645 | 10648 | 26968 |
| 450560 | 4943 | 10196 | 15139 | 3234 | 8177 |
| 557056 | 3217 | 6570 | 9787 | 2156 | 5373 |
| All | 24480 | 50091 | 74571 | 16038 | 40518 |

The minimum cached payload under these assumptions is 17502461952 bytes versus stock's 32200835072 bytes. That places a ceiling of 45.65% on the whole-trace reduction from eviction alone. Future knowledge is unavailable online. This bound does not apply separately to individual tasks or include streamed prefill traffic.

Reproduce with the original local diagnostic log. The tests enumerate legal victim choices for every four-operation sequence of two-key groups drawn from four keys at capacity three, and for a sequence of eight-key groups at capacity ten.

    python3 scripts/q4/eviction_bounds.py route-1.log
    python3 -m unittest discover -s scripts/q4 -p 'test_eviction_bounds.py'

### Can the host profiles isolate eviction cost?

No reviewed profile times the victim search directly. The historical CPU samples cover process-wide user and system time. The sampled stage intervals use CUDA stream events and include dispatch or other layer work. GPU spans may overlap host execution. The lookup-table experiment changed key lookup while keeping eviction policy fixed. None identifies CPU time per inspected candidate.

In the reviewed [CUDA cache source](../../../ggml/src/ggml-cuda/moe_cache.cuh), the host ID timer ends before the hit and insertion passes. It includes the configured pause and stream synchronization. Grouped staging starts after victim selection. Both timers therefore exclude the heat scan. Do not subtract a second pause allowance or GPU event durations.

A conservative sanity check is possible for one isolated traced request. It requires the same monotonic time base, complete task boundaries, matching timer semantics and nonoverlapping host intervals serialized by the cache lock. For PROJECT=0 with 40 ID reads per record and at most 120 grouped staging intervals, use

    ceiling_us = ceil(client_window_s * 1e6) - sum(wait_us) - sum(stage_us) + 160 * records

The final term allows one microsecond of timestamp truncation per interval. Include the single prefill record in the sums and record count. Reject inconsistent or negative residuals. Dividing by decode steps bounds the **average** host scan wall time in this specific request. It does not bound each step individually. The residual also includes prefill, scheduling, unmeasured synchronization, other host work and client overhead. The installed source provenance is incomplete, so the calculation is conditional. It gives no useful attribution for choosing a scan width or predicting speed.

Retain scan 16. If a future profile is warranted, first sample host CPU stacks with symbols for the exact build and inspect the victim-loop instructions separately from hash lookup and list updates. Account for inlining and sampling uncertainty before interpreting low counts. No runtime change was made for this audit.

### Synthetic host replay cost

A [standalone C++ replay](../../../scripts/q4/bench_eviction.cpp) used the same linked slot updates, two-pass hit protection, heat saturation, bounded tail search and key hash as the reviewed CUDA host cache. The synthetic keys use deterministic integer matrix bases 128 MiB apart. Each policy starts empty with the 4500 MiB split layout. The Python launcher verifies the historical route digest and task boundaries. Before measurement the executable reproduces every observed miss count at the original 8730 slots and runs one untimed pass per policy at 10920 slots. Every measured pass must match misses, evictions, visits and bytes in all eight [reference phases](eviction.json).

The [72 samples](bench-eviction.json) comprise 24 rounds, each containing all three policies. Each six-round cycle covers all permutations in adjacent reversed pairs. The primary measure is Linux thread CPU time. Wall time is supplementary. Timed work covers all 139692 projection calls, including the fixture warmup and cached prefill projections, with map operations, node allocation during insertion, list updates and counter collection. Input parsing, initial allocation, reference checking and cache destruction are outside the timer.

| Scan | Median thread CPU ms | Median wall ms | Median paired CPU delta vs 16, ms | Lower CPU rounds |
|---|---:|---:|---:|---:|
| 16 | 56.934 | 57.250 | — | — |
| 4 | 56.237 | 56.558 | −0.709 | 23/24 |
| 0 (LRU) | 54.420 | 54.608 | −2.524 | 24/24 |

Paired deltas subtract stock within each round before taking the median. The inclusive interquartile ranges were −1.024 to −0.638 ms for scan 4 and −2.690 to −2.453 ms for LRU. All values cover the full replay. These differences include changes in miss handling and instrumentation. The loop omits production contention, device work and real matrix addresses. It cannot isolate time inside the victim loop or predict server speed. Keep the stock policy.

The run used GCC 14.2.0 on an Intel Core i7-10750H, pinned to logical CPU 2 with the existing powersave governor. Frequency and sibling activity were uncontrolled. Reproduction requires the same local route log as the offline comparison.

    g++ -std=c++20 -O3 -Wall -Wextra -Werror scripts/q4/bench_eviction.cpp -o /tmp/q4-bench-eviction
    taskset -c 2 python3 scripts/q4/bench_eviction.py route-1.log /tmp/q4-bench-eviction

### Next measured target outside eviction

In the older 8730-slot component profile, routed expert operations were the largest compute-stream category at 13.806 ms of the 30.533 ms compute-stream component sum (`comp_sum_ms`) per detailed graph (120 sampled graphs). The separate host wall measure (`wall_detail_ms`) was 29.069 ms. This interval includes transfers and waits. The all-graph span averaged 28.674 ms over 957 graphs, so instrumented samples deserve caution. Gate, up and down events averaged 1.385, 1.309 and 2.182 ms. The overlapping 4.762 ms DMA and 5.729 ms host ID synchronization intervals cannot be added to those measurements. ID synchronization includes waiting for upstream device work. It does not measure active CPU execution.

The existing paired gate/up projection switch is a candidate for a controlled comparison. An older 3600 MiB blocking-wait ABBA screen measured 37.51 tokens/s at PROJECT=0 and 38.43 at PROJECT=2. Different prompts, cache sizes and wait settings prevent extrapolation to the current fixture. Before any timing comparison, check for 40 pairs per eligible single-token step in a separate diagnostic. Keep the 4500 MiB split allocation, slabs, DMA off, stock wait behavior and exact-output guards fixed. Disable tracing for timings and compare only matched pressure-qualified positions. No setting changed during this profile review.

### Paired projection eligibility

One separate diagnostic changed only TURINGSERVE_Q4_PROJECT from 0 to 2 relative to the split counter capture. The private server used the same executable and mapped project libraries, 4500 MiB cap, 10920 split slots (4498.8 MiB), grouped transfers, admission and DMA overlap off, and TURINGSERVE_Q4_IO=1. Free memory before allocation was 5415.2 MiB. The saved five-second preflight recorded memory and I/O pressure of 0.280% and 0.417%. Across 35 samples the CPU and GPU peaked at 68 °C and 62.72 °C. AC remained connected and the throttle counter stayed constant.

| Request | Decode steps with 40 pairs | Matrix misses | Payload bytes | Memory / I/O pressure |
|---|---:|---:|---:|---:|
| 16-token warmup | 15/15 | 4980 | 2144608256 | 2.203% / 1.716% |
| 384-token fixture 0 | 383/383 | 13421 | 5771984896 | 0.011% / 0.122% |

The warmup exceeded the memory pressure limit and is excluded from measurement. Its output hash matched the earlier warmup. The measured response matched the fixed fixture hash with 56 prompt tokens, zero cached tokens, length finish and stream completion. Each measured decode step reported 40 pairs versus zero on the corresponding PROJECT=0 step at split position 1. Misses and payload agreed step by step. Both comparisons exclude prefill. This verifies paired projection dispatch for this request only. No throughput comparison was performed.

### Trace-off projection timing

PROJECT=2 had lower decode time per token than PROJECT=0 at positions 2, 3 and 4 in both orders. For these six individual comparisons, throughput increased by 2.57% to 3.80%, calculated as 100 × (A ms/token ÷ B ms/token − 1). This is one repeated synthetic prompt in one ABBA series. It does not establish the effect for other prompts, longer sessions or concurrent clients. No defaults changed.

A was PROJECT=0 and B was PROJECT=2. Four fresh single-slot servers ran A1, B1, B2, A2 in that order with one separate 16-token warmup and four back-to-back uncached 384-token responses each. The executable, seven mapped libraries and flags matched the split reference. Only PROJECT changed between arms. Tracing and the blocking-wait override were unset. Pair dispatch was observed in the separate diagnostic above and was unobserved during timing.

All arms passed the saved five-second preflight and allocated 10920 slots (4498.8 MiB under the 4500 MiB cap) with 5415.2 MiB free before allocation. AC, exclusive GPU use, clock samples, throttle counts, temperature and cleanup were checked before advancing. Sampled CPU and GPU peaks were 84 °C and 78.06 °C. All four warmup hashes and all 16 measured hashes matched. No arm was repeated or replaced.

[Aggregate and pressure evidence](project-abba.json) includes every measured position. Each arm column is server predicted milliseconds divided by 384. Both differences are B minus A in ms/token, calculated before rounding. Only positions passing in all four arms count toward the direction check. No common position, a tie or inconsistent signs would be inconclusive.

| Position | A1 | B1 | B2 | A2 | B1 − A1 | B2 − A2 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 23.2517 | 22.1284 | 22.9575 | 22.8138 | Excluded | Excluded |
| 2 | 22.7622 | 22.0197 | 22.1938 | 22.7644 | −0.7425 | −0.5706 |
| 3 | 22.7117 | 21.9811 | 22.1202 | 22.9600 | −0.7306 | −0.8398 |
| 4 | 22.7420 | 21.9756 | 22.1494 | 22.9854 | −0.7664 | −0.8360 |

Position 1 exceeded the unrounded request pressure limits in A1 (1.3268% memory) and B2 (2.2445% I/O). The independent A1 warmup also exceeded the memory threshold. Warmups never enter comparisons. Use the [comparison script](../../../scripts/q4/compare_project.py) with four local raw run directories or portable packets in launch order. It checks the response evidence and pressure limits. Verify server configuration, warmup hashes and guard logs separately.

    python3 scripts/q4/compare_project.py timedA1 timedB1 timedB2 timedA2

### Cross-prompt replication protocol (predeclared in b054ca0)

Freeze the three distinct fixtures and expected UTF-8 visible-text hashes from [cold_screen.py](../../../scripts/q4/cold_screen.py) before launch. The archived stock3, stock4, block1 and block2 packets independently reproduce all three hashes and prompt counts. Never derive the expected answer from a new arm. These are regression references. They do not establish story quality, factual accuracy, code correctness or token-level equivalence.

1. Use the trace-off timing protocol above with four fresh launches in A1, B1, B2, A2 order. Keep all guards, the exclusive lock, the 4500 MiB split cap and per-launch preflight. Fix seed 42, temperature zero and prompt reuse off. Perform one 16-token lighthouse warmup per launch, verifying its separate stock3 hash.
2. Measure exactly 384 tokens each for lighthouse, cloud guide and library code in that order on every launch. Require 56, 52 and 59 prompt tokens respectively, zero cached tokens, length finish, stream terminator, matching prompt and response hashes and positive finite timing. Require all twelve measured responses to pass even if pressure excludes timing. Stop on the first guard or validation failure, retain partial evidence and do not retry.
3. Record monotonic request windows and all four PSI counter deltas around each request. Validate actual launch settings, samples, allocations, clean exit and outputs before advancing. The existing repeated-prompt scorer assumes four identical measured prompts. Use a three-fixture validator instead.
4. Compute B1−A1 and B2−A2 predicted ms/token for each fixture separately under the same unrounded pressure gates. Require six qualified comparisons with one strict sign for a directional result across this set. If coverage is incomplete or signs conflict, report an inconclusive set result and show the individual qualified differences. No cross-prompt pooling. Fixed order controls prior requests across arms but confounds prompt identity with position. A single series cannot establish sustained throughput.

### Cross-prompt replication results

PROJECT=2 reduced decode time per token for each of the three fixtures in both launch orders. All 12 measured visible outputs matched their pre-existing references, and every measured request passed both unrounded pressure limits. The [aggregate](cross-abba.json) preserves per-request pressure, server decode milliseconds per token, signed differences and launch checks. Differences below use unrounded values. Throughput change is 100 × (A ms/token ÷ B ms/token − 1).

| Fixture | A1 | B1 | B2 | A2 | B1 − A1 | B2 − A2 | Throughput change AB / BA |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lighthouse | 23.2754 | 22.1005 | 22.1765 | 22.9633 | −1.1749 | −0.7868 | +5.32% / +3.55% |
| Cloud guide | 24.2444 | 23.3110 | 23.5629 | 24.0986 | −0.9334 | −0.5357 | +4.00% / +2.27% |
| Library code | 25.4925 | 24.6906 | 24.8897 | 25.5882 | −0.8019 | −0.6986 | +3.25% / +2.81% |

All arms allocated 10920 slots with 5415.2 MiB free beforehand. The B2 preflight needed two five-second windows to clear pressure. B1 warmup exceeded both limits (1.763% memory and 2.250% I/O). All four warmups matched and were excluded. Sampled CPU and GPU peaks were 84 °C and 77.47 °C. No guard failed, and no launch was retried.

This result covers one fixed sequence on the installed build. The code fixture checks visible-text regression only. Pair dispatch was checked separately on the lighthouse fixture. No default was changed.

Use the client once per guarded server, then score the four local directories, each containing results and samples. The scorer checks fixtures and pressure. Verify identities, launch flags, thermal evidence and cleanup separately.

    python3 scripts/q4/cross_project.py run --port 1248 crossA1/results
    python3 scripts/q4/cross_project.py score crossA1 crossB1 crossB2 crossA2

### Session-only reproduction and rollback

For a supervised local experiment on the tested SM75 laptop, use the [identity manifest](identity.json) and the single-slot command under Reproduction. The installed launcher resolves a sibling TuringServe checkout. [The repository launcher](../../../scripts/serve-qwen4.sh) resolves its parent checkout and accepts a model directory override. Both inherit PROJECT, default to automatic cache sizing and use 92/84 °C pacing targets unless overridden. The tested launch appended `--port 1248 -lv 4` to override 1236. Verify the effective listener is private loopback 1248. Use the matching CUDA libraries and both original GGUF shards. The installed build's full source provenance remains unknown.

These are the recorded server tuning variables for B. Pass them only to the test process in a clean environment. Leave speculative decoding, route bonus, Q4_IO, blocking overrides, extra tracing and other engine overrides unset.

```text
TURINGSERVE_Q4_PROJECT=2
TURINGSERVE_EXPERT_CACHE_MB=4500
TURINGSERVE_Q4_CACHE_LAYERS=40
TURINGSERVE_Q4_POOLS=1
TURINGSERVE_Q4_SLABS=1
TURINGSERVE_Q4_ADMIT=0
TURINGSERVE_Q4_DMA=0
TURINGSERVE_Q4_PIN_MB=12900
TURINGSERVE_Q4_NAP_US=150
TURINGSERVE_CPU_TARGET_C=87
TURINGSERVE_GPU_TARGET_C=78
TURINGSERVE_FUSE_EXPERTS=1
```

Hold the exclusive GPU lock on AC. Start below 79 °C CPU and 65 °C GPU with over 7000 MiB free. Require a clean five-second preflight below 1% memory and 2% I/O pressure before warmup. Verify 12656 MiB registered, more than 5340.1 MiB free before allocation and 10920 slots. Stop on clipping, identity or output drift, contention, AC loss, thermal slowdown, throttle increase, CPU ≥94 °C or GPU ≥83 °C. Pacing targets alone cannot enforce these guards.

Mode 2 pairs eligible adjacent gate/up operations with shared activation and eight route IDs, compatible contiguous IQ3_XXS weights, disjoint outputs and a usable split cache. A rejected pair can still use individual inline projections. Verify dispatch separately with Q4_IO enabled only for diagnostics. Zero pairs alone cannot verify rollback. Stop the private process, verify port and GPU release, then start a fresh process with PROJECT explicitly set to 0 for the reference, or discard all session overrides to restore ordinary launcher settings. Keep configured defaults unchanged. Visible parity on fixed prompts does not establish general quality, sustained speed or energy efficiency.

### Separating inline slots from pairing

An older 2880 MiB screen used 6990 slots. Mode 1 versus 0 measured 27.28 versus 30.84 tokens/s on one prompt and 26.95 versus 26.68 on another. Mode 2 measured 34.11 and 29.65 respectively. The trial switched prompts between forward and reverse order, and thermal conditions varied. Separate archived diagnostics showed inline tables / pairs of 0/0, 120/0 and 120/40 on 32 full decode rows per mode. These validate the distinction between mechanisms. The current 4500 MiB comparison measures their combined effect.

The frozen 1–2–2–1 plan below supersedes this exploratory proposal. The earlier proposal would use one fixed lighthouse fixture, fresh processes in order 0–1–2 then 2–1–0, the same 16-token warmup and one measured 384-token response per launch. Verify mode 1 dispatch separately first. Keep tracing off for timing and apply the same guards, exact hash and unrounded pressure rules. Compare signed 1−0 and 2−1 ms/token separately in each order, requiring two clean agreeing comparisons per contrast. Mode 1 always occupies the middle position, so this is an exploratory screen. No follow-up was launched for this assessment.

### Inline-only dispatch check

A separate guarded launch changed PROJECT to 1 using the paired diagnostic's settings. The installed executable and mapped library identities matched. The 4500 MiB split cache allocated 10920 slots (4498.8 MiB) with 5415.2 MiB free beforehand. Five-second preflight memory and I/O pressure were 0.194% and 1.176%. Peak sampled CPU and GPU temperatures were 76 °C and 67.16 °C. The throttle count stayed constant and no guard fired.

| Lighthouse request | Steps with 120 inline tables and zero pairs | Misses | Payload bytes | Memory / I/O pressure |
|---|---:|---:|---:|---:|
| Separate 16-token warmup | 15/15 | 4980 | 2144608256 | 0.378% / 1.676% |
| 384-token fixture 0 | 383/383 | 13421 | 5771984896 | 0.495% / 1.765% |

Both visible hashes matched the archived references. Every decode step matched the corresponding PROJECT=0 split diagnostic on misses and payload. This confirms inline-only dispatch on the tested request. The trace does not measure its speed benefit.

### Frozen incremental pairing plan

Use four fresh trace-off servers in this order. A1 and A2 select PROJECT=1 (inline only). B1 and B2 select PROJECT=2 (pairing eligible). Verify each effective environment and sample chronology independently of the folder names.

| Launch | Label | PROJECT | Contrast contribution |
|---|---|---:|---|
| 1 | A1 | 1 | Subtract from B1 |
| 2 | B1 | 2 | B1 − A1 |
| 3 | B2 | 2 | B2 − A2 |
| 4 | A2 | 1 | Subtract from B2 |

Use the cross-prompt protocol above with its existing settings, checks, preflight, stop rules and no retries. Each launch runs the separate fixed warmup followed by lighthouse, clouds and library code. Both signed comparisons use PROJECT=2 minus PROJECT=1 in predicted milliseconds per token. Negative favors mode 2. Require all twelve measured hashes to match and all six contrasts to pass pressure limits and have one strict sign for a set-wide direction. Otherwise report the set result as inconclusive. Show each order separately. This design balances linear drift but mode 2 always occupies the inner launches. A nonlinear time effect can mimic a mode difference. Mode 0 is outside this comparison.

### Incremental pairing result

**Inconclusive across the three prompts.** The library-code comparison reversed direction, and one cloud-guide comparison failed the pressure gate. Only the lighthouse fixture favored mode 2 in both qualifying orders. The earlier mode 2 versus 0 result includes inline slot passing as well as pairing. This series cannot assign that gain to pairing alone.

The [aggregate](inc-abba.json) covers four fresh, trace-off launches. Recorded environments and nonoverlapping sample windows confirmed order 1, 2, 2, 1. All twelve measured outputs matched their references, with zero prompt reuse. All four separate warmups matched. Each run allocated 10920 slots with 5415.2 MiB free beforehand. Sampled CPU and GPU peaks were 85 °C and 77.5 °C. No guard fired or launch was repeated.

| Fixture | A1 (1) | B1 (2) | B2 (2) | A2 (1) | B1 − A1 | B2 − A2 |
|---|---:|---:|---:|---:|---:|---:|
| Lighthouse | 22.3074 | 22.1073 | 22.1672 | 22.4553 | −0.2001 | −0.2881 |
| Cloud guide | 23.5661 | 23.4628 | 23.3733 | 23.6063 | Excluded | −0.2329 |
| Library code | 25.0332 | 24.8143 | 25.2980 | 25.1487 | −0.2189 | +0.1492 |

Values are server decode ms/token, with differences calculated before rounding. B1 cloud-guide pressure was 1.3843% memory and 4.0145% I/O. The other eleven measured requests passed. A1 waited through two high preflight windows before passing. Warmups were excluded by design. A1 warmup exceeded the memory limit and B1 and A2 warmups exceeded both limits. Mode 2 occupied both inner launches, so nonlinear drift remains a possible confounder. Dispatch was observed in separate diagnostics only. No defaults changed.

### Frozen inline-only comparison

Evaluate inline slot passing directly in a separate trace-off series. Never subtract estimates from the earlier series. Use four fresh private launches in chronological order A1=0, B1=1, B2=1, A2=0. Confirm mode from the process environment and launch order from nonoverlapping sample windows. Only PROJECT varies. Keep the b054ca0 cross-prompt protocol, 4500 MiB split allocation, 10920 slots, guarded preflight, exclusive GPU lock and private loopback 1248. Stop at the first guard or validation failure and preserve partial evidence. No retries.

Run the same independent 16-token warmup followed by lighthouse, cloud guide and library code at 384 generated tokens each. Verify all warmup and measured hashes, prompt counts, zero reuse, length stop, stream completion, identity, samples and clean shutdown before continuing. Keep warmups separate. Compare B1−A1 and B2−A2 in predicted ms/token for each fixture, always mode 1 minus mode 0. Negative favors inline slots. Use unrounded request memory ≤1% and I/O ≤2% for both sides. Require all 12 measured matches and six qualifying differences with one strict sign for a set-wide direction. Otherwise report inconclusive and retain each qualified contrast separately. Mode 1 occupies both inner launches. Nonlinear drift, fixed prompt order and shared expert-cache history limit interpretation.

### Inline-only result

**Inconclusive across the three prompts.** Five qualifying comparisons favored PROJECT=1. The first baseline cloud-guide request had 2.7482% I/O pressure, above the 2% limit, leaving only one qualifying order for that fixture. All 12 visible outputs matched their fixed references. The lighthouse and library-code prompts each favored inline slots in both orders.

[Recorded settings and pressure](slot-abba.json) confirm the A1, B1, B2, A2 mode mapping. Server environments and nonoverlapping sample windows were checked against the planned sequence. Each launch allocated 10920 slots with 5415.2 MiB free before allocation. A1 and B1 each waited through one high preflight window before passing. Separate warmups matched the reference. A1 warmup exceeded the memory limit and B1 warmup exceeded both limits. Sampled CPU and GPU peaks were 83 °C and 77.38 °C. No guard failed and no arm was retried.

| Fixture | A1 (0) | B1 (1) | B2 (1) | A2 (0) | B1 − A1 | B2 − A2 |
|---|---:|---:|---:|---:|---:|---:|
| Lighthouse | 23.2312 | 22.5224 | 22.3606 | 23.0071 | −0.7088 | −0.6465 |
| Cloud guide | 24.4827 | 23.6853 | 23.5235 | 24.1977 | Excluded | −0.6743 |
| Library code | 25.6482 | 25.1356 | 24.9897 | 25.4351 | −0.5127 | −0.4454 |

Times and signed differences are server decode ms/token, computed before rounding. Mode 1 occupied both inner launches. The fixed sequence cannot distinguish a mode effect from nonlinear drift or separate prompt identity from cache history. Dispatch was checked separately. No effects were estimated by subtraction across studies. Defaults remain unchanged.

### Alternating recurrent sessions (offline assessment)

Reviewed the archived four-file diff for [llama.cpp PR 35981](https://github.com/ggml-org/llama.cpp/pull/35981) at head `1b6ccd4b29c84004c1bda7a03cfe2b9c05a5bbb2` against base `358311e5fea241d3d7ab045218a7d758f88ca475`. No patch was applied or built. No alternating-session benchmark was run.

The upstream scheduler detects a divergent prompt with exact recurrent reuse requirements and zero reusable tokens at the split. It can preserve the live branch by selecting another idle slot, or request a RAM save where eligible. It tracks unused split-only saves per slot to discourage repeated one-off branches. A usable checkpoint before the split, an extension of the live prompt or a better cached match changes the decision.

The local [slot selector](../../../tools/server/server-context.cpp) uses longest common prefix similarity. On a similarity match it requests a cache update when the retained fraction of the outgoing prompt is below 0.5. LRU fallback also requests an update. A nonzero RAM cache and eligible completion are required, and saving requires a cacheable outgoing prompt. The [RAM loader](../../../tools/server/server-task.cpp) compares both retained fraction and similarity. An explicit slot ID bypasses the ordinary selector in this tree. The upstream scheduler files are absent here, so this is a behavioral port candidate, not a drop-in change.

Our installed single-slot runs logged RAM prompt caching disabled and no idle-slot caching. They had neither a spare slot nor a RAM branch store. The observed 13 versus 442 tokens restored on the 48-row opener exercise came from active-slot checkpoints. An unrelated reset followed by a new opener does not demonstrate restoration of a displaced branch. The logs support the configuration finding. Incomplete build provenance prevents inferring exact patch ancestry.

**Minimal regression design**

1. Build independent cold answer and visible-hash references for two deterministic synthetic branches with a long identical rendered prefix and distinct branch-only values. Preserve each complete branch history for a follow-up asking for its own value. Check the actual token split, retained fraction ≥0.5 and similarity above threshold on switches. Require zero reusable recurrent state at the split for the primary case.
2. On fresh baseline and candidate processes run A, B, A follow-up, B follow-up, then reverse the starting branch. Use one slot, no explicit slot ID, cacheable requests, no disk snapshots, no speculation and no usable intermediate checkpoint. Compare RAM disabled with a bounded RAM budget sufficient for the outgoing states. Verify save, admission, load, slot ID, restored and evaluated tokens separately. Require exact cold answers and no cross-branch leakage. A RAM hit needs evidence of restoring the correct saved branch and reducing replay relative to the cold control.
3. Separately test two unpinned slots with RAM and idle caching disabled for live-slot preservation. Add controls for an eligible checkpoint, a plain extension, a noncacheable outgoing branch and a chain of one-off branches. Verify unused split saves are bounded and unrelated entries survive. Record memory, save/load overhead and time to first visible text independently. Treat unmatched token splits or absent restore provenance as inconclusive.

**Attributing a branch revisit**

Start each order and control in a separate fresh process with empty caches. Construct A+ and B+ from the actual saved token sequences, including generated history present at eviction. Check prefix identity by token digest before comparing to cold references. Run A/B/C/D with matched split geometry and no revisits to measure repeated unused admissions per slot. In the two-slot case track branch, slot and donor IDs at each transition to separate uninterrupted residence from donor copies and checkpoint restores.

Once a cache update is selected, a nonempty outgoing slot with `prompt_cacheable` permits saving. Incoming `cache_prompt` independently permits loading. Test each flag off separately under a forced update via LRU fallback. A save-only update clears the live prompt after the save attempt. For a local RAM candidate the retained fraction must be at least 0.25 and both retained fraction and similarity must strictly exceed the current best, initially the live prompt. Record both scores for each candidate.

Across 47 overnight files named `log`, 46 explicitly reported disabled prompt caching. Leave the remaining file unclassified. There were 51 “restored context checkpoint” records and zero “saving prompt with length”, “found better prompt” or “prompt cache update took” records. These logs cannot establish a completed RAM install.

In the local source, “saving prompt” precedes allocation, which can fail. “found better prompt” precedes deserialization. The loader can return true on a miss, and the update timer covers all paths through the update block. Cache listings show addresses and sizes without branch identity. For prospective tests require a trace tying the request, slot, entry ID and token digest to successful admission, full byte counts written and restored for each applicable state, prompt replacement and entry consumption. Verify the installed prefix and reduced replay on that same request. Without this evidence classify RAM attribution as inconclusive.

Reproduce the aggregate audit from the repository root with
`python3 scripts/q4/restore_attribution.py /path/to/runs/*/log`.
Pass each server log once. The tool counts complete checkpoint records in the observed server format, without validating task ordering or branch identity. Missing or conflicting startup declarations yield an unknown RAM mode for that file. Save attempts, search matches and update timers are diagnostic counts only. RAM installation stays unverified even when all three appear. Output contains no paths, prompt text or task identifiers.

### Alternating lookups with a single live slot

The open question is whether the 442-token checkpoint survives a switch **back** to item 17 and another switch to 34. A return needs only the common table prefix, so it could benefit without restoring a displaced branch from RAM.

In [order one](opener1.jsonl) and [order two](opener2.jsonl), the uncached unrelated reset created a 29-token checkpoint. Neither 48-row opener restored it. With two checkpoints and opener reuse off, the next two lookups each restored 442 tokens and evaluated 128. With opener reuse on, each restored 13 and evaluated 557. First visible text on the switch took 842/906 ms versus 3608/3547 ms, respectively. The second lookup repeated 34. The subsequent unrelated question favored opener reuse on (418/443 ms with 13 restored versus 688/681 ms with none). Neither sequence returned to 17. Increasing checkpoint count alone may not help because the local cache-enabled text path can defer checkpoint creation until after prefill.

**Proposed screen, not run.** Keep one automatic slot, two checkpoints, RAM disabled, identical model, prompt rendering, batch sizes and greedy sampling. Limit to four fresh processes in off/on/on/off opener order. Each gets one identical unrelated warmup, the same uncached reset and 17 → 34 → 17 → 34 with reuse enabled after the opener. Two additional isolated cold requests, one per item, give 26 requests total including warmups. Before comparing, independently derive the answers from the fixture (1629 and 2258) and verify both cold outputs. Bind each reference to its rendered prompt digest, visible hash, token count and finish status. Stop on an incorrect answer, digest mismatch or incomplete stream.

Record task-linked creation and restore positions, cached and evaluated tokens, and client time to first visible text for every turn. Compare each return separately within each opposite-order pair. Require the same 442-token restoration, lower replay and lower return latency in both orders to support the opener policy. Report opener cost and total sequence latency separately. Require the existing safety checks and pressure gates at preflight and on measured requests (memory PSI some below 1%, I/O below 2%). Missing evidence, pressure exclusions or mixed directions leave the screen inconclusive. No retries or default changes. This tests alternating tails on one shared table. Switching between unrelated histories remains untested.

**Screen stopped before generation.** The first isolated cold server matched the archived opener flags and environment, including PROJECT=0 and two effective checkpoints. The five-second pressure gate passed on the second window. POST /apply-template returned HTTP 404 before the first chat request. Zero of 26 generations ran. No allocation comparison, checkpoint lineage or latency result is available. The server exited cleanly and the run was not repeated.

The local [route table](../../../server/main.cpp) registers chat, tokenize and detokenize but omits the [template handler](../../../tools/server/server-context.cpp). Tokenizing the raw user text would omit chat framing. The [screen client](../../../scripts/q4/alternating.py) requires a working renderer and stops before inference if it is missing. It is incompatible with this installed route set. A future screen needs a verified way to capture the exact rendered prompt independently of the user-text digest. Validate route availability and rendering against the actual server configuration before scheduling another run.

**Offline lab route review.** The [lab resolver](../../../tools/server/server-lab.cpp#L109) shares the template object and Jinja setting with chat. For the single user message with no overrides, both default to adding a generation prompt and inherit thinking disabled (the stopped process logged thinking = 0). This establishes agreement on those settings only. The lab builds role/content messages directly and reads a top-level `enable_thinking`. The [chat parser](../../../tools/server/server-common.cpp#L1085) handles continuation, reasoning format, pure content and merged template arguments, including a nested `chat_template_kwargs.enable_thinking` override.

Probe, compare and sweep keep `formatted_prompt` local. [Probe](../../../tools/server/server-lab.cpp#L1279) runs prefill even with zero generated tokens, can clear live slots outside scratch mode and returns token IDs and pieces. Those tokens include tokenization policy such as special-token handling. They do not establish the original rendered bytes passed by chat. No lab operation was invoked. Exact chat rendering parity remains unverified, so the lab routes cannot substitute for the missing renderer in this screen.
