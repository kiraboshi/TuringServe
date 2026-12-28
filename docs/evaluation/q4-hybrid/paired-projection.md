# CUDA paired projection review

Scope is the local source at 477af92 and separate archived diagnostics. The installed binary's complete ancestry is unknown. This review did not execute a model or change a setting.

## Dispatch and layout

The [CUDA graph loop](../../../ggml/src/ggml-cuda/ggml-cuda.cu#L4510) tries pairing before generic fusion for a nonempty compute MUL_MAT_ID with a following node and no concurrent-event launch. Success skips the next node. Disabling generic fusion alone cannot turn off this path.

[try_pair and project_shape](../../../ggml/src/ggml-cuda/moe_cache.cuh#L413) require PROJECT=2, exact Turing CC 750, split pools and slabs (both gated on 40 cache layers), no admission window, no DMA overlap and zero route bonus. The next node must also be a compute MUL_MAT_ID. The first weight name must contain `.ffn_gate_exps.` and the second `.ffn_up_exps.`. This is an ordered substring check without an explicit layer-number comparison.

| Tensor | Checked dimensions in ggml order | Storage and sharing |
|---|---|---|
| Gate and up weights | IQ3_XXS [2048, 512, 256, 1] | Contiguous host buffers, different data pointers. Distinct starting addresses do not establish disjoint weight ranges. |
| Activation | F32 [2048, 1, 1, 1] | Contiguous, identical tensor pointer across nodes |
| Expert IDs | I32, first dimension 8 and eight total elements | Same tensor pointer. Normally [8, 1, 1, 1]. No inner-stride test in project_shape. |
| Each output | F32 [512, 8, 1, 1] | Contiguous. Starting addresses must differ by at least 16,384 bytes. Exactly adjacent outputs qualify. |

The overlap check covers the two equal-sized outputs. It does not independently check input/output aliasing, buffer ownership or device placement. Correct graph allocation, valid expert indices and preservation of shared inputs remain assumptions. Pinned host memory affects transfer handling and is not a pair eligibility condition.

Under a single mutex, the cache must exist on the selected device, pool 0 must have at least 32 slots and its stride must equal the gate expert stride (nb[2]). Stream-only mode is excluded. Both weights share the same type and contiguous geometry. Gate slots must remain resident while the eight up slots are prepared. The [host path](../../../ggml/src/ggml-cuda/moe_cache.cuh#L518) fetches fresh routing IDs for the gate. Reuse requires matching stream, ID tensor, data and count, changed weight data and fewer than two prior reuses.

The first call fills slots 0–7 and defers output. The second fills 8–15 and supplies the second output pointer. The [projection kernel](../../../ggml/src/ggml-cuda/mmvq.cu#L800) quantizes the shared input once. Its [channel selection](../../../ggml/src/ggml-cuda/mmvq.cu#L528) maps channels 8–15 to rows of the second output and uses activation channel zero for IQ3_XXS. Both outputs remain materialized.

## Gate residency through paired launch

**The gate slots survive up preparation under the pair guards.** The [pair lock](../../../ggml/src/ggml-cuda/moe_cache.cuh#L442) spans both calls through launch submission. Admission and scratch are off. Both projections use pool 0 with distinct weight bases. The guard requires 32 slots. The [split allocator](../../../ggml/src/ggml-q4-pools.h#L19) requires at least 64 slots in each pool at a 10:3:2 ratio, so the smallest accepted split has 32 groups and 320 gate/up slots.

[Pass one](../../../ggml/src/ggml-cuda/moe_cache.cuh#L617) promotes all hits before any insertions. Pass two rechecks each pending miss by (weight base, expert ID), so repeated cold IDs reuse the first insertion. Each touched key moves to the head. Before any new insertion at most 15 distinct pair keys have been touched and they occupy the most recent positions. The [victim scan](../../../ggml/src/ggml-cuda/moe_cache.cuh#L996) selects the unused tail or ages at most the oldest 16 entries. At capacity 32 these regions are disjoint for every heat pattern. Inductively every recorded slot still holds its key after both passes of both projections.

The [gate ID read](../../../ggml/src/ggml-cuda/moe_cache.cuh#L518) forces a fresh copy and synchronizes the current stream. Up reuses those IDs on the same stream. Pair eligibility disables transfer overlap, so [pinned transfers and staged copies](../../../ggml/src/ggml-cuda/moe_cache.cuh#L700) enqueue on the compute stream. The [staging ring](../../../ggml/src/ggml-cuda/moe_cache.cuh#L160) waits for the prior slab event before host reuse. Gate defers computation. Up submits quantization and projection after both sets of copies. Subsequent writes on that stream follow the kernel.

This reasoning assumes stable source storage, valid cache metadata and one ordered stream or equivalent external synchronization. The host lock ends after submission. It cannot by itself prevent another stream from overwriting slots during execution. The [graph dispatch guard](../../../ggml/src/ggml-cuda/ggml-cuda.cu#L4510) excludes concurrent-event launches here, but independent contexts sharing the global cache need separate verification.

Run `python3 scripts/q4/test_pair_residency.py -v`. The [offline model](../../../scripts/q4/test_pair_residency.py) checks physical slot identities and load multiplicity at 32 and 320 slots for empty, full-miss, mixed and all-hit pools with unique and repeated IDs. At 30 slots outside eligibility, 15 hits and one miss can evict the oldest gate when the other candidates are hot. The model does not execute CUDA or test concurrency.

## Ordering in the single-slot project2 profile

The ordinary target decode path supports **same-stream ordering for the paired cache work**. The project2 launch and startup records show one server slot, n_seq_max 1, CUDA0 as the only selected model device, one scheduler copy, two graph splits at batch size one, CPU expert weights and no speculative implementation. The saved settings include PROJECT=2, POOLS=1, SLABS=1 and DMA=0. The trace recorded 40 pairs per measured step. These records do not identify stream handles or independently establish the installed binary's source revision.

1. The [server](../../../tools/server/server-context.cpp#L1820) obtains its target context from [common initialization](../../../common/common.cpp#L1283), assigns it to the [slot](../../../tools/server/server-context.cpp#L2233) and calls [target decode](../../../tools/server/server-context.cpp#L5520). The [llama context](../../../src/llama-context.cpp#L414) initializes a GPU backend per selected model device. [Pipeline parallelism](../../../src/llama-context.cpp#L522) requires multiple devices. [Graph splits](../../../ggml/src/ggml-backend.cpp#L2089) submit to the assigned backends. Two splits alone imply no second CUDA backend.
2. [CUDA backend initialization](../../../ggml/src/ggml-cuda/ggml-cuda.cu#L5859) creates a backend context. Its [stream index](../../../ggml/src/ggml-cuda/common.cuh#L1438) starts at zero and [stream()](../../../ggml/src/ggml-cuda/common.cuh#L1501) lazily creates and retains a nonblocking stream per device and index. Index zero here refers to a context-owned handle. [Concurrent branch optimization](../../../ggml/src/ggml-cuda/ggml-cuda.cu#L4700) is opt-in via GGML_CUDA_GRAPH_OPT=1. Branches can switch indices and [join back at zero](../../../ggml/src/ggml-cuda/ggml-cuda.cu#L4468). Pair dispatch excludes the concurrent-event launch path. The archive does not establish every inherited environment setting.
3. [Host-backed MUL_MAT_ID](../../../ggml/src/ggml-cuda/ggml-cuda.cu#L3364) disables CUDA graph capture for the containing split. The logged [graph reuse count](../../../src/llama-context.cpp#L2640) tracks llama graph cache hits. It does not demonstrate CUDA replay. On the ordinary stream-zero path the gate ID barrier, cache fills, quantization, paired reads and subsequent cache writes are ordered as above.
4. At the token boundary [ordinary sampling](../../../tools/server/server-context.cpp#L5848) calls [common_sampler_sample](../../../common/sampling.cpp#L920), which starts with llama_synchronize. The [context](../../../src/llama-context.cpp#L1081) waits through the [scheduler](../../../ggml/src/ggml-backend.cpp#L2340) and the [CUDA backend](../../../ggml/src/ggml-cuda/ggml-cuda.cu#L3335) synchronizes its current stream. Within a token the ordering argument relies on stream order, independently of this later wait.

The [cache accessor](../../../ggml/src/ggml-cuda/moe_cache.cuh#L1094) returns a function-local static shared by callers in the CUDA translation unit. A second backend context can have its own stream zero while using that same cache. Synchronizing the second stream does not wait for the first stream's kernel. The profile supplies no evidence of such competing submissions. Extending the conclusion to concurrent contexts would require proving exclusive use or an explicit completion dependency before slot reuse. No live GPU tracing was performed.

## Paired versus individual IQ3_XXS projections

Compare two eligible single by-value calls with one pair, assuming identical resident weights, stable input and valid routing. The [host code](../../../ggml/src/ggml-cuda/moe_cache.cuh#L746) supplies pool-relative slots, distinct from logical expert IDs. Pool 0 has exactly one contiguous expert per slot here, so [channel conversion](../../../ggml/src/ggml-cuda/moe_cache.cuh#L496) is the identity. Each 2048-wide row has eight 256-value IQ3_XXS blocks. Each slot occupies 4096 blocks.

| Launch | Grid y index | Slot lookup | Activation channel | Output float offset for row r |
|---|---|---|---|---|
| Individual gate or up | k = 0…7 | own table[k] | 0 | own base + 512k + r |
| Paired gate | k = 0…7 | combined[k] | 0 | first base + 512k + r |
| Paired up | 8 + k | combined[8 + k] | 0 | second base + 512k + r |

The [kernel](../../../ggml/src/ggml-cuda/mmvq.cu#L528) reads the slot before subtracting eight from the second half's destination channel. The [dot product](../../../ggml/src/ggml-cuda/mmvq.cu#L598) starts row r at block 4096 × slot + 8r. Weight block b within that row uses the Q8_1 group starting at 8b. The [store](../../../ggml/src/ggml-cuda/mmvq.cu#L650) combines the channel stride, row tile origin and writing lane. The single column and sample contribute zero offsets.

Both use [q4_project](../../../ggml/src/ggml-cuda/mmvq.cu#L800) with one column, fusion off and small_k false. Only the pair shares one quantization across both projections. Two individual calls each quantize the same input. The 2048 floats need no padding and yield 64 Q8_1 blocks. The [quantizer](../../../ggml/src/ggml-cuda/quantize.cu#L32) reduces the maximum absolute value and sum per 32 floats, rounds values divided by the scale (maximum divided by 127), emits zeros for a zero maximum and stores scale and sum as half precision.

Run `python3 scripts/q4/test_projection_mapping.py -v` for the [CPU address model](../../../scripts/q4/test_projection_mapping.py). It compares 8192 destination floats and corresponding source row starts for nonsequential slots with adjacent, reversed and separated outputs. A one-float overlap is a negative control. This models indexing only. Cache residency, actual device writes, quantized values and numerical parity still require separate verification.

## Fallback and evidence

A rejected pair returns control to generic fusion and ordinary dispatch. In the [eligible decode cache path](../../../ggml/src/ggml-cuda/moe_cache.cuh#L683), modes 1 and 2 can still pass eight slots by value per operation if split pools, slabs, no overlap, Turing and project_shape hold. This includes down weights IQ3_S or IQ4_XS [512, 2048, 256, 1], activation F32 [512, 8, 1, 1] and output F32 [2048, 8, 1, 1]. Other cached operations upload remapped IDs. Cache-ineligible cases can use the packed staging path. Pair rejection alone does not identify the fallback.

[Q4_IO summaries](../../../ggml/src/ggml-cuda/moe_cache.cuh#L890) for the first measured lighthouse response, zero-based evaluation rows 17–399, excluding prefill and warmup, were constant across all 383 rows per trace.

| Archive | Mode | Width | ID reads | Cached operations | Inline tables | Pairs | Admission bypasses |
|---|---:|---:|---:|---:|---:|---:|---:|
| ioA | 0 | 1 | 40 | 120 | 0 | 0 | 0 |
| project1 | 1 | 1 | 40 | 120 | 120 | 0 | 0 |
| project2 | 2 | 1 | 40 | 120 | 120 | 40 | 0 |

Each pair accounts for two inline tables. The remaining 40 mode 2 tables are individual projections. Cached counts operations entering the cache path, not hits. Misses and payload bytes describe matrix traffic. Direct counts pinned-source bytes, and wait_us includes upstream stream work. None records a rejection reason, tensor stride, per-output equality or isolated kernel time. The [timing comparisons](DECISIONS.md) ran separately with tracing off.

## Expert ID layout from router to cache

The [Qwen4 graph](../../../src/models/qwen4exp.cpp#L2649) passes 256 experts and eight selections for this model. The [shared router](../../../src/llama-graph.cpp#L1983) chooses TOP_K for 256 experts with 1–16 selections. For T tokens the [constructor](../../../ggml/src/ggml.c#L5399) allocates dense I32 IDs of shape [8, T, 1, 1]. The [CUDA implementation](../../../ggml/src/ggml-cuda/top-k.cu#L51) writes each row at offset 8i in int32 elements or sorts into temporary storage and copies the first eight entries per row into the compact destination.

| Producer | Inner stride in bytes | Row pitch in bytes | [Cache host read](../../../ggml/src/ggml-cuda/moe_cache.cuh#L528) |
|---|---:|---:|---|
| Normal 256/8 TOP_K | 4 | 32 | Flat 32T bytes |
| [ARGSORT top-eight view](../../../ggml/src/ggml.c#L5381) over E > 8 experts | 4 | 4E | 32 bytes per row, skipping padding |
| Explicit CONT of that view | 4 | 32 | Flat 32T bytes |
| Synthetic permuted view | 8 | 64 | Includes intervening values |

The ARGSORT view retains the full sorted tensor's pitch. The test forces this constructor with E = 256 to isolate the layout. Normal 256/8 routing takes TOP_K even when its CUDA implementation internally sorts. For a single token the pitched read only touches the first row.

On [EXEC_PATH_NONE](../../../src/llama-graph.cpp#L2096), selected_experts_mm retains the original tensor. The [up](../../../src/llama-graph.cpp#L2298), [gate](../../../src/llama-graph.cpp#L2318) and [down](../../../src/llama-graph.cpp#L2410) projections pass it through the [LoRA helper](../../../src/llama-graph.cpp#L1342) to [MUL_MAT_ID](../../../ggml/src/ggml.c#L3362) as src[2]. The constructor preserves the pointer. Separate DSP paths can insert CONT before flattening or mapping noncontiguous IDs. Those paths do not establish a general packing guarantee.

The [scheduler](../../../ggml/src/ggml-backend.cpp#L1603) can use a supported buffer directly. For an unsupported cross-backend input it reuses a copy per source, destination and copy index. [Layout duplication](../../../ggml/src/ggml-backend.cpp#L921) preserves every stride. The [direct host weight exception](../../../ggml/src/ggml-backend.cpp#L1179) concerns src[0]. Thus an ordinary scheduler transfer preserves both compact and padded ID layouts.

The host read requires consecutive I32 values within each row. A synthetic interleaved view passes graph construction but a contiguous row read returns alternating IDs and sentinels. Neither normal producer creates this layout. There is no evidence of an installed failure or a reason to add packing to normal decode.

### CPU reproduction

From the repository root, set B to a CPU build directory containing bin/libggml-base.so.

```sh
c++ -std=c++17 -Wall -Wextra -Iggml/include scripts/q4/test_route_layout.cpp \
    -L"$B/bin" -Wl,-rpath,"$B/bin" -lggml-base -o "$B/test_route_layout"
"$B/test_route_layout"
```

The [test](../../../scripts/q4/test_route_layout.cpp) checks real ggml graph metadata and models the row read with seeded storage for T = 1 and 3. Scheduling and CUDA behavior above come from source inspection. The test does not execute the graph, verify backend acceptance of the synthetic view or compare projection outputs.

## Remaining decode cost in project2

Run `python3 scripts/q4/project_windows.py path/to/project2/log` on the private Q4_IO log. The [reader](../../../scripts/q4/project_windows.py) checks task boundaries, 16 warmup rows, one measured prefill and 383 decode steps. Compare the first and last 96 steps (one-based 1–96 and 288–383) of the same lighthouse response. Each cell gives the per-step mean followed by the median and inclusive 25th–75th percentiles.

| Counter | Early | Late | Mean change |
|---|---:|---:|---:|
| Misses per 960 lookups | 54.41 · 42 [18–78.75] | 29.21 · 24 [17–36.5] | −46.3% |
| Logical expert payload (MiB) | 22.33 · 17.60 [7.38–32.21] | 11.95 · 9.71 [7.02–14.81] | −46.5% |
| ID wait (ms) | 10.938 · 10.426 [9.556–11.942] | 9.999 · 9.841 [9.505–10.250] | −8.6% |
| Staging enqueue (µs) | 211.79 · 185.50 [89.25–326.00] | 137.89 · 119.00 [84.75–174.00] | −34.9% |

The late window still spends about 10 ms per step inside the 40 ID waits despite roughly half the traffic. With `--width 64` and `--width 128`, late mean waits are 9.974 and 9.972 ms respectively. These overlapping sensitivity checks reuse the same response. Token content, routing and cache history vary with position. The quartiles describe variation within one traced run.

All payload was marked direct from pinned sources. Logical bytes do not measure PCIe utilization. [Staging](../../../ggml/src/ggml-cuda/moe_cache.cuh#L701) times host enqueue work. [ID wait](../../../ggml/src/ggml-cuda/moe_cache.cuh#L518) includes prior queued work, ID transfer, host sleep, synchronization and trace overhead. Keep the counters separate. Neither isolates a kernel or establishes the fraction of decode time recoverable by tuning.

**Candidate experiment.** Compare TURINGSERVE_Q4_NAP_US=150 with 100 at fixed mode 2. The cumulative nap counter rose by 40 on every measured step. That changes requested sleep from 6 to 4 ms per step. GPU work can progress during sleep and the OS can oversleep, so no 2 ms speedup is implied. Use matched alternating launches, identical prompts and output checks, and trace-off server decode time per token as the primary outcome. Track CPU time, pressure and throttling. Use separate traced runs to check late wait distributions and comparable payload. Retain the current setting unless repeated measurements improve end-to-end decode within the same resource limits.

See the [prior nap sweeps and bounded mode 2 protocol](nap-screen.md) for the earlier CPU tradeoff and the proposed offline scoring rules.
