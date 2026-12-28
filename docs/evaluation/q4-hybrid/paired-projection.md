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
