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

## Testable gap in route ID layout

The [ID copy](../../../ggml/src/ggml-cuda/moe_cache.cuh#L528) uses a flat copy for compact rows. Otherwise it copies 32 contiguous bytes per eight-ID row using nb[1] as source pitch. That accommodates row padding but cannot gather elements spaced by nb[0] greater than four. The [operator constructor](../../../ggml/src/ggml.c#L3362) checks ID type and dimensions without proving unit inner stride. Backend scheduling might materialize a compact tensor first. No evidence shows a noncompact inner stride reached this installed workload.

A synthetic control can use 16 int32 values alternating IDs 0 through 7 with sentinel 99. A view with nb[0]=8 and nb[1]=64 logically selects 0 through 7. Reading its first 32 bytes yields 0, 99, 1, 99, 2, 99, 3, 99. Compare that view with compact and row-padded controls. First establish whether the actual dispatch boundary accepts or normalizes the view. Require identical logical IDs and both output tensors for supported layouts, or explicit rejection before copying. A pair-only guard would leave the shared single-operation copy exposed. If reachable, enforce the layout contract at the common boundary or gather by stride. No installed correctness failure or performance gain is established.
