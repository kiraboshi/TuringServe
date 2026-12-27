# A2-Lite Per-Segment CUDA Graphs & Fallback Model Audit

Read-only audit of `/home/kirakira/code/TuringServe` (no builds, no GPU runs, no edits).

## 1. A2-Lite Per-Segment CUDA Graphs (`ggml/src/ggml-cuda/ggml-cuda.cu`)

### Current Whole-Graph Path & Data Structures
- **`ggml_cuda_graph`** (`common.cuh:1246-1277`): holds `cudaGraph_t graph`, `cudaGraphExec_t instance`, `bool disable_due_to_gpu_arch`, `bool warmup_complete`, `uint64_t uid`, `int64_t last_used_time`, and `std::vector<node_properties> node_props` (full `ggml_tensor` copy + `node_src_data_ptrs`, `node_src_ne`, `node_src_nb`).
- **`cuda_ctx->cuda_graphs`** (`common.cuh:1443-1467`): `std::unordered_map<const void *, std::unique_ptr<ggml_cuda_graph>>`, keyed by `ggml_cuda_graph_get_key(cgraph)` = `cgraph->nodes[0]` (`ggml-cuda.cu:3389-3391`). Eviction sweep runs every 5s and drops entries unused for ≥10s (`common.cuh:1451-1460`).
- **Compatibility gate** (`ggml_cuda_graph_check_compability`, `ggml-cuda.cu:3344-3387`): returns `false` for the *entire* `cgraph` on the first split buffer or `GGML_OP_MUL_MAT_ID` whose `src[0]` is host-backed (`ggml_backend_buffer_is_host`), non-quantized, `ne[0] % QK8_1 != 0`, or `ne[2] > get_mmvq_mmid_max_batch(...)`.
- **Whole-graph lifecycle** (`ggml_backend_cuda_graph_compute`, `ggml-cuda.cu:4602-4660`):
  - Two-call warmup: requires 2 consecutive calls with no `node_props` change before setting `warmup_complete = true` and capturing with `cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed)` (`ggml-cuda.cu:4621-4654`).
  - On replay, skips the node loop entirely and calls `cudaGraphLaunch(graph->instance, cuda_ctx->stream())` (`ggml-cuda.cu:4568-4578`).
- **Synchronous host MoE hook** (`ggml-cuda.cu:4510-4516` and `2703-2706`):
  - `turing_global_moe_cache().try_pair(*cuda_ctx, node, cgraph->nodes[i + 1])` intercepts adjacent `MUL_MAT_ID` pairs in the node loop before `ggml_cuda_try_fuse`; singletons fall through to `mul_mat_id_host_src0`.
  - Both paths call `cudaStreamSynchronize` / `cudaEventSynchronize` (`moe_cache.cuh:148,167,386,399,550`), so `MUL_MAT_ID` **must** remain outside CUDA graph capture.

### Cleanest Design for A2-Lite Per-Segment Capture
- **Partitioning boundary**: split `cgraph->nodes[0..n_nodes)` at every host-backed `GGML_OP_MUL_MAT_ID` (and any `try_pair` partner `i+1`, plus any split-buffer node or unsupported `MUL_MAT_ID`). Each contiguous pure-CUDA slice `[seg_start, seg_end)` becomes a segment; the intervening `MUL_MAT_ID` runs eagerly on the stream via the existing `turing_global_moe_cache()` path with zero changes to MoE caching.
- **Reuse key**: reuse `cuda_ctx->cuda_graphs` directly by keying each segment on `(const void *) cgraph->nodes[seg_start]` (same pointer-key convention as whole-graph, collision-free since a single `ggml_cgraph` owns distinct node pointers). Or better: combine `(seg_start_node, seg_end - seg_start)` via a small struct/hash if graph rebuilds shift slice boundaries. Note the 10s TTL sweep in `common.cuh:1454` is safe for active decode (~40 segments touched every token).
- **Per-segment `node_props` & capture loop**: refactor `ggml_cuda_graph_update_required` to accept `(start, end)` bounds (instead of `0..cgraph->n_nodes`) and move the `cudaStreamBeginCapture` / `EndCapture` / `Instantiate` / `Update` / `Launch` bracket from `ggml_backend_cuda_graph_compute` into the segment boundary helper inside `ggml_cuda_graph_evaluate_and_capture`. Keep `ggml_cuda_lock` refcount balanced per segment capture.

### Concrete Blockers / Gotchas to Watch
1. **`ggml_cuda_try_fuse` lookahead across boundary**: `ggml_cuda_try_fuse(cuda_ctx, cgraph, i)` (`ggml-cuda.cu:4517`) inspects nodes after `i`. Cap fusion or stop the segment before a `MUL_MAT_ID` so fusion never consumes a host-backed op.
2. **Concurrent multi-stream events (`stream_ctx.concurrent_events`)**: active fork/join regions (`ggml-cuda.cu:4463-4545`) switch `curr_stream_no` and record/wait events; disable segment capture inside any active concurrent event region (already excluded by `should_launch_concurrent_events` when `try_pair` runs).
3. **`ggml_backend_cuda_graph_optimize` (`ggml-cuda.cu:4686-4712`)**: currently gates on whole-graph `set_enabled`; unaffected if single-GPU and left as-is, though disabling concurrent-event splitting on MoE graphs avoids interleaving across host MoE boundaries.
4. **Capture overhead & `cgraph->uid` fast-path**: with ~40 segments × `node_props` memcmp, check `cgraph->uid == graph->uid` per segment (and store `seg_len`) so steady-state decode does ~40 cheap hash lookups + `cudaGraphLaunch`es instead of per-node `memcpy`/`memcmp`.
5. **Address stability & `cudaGraphExecUpdate` fallback**: existing `update_executable` (`ggml-cuda.cu:3435-3459`) already falls back to destroy + re-instantiate on `cudaErrorGraphExecUpdateFailure`. Keep warmup=2 per segment so dynamic prompt/prefill shapes don't thrash capture.
6. **Residual sync cost**: segment graphs eliminate host launch overhead for the ~1,800 non-MoE kernels, **not** the ~40 `cudaStreamSynchronize` stalls inside `moe_cache.cuh`. It is a clean, low-risk win if launch latency is significant, orthogonal to PCIe transfer speed.

## 2. Fallback Model Runtime Verification

### `src/models/dory2.cpp`
- **`--override-kv` handling**: `LLM_KV_NUM_LOOPS` (`%s.num_loops`, `llama-arch.cpp:229`) and `LLM_KV_RECURRENT_KV_CACHE_MODE` (`%s.recurrent_kv_cache_mode`, `llama-arch.cpp:223`) are loaded via `ml.get_key(...)` (`dory2.cpp:13,27`), which checks `kv_overrides` first (`llama-model-loader.cpp:427,560`).
  - `dory2.num_loops=int:2` and `dory2.recurrent_kv_cache_mode=str:per_loop` are both valid and handled cleanly (`dory2.cpp:28-30` accepts `"per_loop"` or `"last_loop"`).
  - With `per_loop`, `cache_layer.push_back(il)` (`dory2.cpp:81`) allocates an independent attention KV cache slot per virtual layer; GDP and conv states are always per-loop.
  - Bounds check: `n_virtual = n_input + n_recurrent * n_loops + n_output <= LLAMA_MAX_LAYERS (512)` (`dory2.cpp:33-34`, `llama-hparams.h:10`).
- **CUDA graph eligibility**: Dory 2.0 has no `GGML_OP_MUL_MAT_ID` ops (only `-` FFN, `*` attention, `M` GDP via `build_delta_net_fused`). On a single GPU (no split buffers), `ggml_cuda_graph_check_compability` returns `true`. `dory2.cpp:354` explicitly preserves the single-token graph for captured CUDA launches (`compact` mode only activates for `nt > 1`).

### `src/models/qwen35.cpp` (Qwen3.5-4B / 9B NextN MTP)
- **Wired end-to-end?**: **Yes.**
  - `load_arch_hparams` (`qwen35.cpp:16-34`) parses `LLM_KV_NEXTN_PREDICT_LAYERS`, marks MTP layers non-recurrent, and recognizes both 4B (`n_main=32, n_embd=2560`) and 9B (`n_main=32, n_embd!=2560`).
  - `load_arch_tensors` (`qwen35.cpp:41-129`) supports both full checkpoints and `mtp_only` GGUFs (`blk.0.attn_norm.weight` absent), loading `nextn.{eh_proj,enorm,hnorm,embed_tokens,shared_head_head,shared_head_norm}`.
  - `build_arch_graph` (`qwen35.cpp:132-136`) dispatches `LLM_GRAPH_TYPE_DECODER_MTP` to `graph_mtp` (`qwen35.cpp:508-667`).
  - Context/memory wiring is present: `llama-model.cpp:2792-2795` (`mtp_on_hybrid_qwen35`) allocates a plain attention KV cache for `LLM_ARCH_QWEN35` when `ctx_type == LLAMA_CONTEXT_TYPE_MTP`; `llama-context.cpp:57,3576,7151` maps it to `LLM_GRAPH_TYPE_DECODER_MTP` and validates `nextn_predict_layers > 0`; server creates MTP draft contexts at `tools/server/server-context.cpp:1757,1905,2046`.
- **Supported on CUDA?**: **Yes.** `graph_mtp` uses only standard CUDA-supported dense attention + RoPE + RMSNorm + SwiGLU FFN ops (no `MUL_MAT_ID`, no recurrent/GDN state). **Constraint**: `qwen35.cpp:512` asserts `hparams.nextn_predict_layers == 1` (single MTP block only).
- **Trunk CUDA graph note**: main trunk uses `GGML_OP_GATED_DELTA_NET`, which is implemented on CUDA (`ggml-cuda.cu:3171,5559`) and is not blocked by `ggml_cuda_graph_check_compability`.
