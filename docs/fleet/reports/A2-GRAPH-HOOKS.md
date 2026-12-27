Investigation was strictly read-only (grep/read/glob only). Paths below are relative to `/home/kirakira` so they link into `/home/kirakira/code/ts-verify-kimi` (abbreviated `TS` below). The tree has uncommitted changes and uses `moe_cache.cuh` as-is.

## 1. CUDA graph eligibility, scheduler splits, and `mul_mat_id_host_src0`

### Names and entry points in this fork
- `ggml_backend_graph_compute_async` is a generic wrapper that calls `backend->iface.graph_compute` (`code/ts-verify-kimi/ggml/src/ggml-backend.cpp:623-626`); CUDA has no `ggml_backend_cuda_graph_compute_async` symbol. CUDA registers `ggml_backend_cuda_graph_compute` as `.graph_compute` (`code/ts-verify-kimi/ggml/src/ggml-cuda/ggml-cuda.cu:4945`, defined at `:4602`).
- Per node, `ggml_cuda_graph_evaluate_and_capture` calls `ggml_cuda_compute_forward(*cuda_ctx, node)` (`code/ts-verify-kimi/ggml/src/ggml-cuda/ggml-cuda.cu:4536`), whose `GGML_OP_MUL_MAT_ID` case calls `ggml_cuda_mul_mat_id` (`:3052-3054`, defined at `:2694`).

### Where `MUL_MAT_ID` goes: host cache vs MMVQ vs CPU
1. **Host-buffer branch first**: `ggml_cuda_mul_mat_id` checks `src0->buffer && ggml_backend_buffer_is_host(src0->buffer)` and calls `turing_global_moe_cache().mul_mat_id_host_src0(ctx, dst)` then returns (`code/ts-verify-kimi/ggml/src/ggml-cuda/ggml-cuda.cu:2703-2706`). `ggml_backend_buffer_is_host` -> `buft->iface.is_host` (`code/ts-verify-kimi/ggml/src/ggml-backend.cpp:326-328`, `:216-222`). Both `CPU` and `CPU_Mapped` bufts return `true` for `is_host` (`:2874-2898`, `:2900-2918`).
2. **Device-resident MMVQ**: only reached for non-host `src0` when `src1` F32, `dst` F32, `ne2 <= MMVQ_MAX_BATCH_SIZE` (8), `src0` quantized, `ne2 <= get_mmvq_mmid_max_batch(...)`, and `src0->ne[0] % QK8_1 == 0` (`code/ts-verify-kimi/ggml/src/ggml-cuda/ggml-cuda.cu:2713-2721`).
3. **MMQ / MMF**: device `src0` fallbacks at `:2730-2738`.
4. **Synchronizing fallback**: `ggml_cuda_mul_mat_id` sorts ids on CPU, doing D2H `ids` copy and stream sync (`code/ts-verify-kimi/ggml/src/ggml-cuda/ggml-cuda.cu:2741-2769+`); its own comment says it must not be reached under CUDA graph capture (`:2741-2742`).
5. **CPU execution**: `ggml_backend_cpu_device_supports_op` returns `true` by default for `MUL_MAT_ID` (`code/ts-verify-kimi/ggml/src/ggml-cpu/ggml-cpu.cpp:424-474`), and CPU `supports_buft` accepts all host bufts (`:477-480`).

### How host-overridden experts land on CUDA despite `-ngl 999`
- Tensor override regexes are applied in `llama_model_loader` (`code/ts-verify-kimi/src/llama-model-loader.cpp:1196-1212`): `=CPU` override selects a buft from `buft_list_cpu` (not a CUDA buft). With mmap and CPU override, tensors can sit in `CPU_Mapped` (`is_host == true`). `ggml_backend_cuda_device_supports_buft` on a discrete GPU rejects non-CUDA bufts (`code/ts-verify-kimi/ggml/src/ggml-cuda/ggml-cuda.cu:5596-5600`), while CUDA `supports_op` for `MUL_MAT_ID` does not reject host `src0` buffers (`:5260-5330`).
- In scheduler pass 1 (`ggml_backend_sched_backend_id_from_cur`, `code/ts-verify-kimi/ggml/src/ggml-backend.cpp:1073-1128`):
  - Weight `src[0]` has `usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS` (`:1111`). `ggml_backend_sched_backend_from_buffer` (`:1040-1052`) returns the CPU backend id (last backend) for host weights on a dGPU.
  - If `sched->op_offload` is true (default `true`: `code/ts-verify-kimi/src/llama-context.cpp:7064`), lines `1114-1120` scan higher-priority backends and pick CUDA if `supports_op` and `ggml_backend_offload_op` both return true.
  - CUDA `offload_op` (`code/ts-verify-kimi/ggml/src/ggml-cuda/ggml-cuda.cu:5617-5633`) for `MUL_MAT_ID` with MoE cache enabled returns:
    - When `turing_q4_cache_layers()` is nonzero and `op->ne[2] == 1`: true only if layer parsed from `w->name` (`"blk.%d."`) is `< layers` and weight type is `IQ3_XXS`, `IQ3_S`, or `IQ4_XS` (`:5621-5628`).
    - Otherwise true (`:5629`). If `offload_op` returns false, the `MUL_MAT_ID` stays on CPU and splits the graph at every layer.

### `ggml_sched_direct_host_mmid` and split behavior
Defined at `code/ts-verify-kimi/ggml/src/ggml-backend.cpp:1180-1230`. Requires:
- `node->op == MUL_MAT_ID`, `src_idx == 0`, non-null buffer with `usage == WEIGHTS` and `is_host` (`:1182-1187`);
- `turing_moe_cache_config_cached().enabled` (`:1188`);
- destination backend name starting with `"CUDA"` (`:1191`);
- `src1` F32, `ids` I32, `dst` F32 (`:1196-1200`), `src->ne[0] % 32 == 0` (`:1201`), and `src->type` in its 25-quant whitelist (`:1204-1228`).

Used in pass 5 (`ggml_backend_sched_split_graph`):
- Prevents `need_new_split` on a host weight input (`:1529-1532`).
- Prevents creating a CUDA `tensor_copy` and replacing `node->src[j]` with that copy (`:1602-1623`, specifically bypassed at `:1604`).

If `ggml_sched_direct_host_mmid` is false (or `offload_op` left the node on CPU):
- Either `src0` is copied to a CUDA `input_cpy` per split and only used experts are copied H2D on every compute pass after a blocking D2H read of `ids` and `ggml_backend_sched_wait` (`code/ts-verify-kimi/ggml/src/ggml-backend.cpp:1933-2040`), or the node runs on CPU. Both break a single 40-layer CUDA split and introduce mid-token syncs.

### Split 1 as one CUDA Graph
`ggml_backend_sched_compute_splits` submits each split separately via `ggml_backend_graph_compute_async` (`code/ts-verify-kimi/ggml/src/ggml-backend.cpp:2088-2089`). Therefore one 40-layer CUDA Graph requires the 40-layer block to be one scheduler split on CUDA:
- With `token_embd` on CPU and `GET_ROWS` batch = 0 (`get_op_batch_size` returns 0 for `GET_ROWS` at `code/ts-verify-kimi/ggml/src/ggml-cuda/ggml-cuda.cu:5604`), `offload_op` compares `0 >= op_offload_min_batch_size` (default 32, `:5813`), so token embedding runs on CPU as the leading small split; the 40-layer MoE transformer block becomes **Split 1**. This matches the user's numbering. If shared experts or any other per-layer op land on CPU, pass 5 breaks the CUDA layers into many small CUDA splits, each captured as its own graph keyed by `split->graph.nodes[0]` (`ggml_cuda_graph_get_key`, `code/ts-verify-kimi/ggml/src/ggml-cuda/ggml-cuda.cu:3389-3391`; splits are views built at `code/ts-verify-kimi/ggml/src/ggml-backend.cpp:1663`).
- Keep `TURINGSERVE_Q4_OVERLAP` unset for this test: the overlap prefix-submission path is enabled only when `TURINGSERVE_Q4_OVERLAP=1` and `GGML_CUDA_GRAPH_OPT` is unset (`code/ts-verify-kimi/ggml/src/ggml-backend.cpp:1895-1898`, `:2065-2089`).

### `ggml_cuda_graph_check_compability` and capture flow
Function name is misspelled `ggml_cuda_graph_check_compability` at `code/ts-verify-kimi/ggml/src/ggml-cuda/ggml-cuda.cu:3344-3387`. It rejects:
- any non-noop node with `src[0]` in a CUDA split buffer (`:3356-3361`);
- `MUL_MAT_ID` with host `src[0]->buffer` (`:3364-3367`) — **this is the line A2 must relax for A2-enabled tensors**;
- `MUL_MAT_ID` that is not quantized, has `ne[0] % QK8_1 != 0`, or `node->ne[2] > get_mmvq_mmid_max_batch(...)` (`:3368-3378`). For single-token decode `node->ne[2]` is the token count (1), not 8, so this passes even though `get_mmvq_mmid_max_batch_turing_plus` caps `IQ3_S` at 6 and `IQ3_XXS` at 7 (`code/ts-verify-kimi/ggml/src/ggml-cuda/mmvq.cu:151-162`, `:259-267`).

Capture and replay (`ggml_backend_cuda_graph_compute`, `code/ts-verify-kimi/ggml/src/ggml-cuda/ggml-cuda.cu:4602-4659`):
- Enabled when `USE_CUDA_GRAPH` is compiled (`GGML_CUDA_GRAPHS=ON`), `GGML_CUDA_DISABLE_GRAPHS` is unset (`code/ts-verify-kimi/ggml/src/ggml-cuda/common.cuh:1272-1275`), and cc >= Turing (`code/ts-verify-kimi/ggml/src/ggml-cuda/ggml-cuda.cu:4586-4599`).
- Warmup needs 2 consecutive calls with identical `node_properties` (`:4617-4643`). Properties compare full `sizeof(ggml_tensor)` via `memcmp` (so **`op_params` included**) plus `src[j]->data`, `ne`, `nb` (`:3414-3430`). On the 2nd identical call, `warmup_complete = true`, `use_cuda_graph = true`, `cuda_graph_update_required = true` -> capture via `cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed)` (`:4653`). Later property changes reset `warmup_complete = false` (`:4633-4636`).
- Capture runs the C++ node loop once inside capture (`:4397`, `:4462-4545`), then `cudaStreamEndCapture`, `cudaGraphInstantiate`, optional `cudaGraphExecUpdate`, and `cudaGraphLaunch` (`:4550-4577`). **On steady-state replay (`!cuda_graph_update_required`), the C++ loop is skipped entirely and only `cudaGraphLaunch` runs (`:4397`, `:4577`).**

Two extra non-obvious graph blockers/gotchas:
- Debug-only assert requires every `node->src[j]->buffer->buft` to be CUDA device/split (or host only if integrated GPU) at `code/ts-verify-kimi/ggml/src/ggml-cuda/ggml-cuda.cu:4524-4531`. Host CPU `src0` on a dGPU trips this in non-`NDEBUG` builds.
- GLU fusion of `MUL_MAT_ID` pairs is already disabled for host `src0` at `code/ts-verify-kimi/ggml/src/ggml-cuda/ggml-cuda.cu:2450-2454`. However, `turing_global_moe_cache().try_pair` runs in the graph node loop **before** `ggml_cuda_compute_forward` (`:4510-4516`; defined at `code/ts-verify-kimi/ggml/src/ggml-cuda/moe_cache.cuh:431-452`) specifically to intercept host `MUL_MAT_ID` pairs. A2 must gate off `try_pair` (and `prefer_resident` if route bonus is set — it syncs at `moe_cache.cuh:386,399`).

## 2. `ids` production, shapes/strides, and `Q8_1` quantization

### `ids` shape, strides, and location
- Built by `ggml_top_k` when `n_expert == 256` (Qwen4's case) at `code/ts-verify-kimi/src/llama-graph.cpp:1984-1985`: `selected_experts` shape `[n_expert_used, n_tokens]` = `[8, 1]` for decode, `GGML_TYPE_I32`. `TOP_K` is a CUDA node on `selection_probs`, so `ids` is already **on the GPU** (`ids->data` is a device pointer). With no `moe_slots` remapping, `selected_experts_mm = selected_experts` (`:2096`, passed to `build_lora_mm_id` -> `ggml_mul_mat_id` at `:1342`, `:2247`, `:2298`, `:2318`, `:2410`).
- `ggml_mul_mat_id` (`code/ts-verify-kimi/ggml/src/ggml.c:3362-3385`):
  - asserts `ids` I32, 2D (`ne[2]==ne[3]==1`), `ids->ne[1] == b->ne[2]`, `ids->ne[0] % b->ne[1] == 0` (`:3368-3375`);
  - sets `dst->ne = { as->ne[1], ids->ne[0], b->ne[2], 1 }` (`:3377`). So for decode `ids->ne = [8,1,1,1]` (`nb[0]=4, nb[1]=32`), and `dst->ne = [N, 8, 1, 1]` (`ne[1]=8` expert slots, `ne[2]=1` tokens).
  - writes **no `op_params`** (`:3377-3385`). Only `ggml_mul_mat_id_inplace` sets `op_params[0]=1` (`:3388-3406`). (Existing Qwen4 experiments use `dst->op_params[1] = il+1` on down-proj under `TURINGSERVE_Q4_CAPTURE`/`STANDINS` at `code/ts-verify-kimi/src/llama-graph.cpp:2415-2420`, and `op_params[2..3]` on `TOP_K` for route bonus at `:2428-2431`.)
- `src1` shapes differ for gate/up vs down:
  - `cur` is reshaped to `[n_embd, 1, n_tokens]` at `code/ts-verify-kimi/src/llama-graph.cpp:2146`, so gate/up `src1` has `ne = [2048, 1, 1, 1]` (`ne11 = 1`).
  - `down` `src1` is the `swiglu` output `[512, 8, 1, 1]` (`ne11 = 8`).
  - This matches `project_shape` in `code/ts-verify-kimi/ggml/src/ggml-cuda/moe_cache.cuh:413-426` (line `423`: `x->ne[1] == (in ? 1 : 8)`).

### How MMVQ indexes `ids` and `src1`
In `ggml_cuda_mul_mat_vec_q` (`code/ts-verify-kimi/ggml/src/ggml-cuda/mmvq.cu:1223-1322`):
- Asserts `src1` F32, `dst` F32, `ids` I32, `ids->nb[0] == 4`, `ne12 <= 8` (`:1226-1243`). Note `ne12` is `ids->ne[1]` = 1 for decode.
- `ids` is read **directly from device memory** inside the kernel (`ids_d = (const int32_t *)ids->data`, `:1246`).
- Layout derivation at `:1306-1315`: `ncols_dst = ne2 = 1`, `nchannels_y = ne11` (1 for gate/up, 8 for down), `nchannels_dst = ne1 = 8`, `stride_channel_dst = s1` (`dst->nb[1]/4`), `stride_channel_y = s11` (`ne10_padded/QK8_1`). `ids_stride` (`:1315`) is unused in the `ncols_dst == 1` branch.
- Because `has_ids && ncols_dst > 1` is false (`:949`), it uses the normal `mul_mat_vec_q` kernel (`:959-981`), **not** `mul_mat_vec_q_moe` (`:727`).
- In `mul_mat_vec_q` (`code/ts-verify-kimi/ggml/src/ggml-cuda/mmvq.cu:498-539, 598-599, 650, 706`) for `ncols_dst == 1`:
  - `channel_dst = blockIdx.y` in `0..7` (one block column per selected expert slot);
  - `channel_x = ids[channel_dst]` (expert id for that slot);
  - `channel_y = channel_dst % nchannels_y` (0 for gate/up since `nchannels_y=1`, `channel_dst` for down since `nchannels_y=8`);
  - weights addressed by `channel_x * stride_channel_x` (`s02 = src0->nb[2]/ts_src0` in quant blocks) and `y` by `channel_y * stride_channel_y` (`:598-599`);
  - output written to `dst + channel_dst*stride_channel_dst + row` (`:650,706`).

### `Q8_1` quantization
Quantization is **not** a separate ggml graph op. It happens inside `ggml_cuda_mul_mat_vec_q` immediately before the MMVQ kernel launch (`code/ts-verify-kimi/ggml/src/ggml-cuda/mmvq.cu:1286-1293`): scratch `src1_q8_1` from `ctx.pool()` plus `quantize_row_q8_1_cuda(...)` on `stream`. That launch sequence is already CUDA-graph compatible.

## 3. Hook options, graph capture interactions, and UVA pointers

### What happens to `project_locked` and `ids` remapping under capture
`project_locked` (`code/ts-verify-kimi/ggml/src/ggml-cuda/moe_cache.cuh:464-893`) cannot run inside graph capture or replay:
1. It enqueues D2H `ids` into `ids_pinned_` (`:534` or `cudaMemcpy2DAsync` `:536`) and calls `cudaStreamSynchronize(stream)` at `:554` (plus `cudaStreamSynchronize` in `prefer_resident` at `:386,399`). Synchronizing a capturing stream is illegal (`CUDA_CHECK` aborts). Even without aborting, on capture D2H `cudaMemcpyAsync` becomes a graph node — no data is copied during capture, so CPU reads of `ids_host` would see stale warmup values.
2. It computes `remapped_host` on CPU using `key_to_slot_` / `touch_or_insert_locked` and LRU eviction (`:633-674`) and either uploads remapped `ids` via `cudaMemcpyAsync` from host memory (`:712`) or packs slot numbers into `q4_projection routes` by value (`:764-771`).
3. On replay the C++ node loop is skipped (`code/ts-verify-kimi/ggml/src/ggml-cuda/ggml-cuda.cu:4397`), so CPU LRU/remap logic never runs per token. Captured H2D memcpy nodes would only replay old `ids_pinned_` contents, and `ids` itself is produced on the GPU by `TOP_K` inside the same graph — the CPU cannot know the token's `ids` before launching the graph without a sync.

**Conclusion for A2's division of labor**: `d_slot_map` must represent *cache residency* (for each expert `e` in `0..255`, its current pool slot or `-1`), independent of which 8 experts the current token picks. Host updates `d_slot_map` and any slot weight fills on the same stream **before** `cudaGraphLaunch` (or outside the graph once per token). Inside the captured graph, the MMVQ kernel reads `ids[channel_dst]` from device memory and looks up `d_slot_map[e]` in global memory at execution time — so updates to `d_slot_map` contents between launches are seen automatically without graph recapture. Precomputing `d_slot_map` values on host means `d_slot_map` must be indexed by expert id `e` (not slot position `k`), which also preserves `e` for UVA host addressing on a miss.

Also watch pool slot stride encoding: current cache can use non-block-aligned pool strides (`align_rows` in `code/ts-verify-kimi/ggml/src/ggml-cuda/moe_cache.cuh:500-504`). It converts slot -> row index `channel(slot)` on host (`:708-710`) and sets `src0_view.nb[2] = step` (`:758`) so `stride_channel_x` becomes `step/ts_src0` in blocks. For A2, precompute and store this converted row/channel index directly in `d_slot_map_row[e]` for hits, and pass pool row stride (in blocks) separately from host expert stride `src0->nb[2]/ts_src0` (in blocks), since a miss reads from `host_base + e*expert_bytes` and a hit from `pool_base + slot_row*step`.

### Pool scratch lifetime under graph capture
`ggml_cuda_mul_mat_vec_q` already allocates `src1_q8_1` from `ctx.pool()` inside capture (`mmvq.cu:1287`). With VMM, `pool` is a LIFO bump arena (`alloc` advances `pool_used`; `free` decrements it, `code/ts-verify-kimi/ggml/src/ggml-cuda/ggml-cuda.cu:528-601`); with legacy pool, buffers are cached and reused (`:380-493`). Reused pointers are safe in graphs only because producer (quantize/memcpy) and consumer kernels are stream-ordered before the next reuse. A2 should avoid any non-LIFO pool alloc/free pattern and avoid first-time `ensure_cache_locked` (`cudaMalloc`/`cudaMemGetInfo` at `moe_cache.cuh:914-966`) inside capture — initialize pool/buffers before capture (warmup calls run eagerly outside capture).

### Hook design comparison (no `ggml_tensor` layout change)

| Approach | How it works | Graph behavior | Verdict |
|---|---|---|---|
| **Backend map keyed by `src0->data` -> static `A2Params` passed to kernel** (recommended) | At A2 init, record each of the 120 expert tensors' `src0->data` -> `{ tensor_slot, host_uva_base, expert_bytes }` in a host hash map. In `ggml_cuda_mul_mat_id` (replacing the `host` branch at `code/ts-verify-kimi/ggml/src/ggml-cuda/ggml-cuda.cu:2703` when A2 mode is on), look up `src0->data` and launch MMVQ with an extra small by-value `A2KernelArgs` struct: `{ d_slot_map_row_ptr, host_uva_base, pool_base, pool_stride_blocks, host_stride_blocks }`. | All pointers/strides in `A2KernelArgs` are fixed across tokens -> `properties_changed` stays false; `d_slot_map` contents read at replay time from global memory. No `llama-graph.cpp` edits and no `op_params` changes. | Cleanest minimal diff. |
| **Small static tensor-slot index in `op_params` + `__device__` symbol descriptor table (`cudaMemcpyToSymbol` once at load)** | Store index `0..119` in an unused `op_params[i]` (avoid `[0]` for `ggml_mul_mat_id_inplace`; avoid `[1]` if `TURINGSERVE_Q4_CAPTURE` used at `llama-graph.cpp:2419`). `__device__ A2Desc g_a2_desc[120]` holds fixed `d_slot_map` row pointer, host UVA base, strides; uploaded once before capture via `cudaMemcpyToSymbol`. | `op_params` is part of the `memcmp` in `ggml_cuda_graph_update_required` (`ggml-cuda.cu:3415-3426`), so it must be set before warmup and **never change per token**. Changing it per token resets `warmup_complete` (`:4634`) and causes repeated recapture. | Also clean if you prefer explicit graph metadata; slightly more invasive than map lookup. |
| **Lookup by `src0->data` inside a `__device__` table without host map** | Pass `src0->data` (fixed host UVA address) as kernel arg and linearly/hash probe a fixed `__device__` table of 120 entries in kernel. | Fixed pointer arg -> no recapture. | Works, but needlessly searches 120 entries per block when host lookup is O(1) once per node launch. |
| **Per-token slot values by value in `q4_projection`-style kernel arg** (like `moe_cache.cuh:761-771`, `mmvq.cu:528-535`) | Bake slot numbers into kernel params at capture. | Baked values only update on recapture; `d_slot_map` per-token host remap wouldn't run on replay. | Unsuitable for per-token routing; fine only for fixed slot-map *row pointers*. |

Kernel-side change is small and block-uniform: in `mul_mat_vec_q` (single-token `ncols_dst == 1`, `channel_dst = blockIdx.y`) add an A2 path or template parameter that computes once per block:
- `e = ids[channel_dst]`, `s = slot_map_row[e]`;
- if `s >= 0`: `vx_eff = pool_base`, `channel_x_eff = s` (pre-converted row index), `stride_channel_x_eff = pool_stride_blocks`;
- else: `vx_eff = host_uva_base` (device UVA pointer), `channel_x_eff = e`, `stride_channel_x_eff = host_expert_stride_blocks`;
then use `vx_eff` and `kbx_offset` built from that `stride_channel_x_eff` in the existing `vec_dot_q_cuda` loop (`code/ts-verify-kimi/ggml/src/ggml-cuda/mmvq.cu:599-612`). Every thread in the block sees the same branch. Keep `dst` indexing unchanged. Keep `vgate` fusion off for A2 (already guarded at `ggml-cuda.cu:2450-2454`).

### UVA host registration details
- Current pin helper registers with `cudaHostRegisterPortable | cudaHostRegisterReadOnly` — it does **not** pass `cudaHostRegisterMapped` (`code/ts-verify-kimi/ggml/src/ggml-cuda/moe_cache.cuh:42-54`). It is invoked via proc address `q4_pin_tensor` on mmap-backed expert tensors in `code/ts-verify-kimi/src/llama-model.cpp:1964-2006`.
- For A2, register with `cudaHostRegisterMapped | cudaHostRegisterPortable` (keep `ReadOnly` since kernels only read) and store the device pointer from `cudaHostGetDevicePointer(&dev_base, t->data, 0)` in your descriptor rather than assuming `src0->data` equals the device pointer (on UVA it normally does, but verifying once costs nothing). `ReadOnly` is compatible with graph kernel reads.
- Watch two registration footguns in the existing loop (`llama-model.cpp:1984-2001`): adjacent mmap tensors can share a 4 KiB page, so per-tensor `cudaHostRegister` on overlapping pages can fail (`cudaErrorAlreadyRegistered`, counted in `failures`), and page-boundary pinning must cover full `src0->nb[2] * 256` expert bytes. For zero-copy misses you need **all 120 tensors** registered, not a partial budget (`TURINGSERVE_Q4_PIN_MB` currently caps by budget). Also never dereference unregistered pageable host memory from a graph kernel.

## 4. `tests/test-q4-rollback.cpp` and test plan

### Existing harness
- Build target: `test-q4-rollback` (`EXCLUDE_FROM_ALL`, links `llama ggml ggml-cpu`, C++17) in `code/ts-verify-kimi/tests/CMakeLists.txt:46-49`. Runner script: `code/ts-verify-kimi/scripts/q4/check-projections.sh`.
- Placement already matches A2's model layout (`code/ts-verify-kimi/tests/test-q4-rollback.cpp:21-29`): overrides `token_embd\.weight` and `^blk\.[0-9]+\.ffn_(up|down|gate|gate_up)_exps\.weight$` to `ggml_backend_cpu_buffer_type()`, `n_gpu_layers = 999`, `use_extra_bufts = false`.
- Context: `n_ctx=2048`, `n_batch=n_ubatch=128`, flash attention, Q8_0 KV, asserts `llama_n_rs_seq` in `1..7` (set `LLAMA_QWEN4_RS=3` via script, lines `31-38`).
- Logits and comparison helpers:
  - `decode(pos, count)` (`:48-53`) uses `llama_batch_get_one` with `logits` flag = 1 on all positions; `read()` (`:54-57`) copies last logits into `std::vector<float>`.
  - `replay(false)` runs strict single-token serial decode (`decode(start+i, 1)`, `:70-71`); `replay(true)` runs width-`width` batch decode plus `llama_memory_seq_rm` rollback (`:68-69`).
  - Compares greedy argmax (`best`, `:105`), fails on top-1 mismatch (`:108`), computes RMS/max abs diff (`:99-107`), checks bitwise equality `actual == alternate` for perturbed rejected suffixes (`:91-92`), and writes raw logits to `argv[2]` (`:109`).
- `scripts/q4/check-projections.sh` (`:10-31`) sets cache env vars (`TURINGSERVE_Q4_CACHE_LAYERS=40`, `EXPERT_CACHE_MB=512`, `POOLS=1`, `SLABS=1`, etc.), loops `TURINGSERVE_Q4_PROJECT=0,1,2`, verifies stderr counters (`inline_ids=... pairs=...`, 120 cached MMIDs per token at line `25`), and uses **`cmp` on the raw logit binaries** (byte-exact equality across modes at line `30`). It requires a manual run with exclusive GPU access.

### Recommended A2 extensions to this test
1. Add an env switch (e.g. `TURINGSERVE_Q4_A2` with sub-modes) and run the same binary across:
   - **Reference**: existing path with `GGML_CUDA_DISABLE_GRAPHS=1` (or `TURINGSERVE_Q4_PROJECT=0` non-graph baseline).
   - **A2 with graphs ON**: `d_slot_map` updated before graph launch, graph capture/replay active. Assert in test or logs that graph capture actually happened (e.g. `GGML_CUDA` graph debug log or counter of `cudaGraphLaunch` calls) so a silent fallback to eager cannot pass unnoticed.
   - **Forced hit-only vs forced miss-only UVA**: preload all 8 selected slots (or force `d_slot_map` entries for specific experts to a known preloaded slot vs `-1`) to isolate pool addressing from UVA addressing. Because both hit and miss paths run the same MMVQ `vec_dot_q_cuda` reduction order on identical quant blocks, comparing against reference with `cmp` (or bit-exact `std::vector<float>` equality like line `91`, falling back to argmax + tight RMS if reduction alignment differs) is realistic and catches wrong-slot/off-by-one/expert-stride bugs much more strongly than greedy argmax alone.
2. Make sure comparisons include **steady-state tokens after CUDA graph warmup**. The existing loop does many single-token decodes (`:70-76` inside 8 reject cases x 2 steps), so later steps run on the replayed graph; add an explicit greedy autoregressive chain (e.g. 16-32 tokens of `count=1` feeding argmax token back) comparing A2+graph greedy token IDs and logits against reference so slot-map updates arriving between graph launches are verified on live data, not just fixed prompts.
3. Keep `TURINGSERVE_Q4_ROUTE_BONUS` and `TURINGSERVE_Q4_PROJECT` pair mode (mode 2) disabled during A2 tests so `prefer_resident` and `try_pair` do not bypass the A2 kernel path. For lower-level op-only A/B checks without full model decode, `ggml_backend_compare_graph_backend` (`code/ts-verify-kimi/ggml/src/ggml-backend.cpp:2708`) is also available in `ggml`, though extending `test-q4-rollback` + `check-projections.sh` is the path of least resistance.