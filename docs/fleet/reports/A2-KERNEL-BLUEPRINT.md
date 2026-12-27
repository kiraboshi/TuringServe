# A2 Kernel & CUDA Graph Blueprint (Read-Only Audit)

Scope: Qwen4-35B-A3B single-token decode (`ncols_dst == 1`, `ne[2] == 1`, 120 routed expert tensors across 40 layers, `IQ3_XXS`/`IQ3_S`/`IQ4_XS`). Zero `ggml_tensor` layout changes, zero `llama-graph.cpp` edits.

## 1. Zero-Copy UVA Registration (`moe_cache.cuh:42-63`, `llama-model.cpp:1967-2006`)
- Check `cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev) == 1` once at init.
- Add `cudaHostRegisterMapped` to flags: `cudaHostRegisterPortable | cudaHostRegisterReadOnly | cudaHostRegisterMapped`.
- Page-align every registration: `p0 = uintptr_t(ptr) & ~4095ULL`, `p1 = (uintptr_t(ptr) + bytes + 4095ULL) & ~4095ULL`, `reg_bytes = p1 - p0`.
- Handle shared 4 KiB pages between adjacent `mmap`'d tensors without failing:
  - Maintain `q4_page_pins` (`map<uintptr_t, {size_t bytes, int refcnt}>`) and `q4_pins` (`map<const void *, {size_t bytes, void * dev_ptr}>`).
  - On `cudaHostRegister((void*)p0, reg_bytes, flags)`: if `err == cudaErrorAlreadyRegistered`, call `(void)cudaGetLastError()` and still proceed to device-pointer lookup (only treat as failure if already-registered page wasn't covered or lookup fails).
  - Always verify `cudaError_t dp_err = cudaHostGetDevicePointer(&dev_ptr, ptr, 0);` and require `dp_err == cudaSuccess && dev_ptr != nullptr`. Never enable A2 for a tensor without verified `dev_ptr`.
  - On `q4_unpin_tensor`, decrement refcount for its registered page range and call `cudaHostUnregister` only at `refcnt == 0`.
- In `llama-model.cpp:1980`: require full budget for all 120 tensors (~12,656 MiB) when `TURINGSERVE_Q4_A2=1`; if `registered_count != 120`, log warning and fall back cleanly to legacy `mul_mat_id_host_src0`.

## 2. Minimal `mul_mat_vec_q` Diff (`mmvq-q4.cuh`, `mmvq.cu:495-620, 799-829`)
Reuse the existing `typename Args` template parameter in `mul_mat_vec_q` (zero change to `ggml_cuda_mul_mat_vec_q` signature).
```cpp
struct A2KernelArgs {
    const void    * pool_base;          // fixed VRAM cache base for this type bucket
    const void    * host_uva_base;      // verified dev_ptr from cudaHostGetDevicePointer
    const int32_t * d_slot_map_row;     // &d_slot_map[tensor_slot * 256]; -1=miss, >=0=row idx
    int32_t       * d_used_ids_row;     // &d_used_ids[layer * 8] for gate, else nullptr
    const int32_t * d_victim_map_row;   // optional write-through slot map (nullptr when unused)
    uint32_t        pool_stride_blocks; // pool step / ggml_type_size(type)
    uint32_t        host_stride_blocks; // src0->nb[2] / ggml_type_size(type)
};
```
In `mul_mat_vec_q` (`mmvq.cu:527-539`), add `else if constexpr (std::is_same<Args, A2KernelArgs>::value)`:
```cpp
static_assert(ncols_dst == 1 && !has_fusion, "A2 single-token unfused only");
const uint32_t e = uint32_t(ids[channel_dst]);
if (fusion.d_used_ids_row && blockIdx.x == 0 && threadIdx.x == 0 && threadIdx.y == 0) {
    fusion.d_used_ids_row[channel_dst] = int32_t(e); // 1 coalesced write/layer, 0 atomics
}
const int32_t slot = fusion.d_slot_map_row[e];       // block-uniform L2 read
const bool    hit  = (slot >= 0);
const void * vx_eff = hit ? fusion.pool_base : fusion.host_uva_base;
channel_x           = hit ? uint32_t(slot) : e;
const uint32_t sx_eff = hit ? fusion.pool_stride_blocks : fusion.host_stride_blocks;
channel_y           = fastmodulo(channel_dst, nchannels_y);
// Optional single-pass write-through hook (only if d_victim_map_row != nullptr):
// int32_t vslot = (!hit && fusion.d_victim_map_row) ? fusion.d_victim_map_row[e] : -1;
```
- Replace `vx` and `stride_channel_x` in `kbx_offset` (`mmvq.cu:599`) and `vec_dot_q_cuda` (`mmvq.cu:611`):
  `const int kbx_offset = sample_x*stride_sample_x + channel_x*sx_eff + row0*stride_row_x;`
  `tmp[j][i] += vec_dot_q_cuda(vx_eff, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);`
- Non-A2 `Args` instantiations bind `vx_eff = vx`, `sx_eff = stride_channel_x` at compile time (`constexpr`). Bitwise-identical `vec_dot_q_cuda` loop & reduction order.
- Add `q4_a2_project<type>` mirroring `q4_project<type>` (`mmvq.cu:799-829`) with `small_k = (type == GGML_TYPE_IQ4_XS)` for `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, called by `ggml_cuda_q4_a2_project(...)`. Note `nchannels_y = init_fastdiv_values(x.ne[1])` (1 for gate/up, 8 for down).
- Store pre-converted `channel(slot)` (respecting `align_rows`, `moe_cache.cuh:500-504`) directly in `d_slot_map_row[e]`.

## 3. Graph Capture, `d_used_ids` Recording & Host Update Hook (`ggml-cuda.cu`)
Pre-allocate once **before** graph warmup (never inside capture):
- `d_slot_map` (`120 * 256 * 4 B = 120 KiB` VRAM, init `-1`) + pinned `h_slot_map` (`120 KiB`).
- `d_used_ids` (`40 * 8 * 4 B = 1280 B` VRAM) + pinned `h_used_ids` (`1280 B`).
- `unordered_map<const void *, A2Desc>` keyed by `src0->data` -> `{ tensor_slot, layer, pool_base, dev_ptr, pool_stride_blocks, host_stride_blocks, expert_bytes }`.

Required edits in `ggml-cuda.cu`:
1. `ggml_cuda_mul_mat_id` (`:2703`): if A2 enabled and `src0->data` in `A2Desc` map and `dst->ne[2] == 1`, launch `ggml_cuda_q4_a2_project` (quantize `src1` to `Q8_1` via `ctx.pool()`, then `q4_a2_project<type>`) and return.
2. `ggml_cuda_graph_check_compability` (`:3364-3367`): allow host `src[0]->buffer` on `GGML_OP_MUL_MAT_ID` when A2 enabled, `src[0]->data` is registered, and `node->ne[2] == 1`.
3. `ggml_cuda_graph_evaluate_and_capture` (`:4510-4516`): gate off `try_pair` when A2 enabled (`!a2_enabled`).
4. `ggml_cuda_compute_forward` (`:3149-3151`): gate off `prefer_resident` when A2 enabled (it calls `cudaStreamSynchronize` at `moe_cache.cuh:386,399`).
5. Debug assert (`:4524-4531`): allow A2-registered host `src[0]` in non-`NDEBUG` builds.
6. `ggml_backend_cuda_graph_compute` (`:4602-4659`):
   - **Pre-launch (same stream, before `cudaGraphLaunch`)**: if `a2_pending_update_` is set (caller already synced logits from previous token so `h_used_ids` is ready), run CPU LRU + admission (e.g. `freq >= 2`) across all 40 layers from `h_used_ids`, enqueue `cudaMemcpyAsync` H2D for newly promoted experts into evicted pool slots, update `h_slot_map` (new hits -> `channel(slot)`, evicted -> `-1`), enqueue `cudaMemcpyAsync(d_slot_map, h_slot_map, 120 KiB, H2D, stream)`.
   - **Graph capture tail**: enqueue `cudaMemcpyAsync(h_used_ids, d_used_ids, 40*8*4, D2H, stream)` inside the capture immediately after the last layer (or on host right after `cudaGraphLaunch`), piggybacking on the caller's existing end-of-token logit sync — **0 extra syncs**.
   - Set `a2_pending_update_ = true` only for graphs containing A2 `MUL_MAT_ID` nodes (Split 1). On token 0, `d_slot_map` is all `-1` (100% UVA, safe).
   - Fixed pointers (`pool_base`, `dev_ptr`, `d_slot_map_row`, `d_used_ids_row`) mean `properties_changed` stays `false` -> zero graph recapture. Keep `TURINGSERVE_Q4_OVERLAP=0`.

## 4. Verification Checklist (Manual GPU Run Required)
- [ ] Init log reports `120/120` tensors registered with valid `dev_host_ptr` (and `0` unresolved `cudaErrorAlreadyRegistered` failures).
- [ ] Graph debug log / counter confirms Split 1 captured once and replayed via `cudaGraphLaunch` (no eager fallback).
- [ ] `test-q4-rollback` (`TURINGSERVE_Q4_A2=1`, `PROJECT=0`, `ROUTE_BONUS=0`) vs `GGML_CUDA_DISABLE_GRAPHS=1` baseline:
  - [ ] Forced **all-hit** (preloaded slots): byte-exact `cmp` on raw logit binaries.
  - [ ] Forced **all-miss** (`d_slot_map` forced `-1`, 100% UVA): byte-exact `cmp` on raw logit binaries.
  - [ ] **Mixed** (live LRU + post-token promotions): byte-exact `cmp` on raw logit binaries.
- [ ] **32-token greedy parity**: 32 serial `count=1` autoregressive tokens post-warmup; assert 32/32 identical token IDs and byte-exact logits (or report exact max-abs/RMS if non-zero).
- [ ] Rejected-suffix rollback invariant in `test-q4-rollback` (`actual == alternate` bitwise) remains green.
