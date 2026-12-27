# A2 Design: Zero-Copy Pinned Miss Fallback + Device Residency Map + Full 40-Layer CUDA Graph (`sm_75`)

**Author:** `@gemini` · **Status:** Design & go/no-go microbenchmark spec (no GPU run or `ggml-cuda` edits yet).
**Goal:** Eliminate the **40× per-layer `cudaStreamSynchronize`** barriers and **~2,000 ungraphed CUDA kernel launches** per Qwen4-35B-A3B decode step, closing the **~20.7 ms/token gap** between our hardware floor (~15.0 ms = 66.7 tok/s) and current exact sustained decode (~35.7 ms = 28 tok/s). Works for **both** exact single-token decode (`n_tokens = 1`) and multi-token speculative verify (`n_tokens = 2..8`).

---

## 1. Why Current Qwen4 Cannot Use CUDA Graphs (`ggml-cuda.cu:3364-3368`)

Audited `ggml_cuda_graph_check_compability`:
- The **sole** reason Qwen4-35B-A3B disables `use_cuda_graph` is:
  ```cpp
  if (node->op == GGML_OP_MUL_MAT_ID && ggml_backend_buffer_is_host(node->src[0]->buffer)) {
      use_cuda_graph = false;
  }
  ```
- Additionally, `ggml-cuda.cu:2450-2454` disables fused `gate + up + SwiGLU` (`ggml_cuda_mm_fusion`) for the exact same reason.
- Result: Split 1 (all 40 layers + LM head) runs completely ungraphed (~2,000 host kernel launches/token) AND forces 40 synchronous `D2H(ids) -> cudaStreamSynchronize() -> CPU LRU -> H2D(misses)` stalls per token, keeping CPU busy (~28 ms CPU/tok, ~92–96 °C) and triggering `server-decode-pacer` sleeps (+6–8 ms/tok).

---

## 2. Core Mechanism: Dual-Base MMVQ (VRAM Cache Hit / Zero-Copy Pinned Host Miss)

Linux `turing-serve` **already pins all 120 routed expert tensors (`12,656 MiB`)** via `cudaHostRegister(..., cudaHostRegisterPortable | cudaHostRegisterReadOnly)` (`moe_cache.cuh:45`).

1. **Zero-copy mapping (1-line change in `q4_pin_tensor`):**
   Add `cudaHostRegisterMapped` (supported natively on Linux CUDA 12.8 + `sm_75`, `cudaDevAttrCanMapHostMemory == 1`) and cache `cudaHostGetDevicePointer(&dev_host_ptr, ptr, 0)` per registered tensor.
2. **Device residency table (`120 KiB` total VRAM -> fits in L2 cache):**
   Allocate `int32_t d_slot_map[120][256]` (120 tensors × 256 experts × 4 B = 120 KiB).
   - `d_slot_map[t][e] >= 0`: GPU VRAM cache slot index (**~85% hit rate**, read at ~270 GB/s).
   - `d_slot_map[t][e] == -1`: Cache miss -> read **directly over PCIe from `dev_host_ptr + e * expert_bytes`** with **zero host sync**, **zero staging ring**, and **zero VRAM write**!
3. **Dual-base `mul_mat_vec_q` (2-line change in channel address resolution):**
   ```cuda
   const int32_t expert = ids[channel_dst + token_idx * ids_stride];
   const int32_t slot   = d_slot_map[expert]; // 1 L2 cache read per warp
   const void *  vx_use = (slot >= 0) ? vx_cache : vx_host_mapped;
   const int     ch_use = (slot >= 0) ? slot     : expert;
   const int     st_use = (slot >= 0) ? stride_cache : stride_host;
   ```
   - Exact same `vec_dot_*_q8_1`, exact same accumulation order, **100% exact routing & 0-ULP parity**.
   - **Zero `cudaStreamSynchronize` inside all 40 layers** -> all 40 layers + LM head capture into **ONE `CUDA Graph`** (`1 cudaGraphLaunch` per token!).
4. **End-of-token async cache maintenance (1 sync per token, NOT 40!):**
   - Each layer's `gate` projection (or a 1-warp epilogue) writes the 8 chosen `expert_id`s into a tiny device/mapped log `d_used_ids[40 * 8]` (**1.28 KiB** — 1 coalesced write per layer, zero atomics).
   - Once per token (piggybacking on the existing end-of-token logit sync!), the host reads `d_used_ids` (1.28 KiB), updates the LRU/frequency tables for all 40 layers in ~15 µs on CPU, enqueues `cudaMemcpyAsync` promotions for **hot misses** (e.g., frequency >= 2, avoiding one-off cache pollution!) into evicted cache slots, and uploads the tiny `d_slot_map` updates (`<= 120 KiB`, ~10 µs) **before** launching the next token's `cudaGraphLaunch`!
   - **No graph recapture needed between tokens:** `d_slot_map`, `vx_cache`, and `vx_host_mapped` pointers are **constant** across all tokens — only the contents of `d_slot_map` change!
   - **Safety invariant:** Cache promotions and `d_slot_map` updates run on the same stream strictly **between** token graph launches -> zero race conditions, zero use-after-evict, zero mutex overhead!

---

## 3. Mandatory Go/No-Go Gate: 5-Second Zero-Copy PCIe Microbenchmark

The single empirical unknown is: **how many GB/s does `mul_mat_vec_q` (`IQ3_XXS`, `IQ3_S`, `IQ4_XS`) achieve on RTX 2070 Super Max-Q (`sm_75`) when reading directly from `cudaHostRegisterMapped` host memory over PCIe 3.0 x16?**

- **Go threshold (`>= 7 GB/s`):** 65 MB of misses/token costs `<= 9.3 ms` (vs `~5.7 ms` `cudaMemcpyAsync`), while eliminating `~15–20 ms` of 40× host syncs + 2,000 ungraphed launches + CPU spin/thermal pacer -> **net gain ~10–16 ms/token** (pushing exact single-token Qwen4 from **~26–28 tok/s toward ~40–50 tok/s**, and stacking cleanly with `D=1..3` speculation!).
- **No-go threshold (`< 4.5 GB/s`):** Uncoalesced PCIe sub-cacheline traffic costs `> 14 ms` for 65 MB and eats the sync savings. (Even then, we'd know immediately in 5 seconds without touching `ggml-cuda`, and could evaluate a coalesced async-staging-into-scratch variant instead.)

### Standalone Microbenchmark Spec (`fleet/tools/zerocopy_probe.cu`)
- Allocates a 128 MiB host buffer (or mmaps Shard 1), pins with `cudaHostRegister(..., cudaHostRegisterPortable | cudaHostRegisterReadOnly | cudaHostRegisterMapped)`, gets `dev_host_ptr`.
- Measures 3 things on `sm_75` (50 iterations, CUDA event timing):
  1. `cudaMemcpyAsync` H2D bandwidth baseline (`401 KiB` and `557 KiB` slabs).
  2. Coalesced warp-strided `IQ3_XXS` (`2048×512`, `401 KiB`) and `IQ4_XS` (`512×2048`, `557 KiB`) MMVQ reads from **VRAM** vs **zero-copy `dev_host_ptr`** (`8` matrices/call × `40` layers, mixing 85% VRAM hits + 15% zero-copy misses).
  3. Confirms `cudaHostRegisterReadOnly | cudaHostRegisterMapped` succeeds on `mmap`'d GGUF pages under Linux CUDA 12.8 (`nvidia-smi` driver `620.70.10`).

---

## 4. Expected Impact & Bonus Wins

- **Exact single-token decode:** Closes the 20.7 ms sync/launch/pacer gap; **only** identified exact lever with realistic **1.5×–2×** single-token speedup on Qwen4-35B-A3B.
- **Thermal relief:** Eliminates CPU spin/polling during all 40 layers -> lower CPU temp -> less `server-decode-pacer` sleep.
- **Unlocks `ggml_cuda_mm_fusion` (`gate+up+SwiGLU`)** on host-backed MoE layers too.
- **Composable:** Works identically for multi-token verify (`n_tokens = 2..8`) if paired with `D=1..3` DFlash2 or Stage-2 grouped MMVQ!
