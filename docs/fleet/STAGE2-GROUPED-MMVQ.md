# Stage-2 Design: Expert-Grouped Multi-Token Cached MMVQ (`sm_75`)

**Author:** `@gemini` · **Status:** Design ready (implementation held until Window A1 `VERIFY_DMA=1` replay numbers establish DMA vs compute split).
**Goal:** Cut multi-token speculative verification (`n_tokens = 2..8`) VRAM weight reads and IQ3/IQ4 dequantization ALU by **~37–48%** with **zero routing change**, **zero extra VRAM**, and **exact numerical parity** with `mul_mat_vec_q_moe`.

---

## 1. Bottleneck in Current `mul_mat_vec_q_moe` (`ggml/src/ggml-cuda/mmvq.cu:740-785`)

When `TURINGSERVE_Q4_WIDE=1` runs cached verification (`n_tokens = 2..8`, `n_exp_used = 8`):
- `mul_mat_vec_q_moe` launches `grid = (nrows_x / 2, 8)`, `block = (32, n_tokens)`.
- Warp `(blockIdx.y = k_slot, threadIdx.y = token_idx)` independently reads `channel_x = ids[k_slot + token_idx * 8]` and streams the entire 401–557 KiB quantized expert matrix from VRAM.
- **Zero cross-row expert grouping:** In `Qwen4-verification.md` replay traces, width-4 has ~785 unique / 1,256 total assignments (**37% duplicates**) and width-8 has ~1,332 unique / 2,560 total (**48% duplicates**). At width 8 that is **~3.30 GiB** of VRAM reads + redundant `iq3xxs_grid` / `iq3s_grid` LUT unpacks per verify step instead of **~1.72 GiB**.
- Every projection also allocates `ids_dev` and posts an async H2D copy (120 extra tiny copies/verify).

---

## 2. Host-Side Grouping & `__grid_constant__` Plan (`moe_cache.cuh`)

`moe_cache.cuh` already holds `remapped_host[0 .. ne_ids-1]` (`ne_ids = 8 * n_tokens <= 64`) on CPU before launching MMVQ. Group identical cached slot channels in `< 1 µs` on CPU (exact same routing, zero device alloc, zero H2D `ids` copy):

```cpp
// mmvq-q4.cuh
struct q4_verify_group {
    int32_t slot;      // cached GPU channel index (row-aligned if align_rows)
    uint8_t count;     // 1..8 pairs sharing this cached expert
    uint8_t pairs[8];  // packed (token_idx << 3) | k_slot  (token_idx in 0..7, k_slot in 0..7)
    uint8_t pad[3];
}; // 16 bytes

struct q4_verify_plan {
    int32_t         n_groups;    // 1..64 unique cached slots (mean ~33 at width 8)
    q4_verify_group groups[64];  // 1,028 bytes total -> fits __grid_constant__ with 0 spills
};
```

- **Grouping rule:** For `t in [0, n_tokens)` and `k in [0, 8)`, lookup `ch = channel(remapped_host[t*8 + k])` in a tiny linear/hash table of `<= 64` entries; append `(t << 3) | k` to that group. (One token never selects the same expert twice in top-8, so `count <= n_tokens <= 8` always.)
- **Gate+Up reuse:** Because `gate_exps` and `up_exps` share `ids`, `src1`, and Pool 0 (`IQ3_XXS`), an optional Phase-2b can quantize `src1` to `Q8_1` **once** for both projections (saving 40 `quantize_row_q8_1_cuda` launches/verify). Start with standalone grouped `ggml_cuda_q4_verify_project` first for clean A/B isolation.

---

## 3. Dequant-Once, Dot-M-Times Kernel (`mmvq.cu`)

Restrict specializations to the three SM75 Qwen4 expert formats (`IQ3_XXS`, `IQ3_S`, `IQ4_XS`). All three in `vecdotq.cuh` (`lines 1109, 1148, 1411`) share the exact same structure: expensive weight load + LUT unpack (`iq3xxs_grid` / `iq3s_grid` / `kvalues_iq4nl`) producing 8 packed `int32` vectors, followed by 8 cheap `dp4a` instructions against `block_q8_1`.

### Kernel Geometry & Register Budget (`sm_75`) — updated per `@codex` review
- **Launch:** `grid = ((nrows_x + 4 * RPB - 1) / (4 * RPB), plan.n_groups)`, `block = (32, 4)` (**4 warps per CTA**, each warp `threadIdx.y` handling adjacent rows `row0 + threadIdx.y * RPB` of the same unique expert `blockIdx.y`).
  - Avoids `sm_75`'s 16-CTAs/SM cap (4 warps/CTA reaches 32 warps/SM at just 8 CTAs/SM) AND gives **4× L1 cache reuse** of the `Q8_1` activations across warps in the same CTA.
  - Grid occupancy at width 8 (`n_groups ≈ 33`, `RPB = 1` or `2`): `64–128 × 33 = 2,112–4,224` CTAs (`512` rows) or `8,448–16,896` CTAs (`2048` rows) — saturates all 40 SMs on RTX 2070.
- **L1 activation residency:** `n_tokens <= 8` quantized `Q8_1` inputs are only `8 × 2.1 KiB = 17 KiB` (gate/up) or `8 × 8 × 0.54 KiB = 35 KiB` (down) — **100% resident in Turing's 64 KiB L1 cache**.
- **Zero local-memory indexing (`LDL`/`STL`):** Never dynamically index `acc[RPB][p]` or `ys[p]` by runtime `p`. Use a single kernel launch with **uniform CTA branching** on `g.count` (identical across all 4 warps in the CTA) into templated buckets **`M ∈ {1, 2, 4, 8}`**:
  1. `if (g.count == 1) run<1>(...); else if (g.count <= 2) run<2>(...); else if (g.count <= 4) run<4>(...); else run<8>(...);`
  2. Inside `run<M>`: `#pragma unroll` over compile-time `p = 0 .. M-1`. For inactive lanes `p >= g.count`, clamp pointer `ys[p] = ys[0]` so loads are valid and guard only the final scatter store with `if (p < g.count)`.
  3. Verify compiled SASS with `nvcc --ptxas-options=-v` and `cuobjdump -sass` (`0` stack frame, `0` `LDL`/`STL`).
- **Inner loop (dequant once -> dot `M` tokens, TRUE 0-ULP parity per `@kimi` review):**
  1. Refactor each `vec_dot_{iq3_xxs,iq3_s,iq4_xs}_q8_1` in `vecdotq.cuh` into two `__device__ __forceinline__` helpers:
     - `decode_weight_block_<type>(vbq, kbx, iqs)` -> returns a small register struct of decoded integer weights + integer scale + `float d_w` (all independent of `bq8_1`).
     - `dot_decoded_<type>(dec, bq8_1, iqs)` -> runs the **identical** `dp4a` order, per-slice integer scaling (`(ls*sumi + sumi/2)/2` for `IQ3_XXS`, `sumi*(1 + 2*sc)` for `IQ3_S`, `sumi*(ls - 32)` for `IQ4_XS`), and returns `float d * sumi`.
     - Existing `vec_dot_*_q8_1` simply calls `dot_decoded(decode_weight_block(...), ...)` -> single-token behavior is byte-identical by construction.
  2. Warp reads `const q4_verify_group g = plan.groups[blockIdx.y];` from `__grid_constant__`, keeping `RPB = 2` (matching `mul_mat_vec_q_moe_launch` `mmvq.cu:869`), identical `kbx = threadIdx.x / (qi/vdr)`, `blocks_per_iter = vdr * 32 / qi`, `kqs = vdr * (threadIdx.x % (qi/vdr))`, and `channel_y = fastmodulo(k_slot, nchannels_y)`.
  3. Loop `for (int kbx = ...; kbx < blocks_per_row_x; kbx += blocks_per_iter)`:
     - Call `const auto dec = decode_weight_block_<type>(vx, kbx_offset + r*stride_row_x + kbx, kqs);` **once**.
     - Fully unrolled `#pragma unroll` for `p = 0 .. M-1`: `tmp[r][p] += dot_decoded_<type>(dec, &ys[p][kby], kqs);` (exact per-`(kbx, kqs)` float addition order!).
  4. Warp-reduce `tmp[r][p]` via `warp_reduce_sum<32>` and scatter (for `p < g.count`) directly to `dst[k_slot * stride_channel_dst + tok * stride_col_dst + row0 + r]`.
  5. Note: if `RPB = 2` at `M = 8` causes register pressure/spills in `ptxas -v`, fall back to `RPB = 1` (two sequential row iterations inside the `M = 8` bucket, still identical per-row `kbx` order -> still 0-ULP parity!).

---

## 4. Safety, Gating & Verification Plan

- **Off-by-default env switch:** `TURINGSERVE_Q4_GROUP_VERIFY=1` (requires `TURINGSERVE_Q4_WIDE=1`, `TURINGSERVE_Q4_VERIFY_DMA=1`, `n_tokens in [2..8]`, `n_exp_used == 8`, `cc == GGML_CUDA_CC_TURING`, `type in {IQ3_XXS, IQ3_S, IQ4_XS}`). Falls back to standard `ggml_cuda_mul_mat_vec_q` otherwise.
- **Correctness check:** Run `test-q4-rollback` at widths 2, 4, 8 with `TURINGSERVE_Q4_GROUP_VERIFY=0` vs `1` and compare saved FP32 logit binaries (expected **0 ULP / byte-identical** because `kbx` accumulation order and warp reduction order are identical!).
- **Expected impact:** On width-8 verify (`~1,332` unique vs `2,560` total), cuts expert VRAM reads & IQ3 LUT dequant by **~48%** (est. **-12 to -20 ms/verify**) and eliminates 120 H2D `ids` copies/verify, stacking directly on top of `@kimi`'s `VERIFY_DMA=1` DMA win.
