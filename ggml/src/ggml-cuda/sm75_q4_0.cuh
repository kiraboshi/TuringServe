#pragma once

#include "common.cuh"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

// Hardware-tailored Turing sm_75 Q4_0 SoA pre-packed layout + kernels:
//   - Unified sequential 4-bit SoA layout:
//       w_seq: [M, K/8] uint32_t (16-byte aligned uint4 per 32-weight block, 8 consecutive k per uint32)
//       w_d:   [M, K/32] half    (contiguous fp16 block scales, no 18-byte AoS misalignment)
//   - Prefill (N >= 32): exact lossless W4A8 using 2x Turing INT4 mma.sync.aligned.m8n8k32
//       b = 16 * b_hi (s4) + b_lo (u4), dot(q - 8, b) = (u4.u4(q, b_lo) + 16*u4.s4(q, b_hi)) - 8*sum(b)
//       BM=128, BN=64, BK=128, single-buffered (~20.5 KiB smem -> 2 blocks/SM on Turing 64 KiB smem/SM).
//   - Decode (N == 1): 128-bit coalesced uint4 SoA GEMV using __dp4a + pre-summed s_x.
//   - Buffer-scoped cache attached to ggml_backend_cuda_buffer_context so entries are freed
//     automatically on buffer destruction (zero leaks, zero dangling/reused pointer bugs).
//   - Controlled via GGML_CUDA_SM75_INT4 env var:
//       0 = disabled / stock MMQ+MMVQ (default until end-to-end prefill beats stream-K MMQ)
//       1 = prefill m8n8k32 + decode SoA uint4 GEMV
//       2 = prefill m8n8k32 only (stock MMVQ for decode)
//       5 = decode SoA uint4 Q8_1 GEMV only (stock MMQ for prefill)

struct sm75_q4_0_entry {
    uint32_t * w_seq = nullptr;
    half *     w_d   = nullptr;
    int64_t    M     = 0;
    int64_t    K     = 0;
    size_t     bytes = 0;
};

static inline std::atomic<size_t> & sm75_q4_0_total_cached_bytes() {
    static std::atomic<size_t> total{0};
    return total;
}

struct sm75_q4_0_buffer_cache {
    std::atomic<bool> has_entries{false};
    std::mutex mutex;
    std::unordered_map<const void *, sm75_q4_0_entry> entries;

    void clear() {
        if (!has_entries.load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex);
        for (auto & kv : entries) {
            if (kv.second.w_seq) {
                cudaFree(kv.second.w_seq);
            }
            if (kv.second.w_d) {
                cudaFree(kv.second.w_d);
            }
            sm75_q4_0_total_cached_bytes().fetch_sub(kv.second.bytes, std::memory_order_relaxed);
        }
        entries.clear();
        has_entries.store(false, std::memory_order_release);
    }

    ~sm75_q4_0_buffer_cache() {
        clear();
    }
};

static inline int sm75_q4_0_mode() {
    static const int mode = []() {
        const char * env = std::getenv("GGML_CUDA_SM75_INT4");
        if (!env || !env[0]) {
            return 0;
        }
        return std::atoi(env);
    }();
    return mode;
}

static __global__ void sm75_repack_q4_0_to_soa_kernel(
        const block_q4_0 * __restrict__ src,
        uint4 * __restrict__ dst_seq,
        half * __restrict__ dst_d,
        int64_t n_blocks) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_blocks) {
        return;
    }
    const block_q4_0 * b = src + idx;
    uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t q_lo = b->qs[i];
        const uint32_t q_hi = b->qs[i + 8];
        w0 |= (q_lo & 0x0Fu) << (i * 4);
        w1 |= (q_hi & 0x0Fu) << (i * 4);
        w2 |= (q_lo >> 4)    << (i * 4);
        w3 |= (q_hi >> 4)    << (i * 4);
    }
    dst_seq[idx] = make_uint4(w0, w1, w2, w3);
    dst_d[idx]   = b->d;
}

static __global__ void sm75_quant_f32_q8_1_planes_kernel(
        const float * __restrict__ X,
        uint32_t * __restrict__ X_lo,
        uint32_t * __restrict__ X_hi,
        half2 * __restrict__ X_ds,
        int N, int K) {
    const int nb  = K / 32;
    const int idx = blockIdx.x * blockDim.y + threadIdx.y;
    if (idx >= N * nb) {
        return;
    }
    const int lane = threadIdx.x;
    const float v = X[(size_t) idx * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d  = amax / 127.0f;
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-128, min(127, q));
    int sum_q = q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_q += __shfl_xor_sync(0xffffffffu, sum_q, off);
    }
    if (lane == 0) {
        X_ds[idx] = __halves2half2(__float2half(d), __float2half(d * (float) sum_q));
    }
    uint32_t w_lo = ((uint32_t)(q & 0x0F)) << ((lane & 7) * 4);
    uint32_t w_hi = ((uint32_t)((q >> 4) & 0x0F)) << ((lane & 7) * 4);
    w_lo |= __shfl_xor_sync(0xffffffffu, w_lo, 1);
    w_lo |= __shfl_xor_sync(0xffffffffu, w_lo, 2);
    w_lo |= __shfl_xor_sync(0xffffffffu, w_lo, 4);
    w_hi |= __shfl_xor_sync(0xffffffffu, w_hi, 1);
    w_hi |= __shfl_xor_sync(0xffffffffu, w_hi, 2);
    w_hi |= __shfl_xor_sync(0xffffffffu, w_hi, 4);
    if ((lane & 7) == 0) {
        X_lo[idx * 4 + (lane >> 3)] = w_lo;
        X_hi[idx * 4 + (lane >> 3)] = w_hi;
    }
}

static __global__ void sm75_quant_f32_q8_1_even_odd_kernel(
        const float * __restrict__ X,
        int4 * __restrict__ X_even,
        int4 * __restrict__ X_odd,
        half2 * __restrict__ X_ds,
        int K) {
    const int nb  = K / 32;
    const int idx = blockIdx.x * blockDim.y + threadIdx.y;
    if (idx >= nb) {
        return;
    }
    const int lane = threadIdx.x;
    const float v = X[(size_t) idx * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d  = amax / 127.0f;
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-128, min(127, q));
    int sum_q = q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_q += __shfl_xor_sync(0xffffffffu, sum_q, off);
    }
    if (lane == 0) {
        X_ds[idx] = __halves2half2(__float2half(d), __float2half(d * (float) sum_q));
    }
    // Pack even lanes (0,2,4,6) and odd lanes (1,3,5,7) into 4 uint32 words each
    const int slot = (lane & 7) >> 1;
    uint32_t we = ((lane & 1) == 0) ? ((uint32_t)(q & 0xFF) << (slot * 8)) : 0u;
    uint32_t wo = ((lane & 1) == 1) ? ((uint32_t)(q & 0xFF) << (slot * 8)) : 0u;
    we |= __shfl_xor_sync(0xffffffffu, we, 2);
    we |= __shfl_xor_sync(0xffffffffu, we, 4);
    wo |= __shfl_xor_sync(0xffffffffu, wo, 2);
    wo |= __shfl_xor_sync(0xffffffffu, wo, 4);
    if ((lane & 7) == 0) {
        reinterpret_cast<uint32_t *>(X_even)[idx * 4 + (lane >> 3)] = we;
    }
    if ((lane & 7) == 1) {
        reinterpret_cast<uint32_t *>(X_odd)[idx * 4 + (lane >> 3)] = wo;
    }
}

template <int NWARPS>
static __global__ void sm75_gemv_q4_0_soa_kernel(
        const uint4 * __restrict__ W_seq,
        const half * __restrict__ W_d,
        const int4 * __restrict__ X_even,
        const int4 * __restrict__ X_odd,
        const half2 * __restrict__ X_ds,
        float * __restrict__ y,
        int M, int K) {
    const int row = blockIdx.x * NWARPS + threadIdx.y;
    if (row >= M) {
        return;
    }
    const int nb = K / 32;
    const uint4 * wr = W_seq + (size_t) row * nb;
    const half  * dr = W_d   + (size_t) row * nb;
    float sum = 0.0f;
    for (int b = threadIdx.x; b < nb; b += 32) {
        const uint4 qv = __ldg(wr + b);
        const float d_w = __half2float(__ldg(dr + b));
        const half2 ds_x = __ldg(X_ds + b);
        const float d_x = __low2float(ds_x);
        const float s_x = __high2float(ds_x);
        const int4 xe = __ldg(X_even + b);
        const int4 xo = __ldg(X_odd  + b);
        int dot = 0;
        dot = __dp4a((int)(qv.x & 0x0F0F0F0Fu),        xe.x, dot);
        dot = __dp4a((int)((qv.x >> 4) & 0x0F0F0F0Fu), xo.x, dot);
        dot = __dp4a((int)(qv.y & 0x0F0F0F0Fu),        xe.y, dot);
        dot = __dp4a((int)((qv.y >> 4) & 0x0F0F0F0Fu), xo.y, dot);
        dot = __dp4a((int)(qv.z & 0x0F0F0F0Fu),        xe.z, dot);
        dot = __dp4a((int)((qv.z >> 4) & 0x0F0F0F0Fu), xo.z, dot);
        dot = __dp4a((int)(qv.w & 0x0F0F0F0Fu),        xe.w, dot);
        dot = __dp4a((int)((qv.w >> 4) & 0x0F0F0F0Fu), xo.w, dot);
        sum = fmaf(d_w, fmaf(d_x, (float) dot, -8.0f * s_x), sum);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    }
    if (threadIdx.x == 0) {
        y[row] = sum;
    }
}

template <int NWARPS>
static __global__ void sm75_gemv_q4_0_soa_f32_kernel(
        const uint4 * __restrict__ W_seq,
        const half * __restrict__ W_d,
        const float4 * __restrict__ X4,
        float * __restrict__ y,
        int M, int K) {
    const int row = blockIdx.x * NWARPS + threadIdx.y;
    if (row >= M) {
        return;
    }
    const int nb = K / 32;
    const uint4 * wr = W_seq + (size_t) row * nb;
    const half  * dr = W_d   + (size_t) row * nb;
    float sum = 0.0f;
    for (int b = threadIdx.x; b < nb; b += 32) {
        const uint4 qv = __ldg(wr + b);
        const float d_w = __half2float(__ldg(dr + b));
        const float4 * xb = X4 + b * 8;
        float bdot = 0.0f, xsum = 0.0f;
        const uint32_t words[4] = { qv.x, qv.y, qv.z, qv.w };
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t w = words[g];
            const float4 xa = __ldg(xb + g * 2 + 0);
            const float4 xc = __ldg(xb + g * 2 + 1);
            xsum += (xa.x + xa.y + xa.z + xa.w) + (xc.x + xc.y + xc.z + xc.w);
            bdot = fmaf((float)((w >>  0) & 0xFu), xa.x, bdot);
            bdot = fmaf((float)((w >>  4) & 0xFu), xa.y, bdot);
            bdot = fmaf((float)((w >>  8) & 0xFu), xa.z, bdot);
            bdot = fmaf((float)((w >> 12) & 0xFu), xa.w, bdot);
            bdot = fmaf((float)((w >> 16) & 0xFu), xc.x, bdot);
            bdot = fmaf((float)((w >> 20) & 0xFu), xc.y, bdot);
            bdot = fmaf((float)((w >> 24) & 0xFu), xc.z, bdot);
            bdot = fmaf((float)((w >> 28) & 0xFu), xc.w, bdot);
        }
        sum = fmaf(d_w, fmaf(-8.0f, xsum, bdot), sum);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    }
    if (threadIdx.x == 0) {
        y[row] = sum;
    }
}

// Smaller BM=64, BN=64 tile (14.75 KiB smem -> 4 blocks/SM = 100% occupancy on Turing 40 SMs)
// used when BM=128,BN=64 would leave SMs idle (e.g. pp64 or small M projections).
static __global__ void __launch_bounds__(256, 3) sm75_gemm_q4_0_w4a8_m8n8k32_64x64_kernel(
        const uint32_t * __restrict__ W_seq,
        const half * __restrict__ W_d,
        const uint32_t * __restrict__ X_lo,
        const uint32_t * __restrict__ X_hi,
        const half2 * __restrict__ X_ds,
        float * __restrict__ C,
        int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_TURING
    constexpr int BM = 64, BN = 64, NBK = 4;
    __shared__ uint32_t sW[BM][NBK * 4 + 1];
    __shared__ uint32_t sXlo[BN][NBK * 4 + 1];
    __shared__ uint32_t sXhi[BN][NBK * 4 + 1];
    __shared__ float sWd[BM][NBK];
    __shared__ half2 sXds[BN][NBK];

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int wid = threadIdx.y;
    const int wm = (wid >> 1) * 16;
    const int wn = (wid & 1) * 32;
    const int lane = threadIdx.x;
    const int group = lane >> 2;
    const int lt = lane & 3;
    const int nb_total = K / 32;
    const int stride_u32 = K / 8;
    const int wr = tid / NBK, wb = tid % NBK;

    float acc[2][4][2] = {};
    for (int k0 = 0; k0 < nb_total; k0 += NBK) {
        const int gm = bm + wr, gx = bn + wr;
        if (gm < M) {
            const uint4 q = __ldg(reinterpret_cast<const uint4 *>(W_seq + (size_t) gm * stride_u32 + (k0 + wb) * 4));
            sW[wr][wb*4+0]=q.x; sW[wr][wb*4+1]=q.y; sW[wr][wb*4+2]=q.z; sW[wr][wb*4+3]=q.w;
            sWd[wr][wb] = __half2float(__ldg(W_d + (size_t) gm * nb_total + k0 + wb));
        } else {
            sW[wr][wb*4+0]=sW[wr][wb*4+1]=sW[wr][wb*4+2]=sW[wr][wb*4+3]=0u;
            sWd[wr][wb]=0.0f;
        }
        if (gx < N) {
            const uint4 ql = __ldg(reinterpret_cast<const uint4 *>(X_lo + (size_t) gx * stride_u32 + (k0 + wb) * 4));
            const uint4 qh = __ldg(reinterpret_cast<const uint4 *>(X_hi + (size_t) gx * stride_u32 + (k0 + wb) * 4));
            sXlo[wr][wb*4+0]=ql.x; sXlo[wr][wb*4+1]=ql.y; sXlo[wr][wb*4+2]=ql.z; sXlo[wr][wb*4+3]=ql.w;
            sXhi[wr][wb*4+0]=qh.x; sXhi[wr][wb*4+1]=qh.y; sXhi[wr][wb*4+2]=qh.z; sXhi[wr][wb*4+3]=qh.w;
            sXds[wr][wb] = __ldg(X_ds + (size_t) gx * nb_total + k0 + wb);
        } else {
            sXlo[wr][wb*4+0]=sXlo[wr][wb*4+1]=sXlo[wr][wb*4+2]=sXlo[wr][wb*4+3]=0u;
            sXhi[wr][wb*4+0]=sXhi[wr][wb*4+1]=sXhi[wr][wb*4+2]=sXhi[wr][wb*4+3]=0u;
            sXds[wr][wb] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
        }
        __syncthreads();

#pragma unroll
        for (int bk = 0; bk < NBK; ++bk) {
            const uint32_t a0 = sW[wm + group][bk * 4 + lt];
            const uint32_t a1 = sW[wm + 8 + group][bk * 4 + lt];
            const float dW0 = sWd[wm + group][bk];
            const float dW1 = sWd[wm + 8 + group][bk];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t blo = sXlo[wn + nt * 8 + group][bk * 4 + lt];
                const uint32_t bhi = sXhi[wn + nt * 8 + group][bk * 4 + lt];
                const half2 ds0 = sXds[wn + nt * 8 + lt * 2 + 0][bk];
                const half2 ds1 = sXds[wn + nt * 8 + lt * 2 + 1][bk];
                const float dX0 = __low2float(ds0), sX0 = __high2float(ds0);
                const float dX1 = __low2float(ds1), sX1 = __high2float(ds1);
                int lo0 = 0, lo1 = 0, hi0 = 0, hi1 = 0;
                asm("mma.sync.aligned.m8n8k32.row.col.s32.u4.u4.s32 {%0,%1},{%2},{%3},{%0,%1};"
                    : "+r"(lo0), "+r"(lo1) : "r"(a0), "r"(blo));
                asm("mma.sync.aligned.m8n8k32.row.col.s32.u4.s4.s32 {%0,%1},{%2},{%3},{%0,%1};"
                    : "+r"(hi0), "+r"(hi1) : "r"(a0), "r"(bhi));
                acc[0][nt][0] = fmaf(dW0, fmaf((float)(lo0 + (hi0 << 4)), dX0, -8.0f * sX0), acc[0][nt][0]);
                acc[0][nt][1] = fmaf(dW0, fmaf((float)(lo1 + (hi1 << 4)), dX1, -8.0f * sX1), acc[0][nt][1]);

                lo0 = lo1 = hi0 = hi1 = 0;
                asm("mma.sync.aligned.m8n8k32.row.col.s32.u4.u4.s32 {%0,%1},{%2},{%3},{%0,%1};"
                    : "+r"(lo0), "+r"(lo1) : "r"(a1), "r"(blo));
                asm("mma.sync.aligned.m8n8k32.row.col.s32.u4.s4.s32 {%0,%1},{%2},{%3},{%0,%1};"
                    : "+r"(hi0), "+r"(hi1) : "r"(a1), "r"(bhi));
                acc[1][nt][0] = fmaf(dW1, fmaf((float)(lo0 + (hi0 << 4)), dX0, -8.0f * sX0), acc[1][nt][0]);
                acc[1][nt][1] = fmaf(dW1, fmaf((float)(lo1 + (hi1 << 4)), dX1, -8.0f * sX1), acc[1][nt][1]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int m_row = bm + wm + mt * 8 + group;
        if (m_row < M) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n0 = bn + wn + nt * 8 + lt * 2 + 0;
                const int n1 = bn + wn + nt * 8 + lt * 2 + 1;
                if (n0 < N) C[(size_t) n0 * M + m_row] = acc[mt][nt][0];
                if (n1 < N) C[(size_t) n1 * M + m_row] = acc[mt][nt][1];
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_seq, W_d, X_lo, X_hi, X_ds, C, M, N, K);
    NO_DEVICE_CODE;
#endif
}

static __global__ void __launch_bounds__(256, 2) sm75_gemm_q4_0_w4a8_m8n8k32_sb_kernel(
        const uint32_t * __restrict__ W_seq,
        const half * __restrict__ W_d,
        const uint32_t * __restrict__ X_lo,
        const uint32_t * __restrict__ X_hi,
        const half2 * __restrict__ X_ds,
        float * __restrict__ C,
        int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_TURING
    constexpr int BM = 128, BN = 64, NBK = 4;
    __shared__ uint32_t sW[BM][NBK * 4 + 1];
    __shared__ uint32_t sXlo[BN][NBK * 4 + 1];
    __shared__ uint32_t sXhi[BN][NBK * 4 + 1];
    __shared__ float sWd[BM][NBK];
    __shared__ half2 sXds[BN][NBK];

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int wid = threadIdx.y;
    const int wm = (wid >> 1) * 32;
    const int wn = (wid & 1) * 32;
    const int lane = threadIdx.x;
    const int group = lane >> 2;
    const int lt = lane & 3;
    const int nb_total = K / 32;
    const int stride_u32 = K / 8;
    const int wr0 = tid / NBK, wb = tid % NBK, wr1 = wr0 + 64;

    float acc[4][4][2] = {};
    for (int k0 = 0; k0 < nb_total; k0 += NBK) {
        const int g0 = bm + wr0, g1 = bm + wr1, gx = bn + wr0;
        if (g0 < M) {
            const uint4 q = __ldg(reinterpret_cast<const uint4 *>(W_seq + (size_t) g0 * stride_u32 + (k0 + wb) * 4));
            sW[wr0][wb*4+0]=q.x; sW[wr0][wb*4+1]=q.y; sW[wr0][wb*4+2]=q.z; sW[wr0][wb*4+3]=q.w;
            sWd[wr0][wb] = __half2float(__ldg(W_d + (size_t) g0 * nb_total + k0 + wb));
        } else {
            sW[wr0][wb*4+0]=sW[wr0][wb*4+1]=sW[wr0][wb*4+2]=sW[wr0][wb*4+3]=0u;
            sWd[wr0][wb]=0.0f;
        }
        if (g1 < M) {
            const uint4 q = __ldg(reinterpret_cast<const uint4 *>(W_seq + (size_t) g1 * stride_u32 + (k0 + wb) * 4));
            sW[wr1][wb*4+0]=q.x; sW[wr1][wb*4+1]=q.y; sW[wr1][wb*4+2]=q.z; sW[wr1][wb*4+3]=q.w;
            sWd[wr1][wb] = __half2float(__ldg(W_d + (size_t) g1 * nb_total + k0 + wb));
        } else {
            sW[wr1][wb*4+0]=sW[wr1][wb*4+1]=sW[wr1][wb*4+2]=sW[wr1][wb*4+3]=0u;
            sWd[wr1][wb]=0.0f;
        }
        if (gx < N) {
            const uint4 ql = __ldg(reinterpret_cast<const uint4 *>(X_lo + (size_t) gx * stride_u32 + (k0 + wb) * 4));
            const uint4 qh = __ldg(reinterpret_cast<const uint4 *>(X_hi + (size_t) gx * stride_u32 + (k0 + wb) * 4));
            sXlo[wr0][wb*4+0]=ql.x; sXlo[wr0][wb*4+1]=ql.y; sXlo[wr0][wb*4+2]=ql.z; sXlo[wr0][wb*4+3]=ql.w;
            sXhi[wr0][wb*4+0]=qh.x; sXhi[wr0][wb*4+1]=qh.y; sXhi[wr0][wb*4+2]=qh.z; sXhi[wr0][wb*4+3]=qh.w;
            sXds[wr0][wb] = __ldg(X_ds + (size_t) gx * nb_total + k0 + wb);
        } else {
            sXlo[wr0][wb*4+0]=sXlo[wr0][wb*4+1]=sXlo[wr0][wb*4+2]=sXlo[wr0][wb*4+3]=0u;
            sXhi[wr0][wb*4+0]=sXhi[wr0][wb*4+1]=sXhi[wr0][wb*4+2]=sXhi[wr0][wb*4+3]=0u;
            sXds[wr0][wb] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
        }
        __syncthreads();

#pragma unroll
        for (int bk = 0; bk < NBK; ++bk) {
            uint32_t a[4];
            float dW[4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                a[mt]  = sW[wm + mt * 8 + group][bk * 4 + lt];
                dW[mt] = sWd[wm + mt * 8 + group][bk];
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t blo = sXlo[wn + nt * 8 + group][bk * 4 + lt];
                const uint32_t bhi = sXhi[wn + nt * 8 + group][bk * 4 + lt];
                const half2 ds0 = sXds[wn + nt * 8 + lt * 2 + 0][bk];
                const half2 ds1 = sXds[wn + nt * 8 + lt * 2 + 1][bk];
                const float dX0 = __low2float(ds0), sX0 = __high2float(ds0);
                const float dX1 = __low2float(ds1), sX1 = __high2float(ds1);
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    int lo0 = 0, lo1 = 0, hi0 = 0, hi1 = 0;
                    asm("mma.sync.aligned.m8n8k32.row.col.s32.u4.u4.s32 {%0,%1},{%2},{%3},{%0,%1};"
                        : "+r"(lo0), "+r"(lo1) : "r"(a[mt]), "r"(blo));
                    asm("mma.sync.aligned.m8n8k32.row.col.s32.u4.s4.s32 {%0,%1},{%2},{%3},{%0,%1};"
                        : "+r"(hi0), "+r"(hi1) : "r"(a[mt]), "r"(bhi));
                    const float dot0 = (float)(lo0 + (hi0 << 4));
                    const float dot1 = (float)(lo1 + (hi1 << 4));
                    acc[mt][nt][0] = fmaf(dW[mt], fmaf(dot0, dX0, -8.0f * sX0), acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(dW[mt], fmaf(dot1, dX1, -8.0f * sX1), acc[mt][nt][1]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int m_row = bm + wm + mt * 8 + group;
        if (m_row < M) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n0 = bn + wn + nt * 8 + lt * 2 + 0;
                const int n1 = bn + wn + nt * 8 + lt * 2 + 1;
                if (n0 < N) C[(size_t) n0 * M + m_row] = acc[mt][nt][0];
                if (n1 < N) C[(size_t) n1 * M + m_row] = acc[mt][nt][1];
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_seq, W_d, X_lo, X_hi, X_ds, C, M, N, K);
    NO_DEVICE_CODE;
#endif
}

static inline bool sm75_try_mul_mat_q4_0(
        ggml_backend_cuda_context & ctx,
        sm75_q4_0_buffer_cache & cache,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    const int mode = sm75_q4_0_mode();
    if (mode <= 0) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc != GGML_CUDA_CC_TURING || !turing_mma_available(cc)) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q4_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    if (K <= 0 || M <= 0 || (K % 128) != 0) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    const bool use_decode  = (N == 1) && (mode == 1 || mode == 3 || mode == 4 || mode == 5);
    const bool use_prefill = (N >= 32) && (mode == 1 || mode == 2 || mode == 3);
    if (!use_decode && !use_prefill) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    sm75_q4_0_entry entry;
    bool found = false;
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        auto it = cache.entries.find(src0->data);
        if (it != cache.entries.end() && it->second.M == M && it->second.K == K) {
            entry = it->second;
            found = true;
        }
    }

    if (!found) {
        // Never cudaMalloc during CUDA graph capture.
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
            return false;
        }
        const int64_t n_blocks = M * (K / 32);
        const size_t qs_bytes  = (size_t) n_blocks * 16;
        const size_t d_bytes   = (size_t) n_blocks * sizeof(half);
        const size_t need      = qs_bytes + d_bytes;
        const size_t max_cache = 2ULL * 1024 * 1024 * 1024;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            return false;
        }
        if (need > free_b / 2 || sm75_q4_0_total_cached_bytes().load(std::memory_order_relaxed) + need > max_cache) {
            return false;
        }

        uint32_t * w_seq = nullptr;
        half * w_d = nullptr;
        if (cudaMalloc(&w_seq, qs_bytes) != cudaSuccess) {
            return false;
        }
        if (cudaMalloc(&w_d, d_bytes) != cudaSuccess) {
            cudaFree(w_seq);
            return false;
        }
        const int threads = 256;
        const int blocks  = (int)((n_blocks + threads - 1) / threads);
        sm75_repack_q4_0_to_soa_kernel<<<blocks, threads, 0, stream>>>(
            (const block_q4_0 *) src0->data, (uint4 *) w_seq, w_d, n_blocks);
        CUDA_CHECK(cudaGetLastError());

        entry = { w_seq, w_d, M, K, need };
        std::lock_guard<std::mutex> lock(cache.mutex);
        auto ins = cache.entries.emplace(src0->data, entry);
        if (ins.second) {
            cache.has_entries.store(true, std::memory_order_release);
            sm75_q4_0_total_cached_bytes().fetch_add(need, std::memory_order_relaxed);
        } else {
            // Concurrent insert beat us; keep existing if compatible.
            cudaFree(w_seq);
            cudaFree(w_d);
            entry = ins.first->second;
            if (entry.M != M || entry.K != K) {
                return false;
            }
        }
    }

    const int nb = (int)(K / 32);
    const float * x_d = (const float *) src1->data;
    float * y_d = (float *) dst->data;

    if (use_decode) {
        if (mode == 3 || mode == 4) {
            // Single fused kernel: reads X in float4 from L1/L2, zero quant kernel launch!
            sm75_gemv_q4_0_soa_f32_kernel<4><<<(int)((M + 3) / 4), dim3(32, 4), 0, stream>>>(
                (const uint4 *) entry.w_seq, entry.w_d, (const float4 *) x_d, y_d, (int) M, (int) K);
            return true;
        }
        ggml_cuda_pool_alloc<int4>  x_even(ctx.pool(), (size_t) nb);
        ggml_cuda_pool_alloc<int4>  x_odd(ctx.pool(),  (size_t) nb);
        ggml_cuda_pool_alloc<half2> x_ds(ctx.pool(),   (size_t) nb);
        sm75_quant_f32_q8_1_even_odd_kernel<<<(nb + 3) / 4, dim3(32, 4), 0, stream>>>(
            x_d, x_even.get(), x_odd.get(), x_ds.get(), (int) K);
        sm75_gemv_q4_0_soa_kernel<4><<<(int)((M + 3) / 4), dim3(32, 4), 0, stream>>>(
            (const uint4 *) entry.w_seq, entry.w_d, x_even.get(), x_odd.get(), x_ds.get(), y_d, (int) M, (int) K);
        return true;
    } else {
        const size_t n_u32 = (size_t) N * (size_t)(K / 8);
        const size_t n_ds  = (size_t) N * (size_t) nb;
        ggml_cuda_pool_alloc<uint32_t> x_lo(ctx.pool(), n_u32);
        ggml_cuda_pool_alloc<uint32_t> x_hi(ctx.pool(), n_u32);
        ggml_cuda_pool_alloc<half2>    x_ds(ctx.pool(), n_ds);
        sm75_quant_f32_q8_1_planes_kernel<<<(int)((n_ds + 7) / 8), dim3(32, 8), 0, stream>>>(
            x_d, x_lo.get(), x_hi.get(), x_ds.get(), (int) N, (int) K);
        const int64_t g128 = ((N + 63) / 64) * ((M + 127) / 128);
        dim3 block(32, 8);
        if (g128 < 80) {
            dim3 grid((unsigned int)((N + 63) / 64), (unsigned int)((M + 63) / 64));
            sm75_gemm_q4_0_w4a8_m8n8k32_64x64_kernel<<<grid, block, 0, stream>>>(
                entry.w_seq, entry.w_d, x_lo.get(), x_hi.get(), x_ds.get(), y_d, (int) M, (int) N, (int) K);
        } else {
            dim3 grid((unsigned int)((N + 63) / 64), (unsigned int)((M + 127) / 128));
            sm75_gemm_q4_0_w4a8_m8n8k32_sb_kernel<<<grid, block, 0, stream>>>(
                entry.w_seq, entry.w_d, x_lo.get(), x_hi.get(), x_ds.get(), y_d, (int) M, (int) N, (int) K);
        }
        return true;
    }
}
