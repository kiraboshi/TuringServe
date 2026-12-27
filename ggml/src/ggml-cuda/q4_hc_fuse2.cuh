#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>

#include "ggml.h"
#include "ggml-cuda.h"
#include "ggml-cuda/common.cuh"

struct ggml_cuda_q4_hc_fuse2_stats {
    std::atomic<uint64_t> moe_wsum{0};
    std::atomic<uint64_t> moe_wsum_shexp{0};

    ~ggml_cuda_q4_hc_fuse2_stats() {
        const uint64_t a = moe_wsum.load(std::memory_order_relaxed);
        const uint64_t b = moe_wsum_shexp.load(std::memory_order_relaxed);
        if (a + b > 0) {
            fprintf(stderr, "[q4-hc-fuse2] moe_wsum=%llu moe_wsum_shexp=%llu kernels_saved=%llu\n",
                    (unsigned long long) a, (unsigned long long) b,
                    (unsigned long long) (7 * a + 9 * b));
        }
    }
};

static __global__ void q4_moe_wsum_f32(
        const char * __restrict__ e_in,
        const char * __restrict__ w,
        const char * __restrict__ shexp,
        const char * __restrict__ sg,
        char * __restrict__ dst,
        const int64_t D,
        const size_t e_nb0, const size_t e_nb1, const size_t e_nb2,
        const size_t w_nb1, const size_t w_nb2,
        const size_t sh_nb0, const size_t sh_nb1,
        const size_t sg_nb_row,
        const size_t dst_nb1) {
    const int64_t d = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t = blockIdx.y;
    if (d >= D) {
        return;
    }

    const char * e_t = e_in + t * e_nb2 + d * e_nb0;
    const char * w_t = w   + t * w_nb2;

    float acc = __fmul_rn(*(const float *) (e_t), *(const float *) (w_t));
#pragma unroll
    for (int k = 1; k < 8; ++k) {
        const float ev = *(const float *) (e_t + (size_t) k * e_nb1);
        const float wv = *(const float *) (w_t + (size_t) k * w_nb1);
        acc = __fadd_rn(acc, __fmul_rn(ev, wv));
    }

    if (shexp != nullptr) {
        const float shv = *(const float *) (shexp + t * sh_nb1 + d * sh_nb0);
        const float sgv = *(const float *) (sg    + t * sg_nb_row);
        acc = __fadd_rn(acc, __fmul_rn(shv, sgv));
    }

    *(float *) (dst + t * dst_nb1 + d * sizeof(float)) = acc;
}

static void ggml_cuda_op_q4_moe_wsum(ggml_backend_cuda_context & ctx,
                                     const ggml_tensor * mulw,
                                     const ggml_tensor * shexp_mul,
                                     ggml_tensor * dst) {
    const ggml_tensor * e_in = mulw->src[0];
    const ggml_tensor * w    = mulw->src[1];

    const ggml_tensor * shexp = shexp_mul ? shexp_mul->src[0] : nullptr;
    const ggml_tensor * sg    = shexp_mul ? shexp_mul->src[1] : nullptr;

    const int64_t D = dst->ne[0];
    const int64_t T = dst->ne[1];
    if (D == 0 || T == 0) {
        return;
    }

    const size_t sg_nb_row = shexp_mul ? (sg->ne[1] == T ? sg->nb[1] : sg->nb[2]) : 0;

    const int threads = 256;
    const dim3 blocks((unsigned int) ((D + threads - 1) / threads), (unsigned int) T, 1);
    cudaStream_t stream = ctx.stream();

    q4_moe_wsum_f32<<<blocks, threads, 0, stream>>>(
            (const char *) e_in->data,
            (const char *) w->data,
            shexp ? (const char *) shexp->data : nullptr,
            sg    ? (const char *) sg->data    : nullptr,
            (char *) dst->data,
            D,
            e_in->nb[0], e_in->nb[1], e_in->nb[2],
            w->nb[1], w->nb[2],
            shexp ? shexp->nb[0] : 0, shexp ? shexp->nb[1] : 0,
            sg_nb_row,
            dst->nb[1]);
}
