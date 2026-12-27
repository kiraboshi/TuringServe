#pragma once

#include "common.cuh"

static __global__ void dsv4_hc_pre_gated_f32(
        const char * __restrict__ x,
        const char * __restrict__ w,
        char * __restrict__ dst,
        const int64_t D,
        const int64_t T,
        const size_t x_nb0, const size_t x_nb1, const size_t x_nb2,
        const size_t w_nb0, const size_t w_nb1, const size_t w_nb2,
        const size_t dst_nb1,
        const float scale) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t = blockIdx.y;
    if (i >= D || t >= T) {
        return;
    }

    const char * xt = x + t * x_nb2 + i * x_nb0;
    const char * wt = w + t * w_nb2 + i * w_nb0;

    float acc = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float xv = *(const float *) (xt + c * x_nb1);
        const float gv = *(const float *) (wt + c * w_nb1);
        const float sg = 1.0f / (1.0f + expf(-gv));
        acc += xv * sg;
    }

    float * dt = (float *) (dst + t * dst_nb1);
    dt[i] = acc * scale;
}

static __global__ void dsv4_hc_pre_ungated_f32(
        const char * __restrict__ x,
        const char * __restrict__ w,
        char * __restrict__ dst,
        const int64_t D,
        const int64_t T,
        const size_t x_nb0, const size_t x_nb1, const size_t x_nb2,
        const size_t w_nb1,
        const size_t dst_nb1,
        const float scale) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t = blockIdx.y;
    if (i >= D || t >= T) {
        return;
    }

    const char * xt = x + t * x_nb2 + i * x_nb0;
    const float * wt = (const float *) (w + t * w_nb1);

    float acc = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float xv = *(const float *) (xt + c * x_nb1);
        acc += xv * wt[c];
    }

    float * dt = (float *) (dst + t * dst_nb1);
    dt[i] = acc * scale;
}

static __global__ void dsv4_hc_post_f32(
        const char * __restrict__ x,
        const char * __restrict__ r,
        const char * __restrict__ p,
        const char * __restrict__ comb,
        char * __restrict__ dst,
        const int64_t D,
        const int64_t T,
        const size_t x_nb1,
        const size_t r_nb1, const size_t r_nb2,
        const size_t p_nb1,
        const size_t comb_nb2,
        const size_t dst_nb1, const size_t dst_nb2) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t = blockIdx.y;
    if (i >= D || t >= T) {
        return;
    }

    const float xv = ((const float *) (x + t * x_nb1))[i];
    const float * pt = (const float *) (p + t * p_nb1);

    if (comb == nullptr) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float rv = ((const float *) (r + t * r_nb2 + c * r_nb1))[i];
            float * dt = (float *) (dst + t * dst_nb2 + c * dst_nb1);
            dt[i] = xv * pt[c] + rv;
        }
    } else {
        const float * ct = (const float *) (comb + t * comb_nb2);
        const float r0 = ((const float *) (r + t * r_nb2 + 0 * r_nb1))[i];
        const float r1 = ((const float *) (r + t * r_nb2 + 1 * r_nb1))[i];
        const float r2 = ((const float *) (r + t * r_nb2 + 2 * r_nb1))[i];
        const float r3 = ((const float *) (r + t * r_nb2 + 3 * r_nb1))[i];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float * dt = (float *) (dst + t * dst_nb2 + c * dst_nb1);
            dt[i] = xv * pt[c] + r0 * ct[c] + r1 * ct[4 + c] + r2 * ct[8 + c] + r3 * ct[12 + c];
        }
    }
}

static void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * w = dst->src[1];
    GGML_ASSERT(x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(x->ne[1] == 4 && x->ne[3] == 1);

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;
    const int64_t D = x->ne[0];
    const int64_t T = x->ne[2];
    if (D == 0 || T == 0) {
        return;
    }

    const int threads = 256;
    const dim3 blocks((unsigned int) ((D + threads - 1) / threads), (unsigned int) T, 1);
    cudaStream_t stream = ctx.stream();

    if (gated) {
        dsv4_hc_pre_gated_f32<<<blocks, threads, 0, stream>>>(
                (const char *) x->data, (const char *) w->data, (char *) dst->data,
                D, T,
                x->nb[0], x->nb[1], x->nb[2],
                w->nb[0], w->nb[1], w->nb[2],
                dst->nb[1], scale);
    } else {
        dsv4_hc_pre_ungated_f32<<<blocks, threads, 0, stream>>>(
                (const char *) x->data, (const char *) w->data, (char *) dst->data,
                D, T,
                x->nb[0], x->nb[1], x->nb[2],
                w->nb[1],
                dst->nb[1], scale);
    }
}

static void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x    = dst->src[0];
    const ggml_tensor * r    = dst->src[1];
    const ggml_tensor * p    = dst->src[2];
    const ggml_tensor * comb = dst->src[3];
    GGML_ASSERT(x->type == GGML_TYPE_F32 && r->type == GGML_TYPE_F32 && p->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(r->ne[1] == 4 && r->ne[3] == 1);

    const int64_t D = x->ne[0];
    const int64_t T = x->ne[1];
    if (D == 0 || T == 0) {
        return;
    }

    const int threads = 256;
    const dim3 blocks((unsigned int) ((D + threads - 1) / threads), (unsigned int) T, 1);
    cudaStream_t stream = ctx.stream();

    dsv4_hc_post_f32<<<blocks, threads, 0, stream>>>(
            (const char *) x->data,
            (const char *) r->data,
            (const char *) p->data,
            comb ? (const char *) comb->data : nullptr,
            (char *) dst->data,
            D, T,
            x->nb[1],
            r->nb[1], r->nb[2],
            p->nb[1],
            comb ? comb->nb[2] : 0,
            dst->nb[1], dst->nb[2]);
}
