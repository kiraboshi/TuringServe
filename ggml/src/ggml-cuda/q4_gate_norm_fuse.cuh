#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "ggml.h"
#include "ggml-cuda.h"
#include "ggml-cuda/common.cuh"

struct ggml_cuda_q4_alpha_gate_fuse_stats {
    std::atomic<uint64_t> fused{0};

    ~ggml_cuda_q4_alpha_gate_fuse_stats() {
        const uint64_t n = fused.load(std::memory_order_relaxed);
        if (n > 0) {
            fprintf(stderr, "[q4-alpha-gate-fuse] fused=%llu kernels_saved=%llu\n",
                    (unsigned long long) n, (unsigned long long) (2 * n));
        }
    }
};

struct ggml_cuda_q4_gated_norm_fuse_stats {
    std::atomic<uint64_t> fused{0};
    std::atomic<uint64_t> kernels_saved{0};

    ~ggml_cuda_q4_gated_norm_fuse_stats() {
        const uint64_t n = fused.load(std::memory_order_relaxed);
        const uint64_t k = kernels_saved.load(std::memory_order_relaxed);
        if (n > 0) {
            fprintf(stderr, "[q4-gated-norm-fuse] fused=%llu kernels_saved=%llu\n",
                    (unsigned long long) n, (unsigned long long) k);
        }
    }
};

static __global__ void q4_alpha_gate_f32(
        const float * __restrict__ a,
        const float * __restrict__ dt,
        const float * __restrict__ sa,
        float * __restrict__ dst,
        const int ne0,
        const int ne1,
        const int ne2,
        const int64_t n_total,
        const int64_t a_s1, const int64_t a_s2, const int64_t a_s3,
        const int64_t dt_s1, const int64_t dt_s2, const int64_t dt_s3,
        const int64_t sa_s1, const int64_t sa_s2, const int64_t sa_s3) {
    ggml_cuda_pdl_lc();
    const int64_t idx = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n_total) {
        return;
    }

    const int64_t i0 = idx % ne0;
    const int64_t t1 = idx / ne0;
    const int64_t i1 = t1 % ne1;
    const int64_t t2 = t1 / ne1;
    const int64_t i2 = t2 % ne2;
    const int64_t i3 = t2 / ne2;

    ggml_cuda_pdl_sync();
    const float ab = a[i0 + i1 * a_s1 + i2 * a_s2 + i3 * a_s3] + dt[i0 + i1 * dt_s1 + i2 * dt_s2 + i3 * dt_s3];
    const float sp = (ab > 20.0f) ? ab : logf(1.0f + expf(ab));
    const float wv = sa[i0 + i1 * sa_s1 + i2 * sa_s2 + i3 * sa_s3];
    dst[idx] = sp * wv;
}

static void ggml_cuda_op_q4_alpha_gate_fuse(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * alpha,
        const ggml_tensor * dt,
        const ggml_tensor * sa,
        ggml_tensor *       dst) {
    const int64_t ne0 = dst->ne[0];
    const int64_t ne1 = dst->ne[1];
    const int64_t ne2 = dst->ne[2];
    const int64_t n_total = ggml_nelements(dst);
    if (n_total <= 0) {
        return;
    }

    const dim3 block_dims(256, 1, 1);
    const dim3 blocks_num((unsigned int) ((n_total + 255) / 256), 1, 1);
    cudaStream_t stream = ctx.stream();

    ggml_cuda_kernel_launch(q4_alpha_gate_f32,
            ggml_cuda_kernel_launch_params{blocks_num, block_dims, 0, stream},
            (const float *) alpha->data, (const float *) dt->data, (const float *) sa->data,
            (float *) dst->data,
            (int) ne0, (int) ne1, (int) ne2, n_total,
            (int64_t) (alpha->nb[1] / sizeof(float)), (int64_t) (alpha->nb[2] / sizeof(float)), (int64_t) (alpha->nb[3] / sizeof(float)),
            dt->ne[1] == 1 ? (int64_t) 0 : (int64_t) (dt->nb[1] / sizeof(float)),
            dt->ne[2] == 1 ? (int64_t) 0 : (int64_t) (dt->nb[2] / sizeof(float)),
            dt->ne[3] == 1 ? (int64_t) 0 : (int64_t) (dt->nb[3] / sizeof(float)),
            sa->ne[1] == 1 ? (int64_t) 0 : (int64_t) (sa->nb[1] / sizeof(float)),
            sa->ne[2] == 1 ? (int64_t) 0 : (int64_t) (sa->nb[2] / sizeof(float)),
            sa->ne[3] == 1 ? (int64_t) 0 : (int64_t) (sa->nb[3] / sizeof(float)));
}

template <int block_size>
static __global__ void q4_gated_norm_mul_f32(
        const float * __restrict__ x,
        const float * __restrict__ mul,
        const float * __restrict__ gate,
        float * __restrict__ dst,
        const int ncols,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const float eps) {
    ggml_cuda_pdl_lc();
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row       = blockIdx.x;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;

    x    += sample * stride_sample + channel * stride_channel + row * stride_row;
    mul  += sample * mul_stride_sample + channel * mul_stride_channel + row * mul_stride_row;
    const int64_t off = ((int64_t) sample * nchannels + channel) * nrows + row;
    gate += off * ncols;
    dst  += off * ncols;

    float tmp = 0.0f;

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    for (int col = tid; col < ncols; col += block_size) {
        const float norm_v = scale * x[col] * mul[col];
        const float sig_v  = 1.0f / (1.0f + expf(-gate[col]));
        dst[col] = norm_v * sig_v;
    }
}

static void ggml_cuda_op_q4_gated_norm_fuse(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * rms_node,
        const ggml_tensor * weights,
        const ggml_tensor * gate,
        ggml_tensor *       dst) {
    const ggml_tensor * input = rms_node->src[0];
    float eps = 0.0f;
    memcpy(&eps, rms_node->op_params, sizeof(float));

    const int ncols      = (int) input->ne[0];
    const int nrows      = (int) input->ne[1];
    const int nchannels  = (int) input->ne[2];
    const int nsamples   = (int) input->ne[3];

    const dim3 blocks_num(nrows, nchannels, nsamples);
    cudaStream_t stream = ctx.stream();

    const int64_t mul_s01 = weights->ne[1] == 1 ? 0 : (int64_t) (weights->nb[1] / sizeof(float));
    const int64_t mul_s02 = weights->ne[2] == 1 ? 0 : (int64_t) (weights->nb[2] / sizeof(float));
    const int64_t mul_s03 = weights->ne[3] == 1 ? 0 : (int64_t) (weights->nb[3] / sizeof(float));

    if (ncols < 1024) {
        const dim3 block_dims(256, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, stream};
        ggml_cuda_kernel_launch(q4_gated_norm_mul_f32<256>, launch_params,
                (const float *) input->data, (const float *) weights->data,
                (const float *) gate->data, (float *) dst->data,
                ncols,
                (int64_t) (input->nb[1] / sizeof(float)), (int64_t) (input->nb[2] / sizeof(float)), (int64_t) (input->nb[3] / sizeof(float)),
                mul_s01, mul_s02, mul_s03, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, stream};
        ggml_cuda_kernel_launch(q4_gated_norm_mul_f32<1024>, launch_params,
                (const float *) input->data, (const float *) weights->data,
                (const float *) gate->data, (float *) dst->data,
                ncols,
                (int64_t) (input->nb[1] / sizeof(float)), (int64_t) (input->nb[2] / sizeof(float)), (int64_t) (input->nb[3] / sizeof(float)),
                mul_s01, mul_s02, mul_s03, eps);
    }
}
