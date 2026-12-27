#include "gated_delta_net.cuh"
#include "ggml-cuda/common.cuh"

#include <cstring>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// One warp owns a column of a 64x32 state. Keep its two rows per lane
// live across the three updates. Only the final state needs a query dot.
static __global__ void delta_product_3(
        const float * __restrict__ q, const float * __restrict__ k,
        const float * __restrict__ v, const float * __restrict__ gate,
        const float * __restrict__ beta, const float * __restrict__ initial,
        float * __restrict__ dst, int64_t tokens, int heads, int groups) {
    const int lane = threadIdx.x;
    const int col = blockIdx.z * blockDim.y + threadIdx.y;
    const int head = blockIdx.x;
    const int group = head / (heads / groups);
    const int64_t seq = blockIdx.y;
    const int64_t state = ((seq * heads + head) * 32 + col) * 64 + lane;
    float lo = initial[state];
    float hi = initial[state + 32];
    for (int64_t t = seq * tokens; t < (seq + 1) * tokens; ++t) {
        const int64_t qi = (t * groups + group) * 64 + lane;
        const float q0 = q[qi];
        const float q1 = q[qi + 32];
        const float decay = expf(gate[t * heads + head]);
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int64_t ki = ((3*t + j) * groups + group) * 64 + lane;
            const int64_t vi = (3*t + j) * heads + head;
            const float k0 = k[ki];
            const float k1 = k[ki + 32];
            const float g = j == 0 ? decay : 1.0f;
            const float kv = warp_reduce_sum<32>(__fmaf_rn(hi, k1, __fmul_rn(lo, k0)));
            const float delta = __fmaf_rn(-g, kv, v[vi * 32 + col]) * beta[vi];
            // Match the generic sm_75 kernel's rounding even when g is known
            // to be one. Contracting k * delta instead changes greedy tokens.
            lo = __fmaf_rn(g, lo, __fmul_rn(k0, delta));
            hi = __fmaf_rn(g, hi, __fmul_rn(k1, delta));
        }
        const float score = warp_reduce_sum<32>(__fmaf_rn(hi, q1, __fmul_rn(lo, q0)));
        if (lane == 0) {
            dst[(t * heads + head) * 32 + col] = score * 0.125f;
        }
    }
    float * final_state = dst + tokens * gridDim.y * heads * 32;
    final_state[state] = lo;
    final_state[state + 32] = hi;
}
#endif

template <int S_k, bool KDA, bool keep_rs_t>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_k ? ggml_cuda_get_physical_warp_size() : S_k) * 4, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       snapshots,
                                     int64_t       S_v,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int           K,
                                     bool          tree_verify,
                                     int32_t       tree_w0,
                                     int32_t       tree_w1) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    // each warp owns one value column [0..S_v-1], reducing across S_k key rows
    const int      lane     = threadIdx.x;
    const int      col      = blockIdx.z * blockDim.y + threadIdx.y;
    if (col >= S_v) {
        return;
    }

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t attn_score_elems = S_v * H * n_tokens * n_seqs;
    float *       attn_data        = dst;
    float *       state            = dst + attn_score_elems;

    // input state holds s0 only: [S_k, S_v, H, n_seqs] — seq stride is D = H * S_k * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset  = sequence * H * S_k * S_v + h_idx * S_k * S_v;
    const int64_t state_out_offset = (sequence * H + h_idx) * S_k * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_k;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_k ? ggml_cuda_get_physical_warp_size() : S_k;
    static_assert(S_k % warp_size == 0, "S_k must be a multiple of warp_size");
    constexpr int rows_per_lane = (S_k + warp_size - 1) / warp_size;
    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], column col (length S_k) is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * warp_size + lane;
        s_shard[r]  = curr_state[i];
    }

    for (int t = 0; t < n_tokens; t++) {
        if (tree_verify && t > 0) {
            const uint32_t word = static_cast<uint32_t>((t < 4) ? tree_w0 : tree_w1);
            const int8_t p = static_cast<int8_t>((word >> ((t & 3) * 8)) & 0xFFu);
            if (p != t - 1) {
                const int64_t state_size_per_token = S_k * S_v * H * n_seqs;
                const float * p_state = (dst + attn_score_elems) + (int64_t) p * state_size_per_token + state_out_offset;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * warp_size + lane;
                    s_shard[r] = p_state[col * S_k + i];
                }
            }
        }

        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_k : 1);

        const float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * warp_size + lane;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        if constexpr (!KDA) {
            const float g_val = expf(*g_t);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<warp_size>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<warp_size>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // Cache expf(g_t[i]) once per element per token (avoids redundant 2x expf in KDA).
            float g_reg[rows_per_lane];
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                const float g_val = expf(__ldg(g_t + i));
                g_reg[r] = g_val;
                kv_shard += g_val * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<warp_size>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = fmaf(k_reg[r], delta_col, g_reg[r] * s_shard[r]);
                attn_partial = fmaf(s_shard[r], q_reg[r], attn_partial);
            }

            float attn_col = warp_reduce_sum<warp_size>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping:
            //   - linear mode: slot 0 = most recent state, slot s = s tokens back.
            //   - tree_verify mode: slot t = post-node state of tree node t (slot 0 = root).
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int64_t state_size_per_token = S_k * S_v * H * n_seqs; // per-slot stride in output
            const int target_slot = tree_verify ? t : ((int) n_tokens - 1 - t);
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = snapshots + target_slot * state_size_per_token + state_out_offset;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * warp_size + lane;
                    curr_state[col * S_k + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * warp_size + lane;
            state[col * S_k + i] = s_shard[r];
        }
    }
}

template <bool KDA, bool keep_rs_t>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * snapshots,
        int64_t S_k,   int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int K, bool tree_verify, int32_t tree_w0, int32_t tree_w1,
        cudaStream_t stream) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int num_warps = 4;
    dim3      grid_dims(H, n_seqs, (S_v + num_warps - 1) / num_warps);
    dim3      block_dims(warp_size <= S_k ? warp_size : S_k, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    switch (S_k) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, snapshots, S_v, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, K, tree_verify, tree_w0, tree_w1);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<32, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, snapshots, S_v, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, K, tree_verify, tree_w0, tree_w1);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<64, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, snapshots, S_v, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, K, tree_verify, tree_w0, tree_w1);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, snapshots, S_v, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, K, tree_verify, tree_w0, tree_w1);
            break;
        }
        default:
            GGML_ABORT("fatal error: unsupported GATED_DELTA_NET S_k=%lld", (long long) S_k);
            break;
    }
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float * snapshots) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_k      = neq0;
    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    GGML_ASSERT(neq0 == nek0);
    const bool kda = (src_g->ne[0] == S_k);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (ggml_get_op_params_i32(dst, 6) == 3) {
        GGML_ASSERT(S_k == 64 && S_v == 32 && n_tokens == 3*neq2 && H % neq1 == 0);
        delta_product_3<<<dim3(H, n_seqs, 8), dim3(32, 4), 0, ctx.stream()>>>(
            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, neq2, H, neq1);
        return;
    }
#endif

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_k);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_k, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;
    if (!snapshots) {
        snapshots = dst_d + S_v * H * n_tokens * n_seqs;
    }
    const int32_t n_tree_nodes = ggml_get_op_params_i32(dst, 3);
    const bool tree_verify = (n_tree_nodes > 0);
    int32_t tree_w0 = 0;
    int32_t tree_w1 = 0;
    if (tree_verify) {
        GGML_ASSERT(n_tree_nodes == n_tokens && n_tree_nodes <= 8 && n_seqs == 1 && K >= n_tokens);
        tree_w0 = ggml_get_op_params_i32(dst, 4);
        tree_w1 = ggml_get_op_params_i32(dst, 5);
        int8_t parents[8];
        std::memcpy(&parents[0], &tree_w0, sizeof(tree_w0));
        std::memcpy(&parents[4], &tree_w1, sizeof(tree_w1));
        GGML_ASSERT(parents[0] == -1);
        for (int32_t i = 1; i < n_tree_nodes; ++i) {
            GGML_ASSERT(parents[i] >= 0 && parents[i] < i);
        }
    }

    if (kda) {
        if (keep_rs) {
            launch_gated_delta_net<true, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, snapshots,
                S_k, S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, K, tree_verify, tree_w0, tree_w1, stream);
        } else {
            launch_gated_delta_net<true, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, snapshots,
                S_k, S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, K, tree_verify, tree_w0, tree_w1, stream);
        }
    } else {
        if (keep_rs) {
            launch_gated_delta_net<false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, snapshots,
                S_k, S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, K, tree_verify, tree_w0, tree_w1, stream);
        } else {
            launch_gated_delta_net<false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, snapshots,
                S_k, S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, K, tree_verify, tree_w0, tree_w1, stream);
        }
    }
}
