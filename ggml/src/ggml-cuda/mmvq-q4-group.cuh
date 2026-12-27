#pragma once

// Local helpers for Stage-2 expert-grouped cached MMVQ. Included ONLY by mmvq.cu
// so vecdotq.cuh and mmq/fattn translation units stay untouched.

#include "common.cuh"
#include "vecdotq.cuh"

struct q4_dec_iq3_xxs {
    int32_t q[8];
    int32_t ls;
    float   d_w;
};

static __device__ __forceinline__ q4_dec_iq3_xxs decode_weight_block_iq3_xxs(
    const void * __restrict__ vbq, const int & kbx, const int & iqs) {

    const block_iq3_xxs * bq3 = (const block_iq3_xxs *) vbq + kbx;

    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs+1));
    const uint8_t * q3 = (const uint8_t *) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K/16 + iqs/2);

    q4_dec_iq3_xxs dec;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(iq3xxs_grid[q3[l0 + 0]], iq3xxs_grid[q3[l0 + 1]]);
        const uint32_t signs = unpack_ksigns(aux32 >> (7*l0/2));

        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);

        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);

        dec.q[l0 + 0] = grid_l;
        dec.q[l0 + 1] = grid_h;
    }

    dec.ls = aux32 >> 28;
    dec.d_w = __half2float(bq3->d);
    return dec;
}

static __device__ __forceinline__ float dot_decoded_iq3_xxs(
    const q4_dec_iq3_xxs & dec, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);

        sumi = ggml_cuda_dp4a(dec.q[l0 + 0], u0, sumi);
        sumi = ggml_cuda_dp4a(dec.q[l0 + 1], u1, sumi);
    }

    sumi = (dec.ls*sumi + sumi/2)/2;
    const float d = dec.d_w * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

struct q4_dec_iq3_s {
    int32_t q[8];
    int32_t scale;
    float   d_w;
};

static __device__ __forceinline__ q4_dec_iq3_s decode_weight_block_iq3_s(
    const void * __restrict__ vbq, const int & kbx, const int & iqs) {

    const block_iq3_s * bq3 = (const block_iq3_s *) vbq + kbx;

    const int2      qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t * qs        = (const uint8_t *) &qs_packed;

    const int qh = bq3->qh[iqs/2];

    const int       signs_packed_32 = get_int_b2(bq3->signs, iqs/2);
    const uint8_t * signs_packed_8  = (const uint8_t *) &signs_packed_32;

    q4_dec_iq3_s dec;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(
            iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
            iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);

        const int signs0 = __vcmpne4(((signs_packed_8[l0/2] & 0x03) << 7) | ((signs_packed_8[l0/2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0/2] & 0x30) << 3) | ((signs_packed_8[l0/2] & 0xC0) << 17), 0x00000000);

        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);

        dec.q[l0 + 0] = grid_l;
        dec.q[l0 + 1] = grid_h;
    }

    dec.scale = 1 + 2*((bq3->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F);
    dec.d_w = __half2float(bq3->d);
    return dec;
}

static __device__ __forceinline__ float dot_decoded_iq3_s(
    const q4_dec_iq3_s & dec, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);

        sumi = ggml_cuda_dp4a(dec.q[l0 + 0], u0, sumi);
        sumi = ggml_cuda_dp4a(dec.q[l0 + 1], u1, sumi);
    }

    sumi *= dec.scale;

    const float d = dec.d_w * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

struct q4_dec_iq4_xs {
    int32_t q[8];
    int32_t ls;
    float   d_w;
};

static __device__ __forceinline__ q4_dec_iq4_xs decode_weight_block_iq4_xs(
    const void * __restrict__ vbq, const int & kbx, const int & iqs) {

    const block_iq4_xs * bq4 = (const block_iq4_xs *) vbq + kbx;

    q4_dec_iq4_xs dec;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);

        dec.q[2*j + 0] = v.x;
        dec.q[2*j + 1] = v.y;
    }

    dec.ls = ((bq4->scales_l[iqs/8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs/2)) & 0x03) << 4);
    dec.d_w = __half2float(bq4->d);
    return dec;
}

static __device__ __forceinline__ float dot_decoded_iq4_xs(
    const q4_dec_iq4_xs & dec, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {

    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int u0 = get_int_b4(bq8_1[iqs/4].qs, j + 0);
        const int u1 = get_int_b4(bq8_1[iqs/4].qs, j + 4);

        sumi = ggml_cuda_dp4a(dec.q[2*j + 0], u0, sumi);
        sumi = ggml_cuda_dp4a(dec.q[2*j + 1], u1, sumi);
    }

    sumi *= dec.ls - 32;

    const float d = dec.d_w * __low2float(bq8_1[iqs/4].ds);
    return d * sumi;
}
