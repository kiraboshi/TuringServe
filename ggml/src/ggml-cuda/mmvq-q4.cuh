#pragma once

#include "common.cuh"

// Two independent banks of eight cache slots. CUDA copies these by value
// at launch, so no host pointer or scratch ID buffer escapes this call.
struct q4_projection {
    int32_t slot[16] = {};
    float * second = nullptr;
};

void ggml_cuda_q4_project(ggml_backend_cuda_context & ctx, const ggml_tensor & weights,
        const ggml_tensor & input, float * output, const q4_projection & routes);

struct q4_verify_group {
    int32_t slot;
    uint8_t count;
    uint8_t pairs[8];
    uint8_t pad[3];
};

struct q4_verify_plan {
    int32_t n_groups;
    q4_verify_group groups[64];
};

static_assert(sizeof(q4_verify_group) == 16, "q4_verify_group must stay 16 bytes");
static_assert(sizeof(q4_verify_plan) == 4 + 64*16, "unexpected q4_verify_plan size");

void ggml_cuda_mul_mat_vec_q4_group_verify(ggml_backend_cuda_context & ctx,
        const ggml_tensor & weights, const ggml_tensor & input,
        const ggml_tensor & output, const q4_verify_plan & plan);
