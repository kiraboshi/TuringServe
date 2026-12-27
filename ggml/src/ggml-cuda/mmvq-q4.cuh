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
