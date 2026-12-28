// CPU-only graph construction and host copy model. No inference or CUDA calls.
#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

static void check_layout(ggml_context * ctx, ggml_tensor * ids, int tokens,
                         size_t stride, size_t pitch) {
    GGML_ASSERT(ids->type == GGML_TYPE_I32);
    GGML_ASSERT(ids->ne[0] == 8 && ids->ne[1] == tokens && ids->ne[2] == 1 && ids->ne[3] == 1);
    GGML_ASSERT(ids->nb[0] == stride && ids->nb[1] == pitch);
    auto * weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 3, 256);
    auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 1, tokens);
    GGML_ASSERT(ggml_mul_mat_id(ctx, weights, input, ids)->src[2] == ids);

    // Seed graph storage directly. Compare the cache's contiguous row read
    // against the logical IDs, including a deliberately interleaved control.
    for (int t = 0; t < tokens; ++t) {
        auto * row = static_cast<unsigned char *>(ids->data) + t * pitch;
        std::memset(row, 0xff, 7 * stride + sizeof(int32_t));
        for (int32_t i = 0; i < 8; ++i) {
            const int32_t id = 8 * t + i;
            std::memcpy(row + i * stride, &id, sizeof(id));
        }
        int32_t copied[8];
        std::memcpy(copied, row, sizeof(copied));
        for (int i = 0; i < 8; ++i) {
            const int expected = stride == 4 ? 8 * t + i : (i % 2 ? -1 : 8 * t + i / 2);
            GGML_ASSERT(copied[i] == expected);
        }
    }
}

static void run(int tokens) {
    auto * ctx = ggml_init({ 2 * 1024 * 1024, nullptr, false });
    GGML_ASSERT(ctx);
    auto * scores = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, tokens);
    check_layout(ctx, ggml_top_k(ctx, scores, 8), tokens, 4, 32);
    auto * padded = ggml_argsort_top_k(ctx, scores, 8);
    GGML_ASSERT(padded->view_src && padded->view_src->ne[0] == 256);
    check_layout(ctx, padded, tokens, 4, 1024);
    check_layout(ctx, ggml_cont(ctx, padded), tokens, 4, 32);

    auto * storage = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 2, 8, tokens);
    auto * even = ggml_view_3d(ctx, storage, 1, 8, tokens, 8, 64, 0);
    check_layout(ctx, ggml_permute(ctx, even, 2, 0, 1, 3), tokens, 8, 64);
    ggml_free(ctx);
}

int main() {
    run(1);
    run(3);
    std::puts("Route layout checks passed for 1 and 3 tokens");
}
