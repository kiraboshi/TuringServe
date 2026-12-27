#pragma once

#include <cstddef>
#include <cstdint>

namespace q4_pools {

// Qwen4-35B-A3B UD-Q2_K_XL, 2048 x 512, 4096 quant blocks.
// Allocate in proportion to 80 gate/up and 24 + 16 down matrices.
struct pool {
    size_t stride;
    size_t offset;
    int first;
    int count;
    int head;
    int tail;
};

inline int layout(pool (&p)[3], size_t budget, size_t original, bool split, int scratch) {
    const size_t unit[] = {4096 * 98, 4096 * 110, 4096 * 136};
    const int ratio[] = {10, 3, 2};
    const size_t batch = 10*unit[0] + 3*unit[1] + 2*unit[2];
    const int groups = int(budget / batch);
    int first = 0;
    size_t offset = 0;
    for (int i = 0; i < (split ? 3 : 1); ++i) {
        const size_t stride = split ? unit[i] : original;
        const int count = split ? groups * ratio[i] : int(budget / stride);
        if (count < 64 + scratch) { return 0; }
        p[i] = {stride, offset, first, count, first, first + count - scratch - 1};
        offset += count * stride;
        first += count;
    }
    return first;
}

struct history {
    uint32_t step = 0;
    uint32_t seen[256] = {};
    bool touch(int id, uint32_t window) {
        const uint32_t last = seen[id];
        seen[id] = step;
        return last && step - last <= window;
    }
};

} // namespace q4_pools
