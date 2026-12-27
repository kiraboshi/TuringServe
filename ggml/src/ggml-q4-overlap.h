#pragma once

#include <cstdint>

namespace q4_overlap {

// A batch of three projections shares the same route IDs. At most 24
// slots can have been touched since the last synchronized ID readback.
// All of them are at the head, outside the 16-slot eviction window.
inline bool eligible(int64_t tokens, int64_t used, int64_t experts, int capacity,
                     int64_t input_rows, int64_t output_rows) {
    return tokens == 1 && used == 8 && experts == 256 && capacity >= 64 &&
           (input_rows == 1 || input_rows == used) && output_rows == used;
}

inline int resident_prefix(const int32_t * slots) {
    int k = 0;
    while (k < 8 && slots[k] >= 0) { ++k; }
    return k;
}

} // namespace q4_overlap
