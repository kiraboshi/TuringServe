#pragma once

// Host-only storage owned by one preallocated dense trace row.
namespace q4_dense {
struct dimensions {
    unsigned x, y, z;
};

struct tile {
    int x, y;
    dimensions grid, block, fixup_grid, fixup_block;
    bool stream_k, check, fixup;
};

template<class Dim>
inline dimensions dims(const Dim & d) {
    return {d.x, d.y, d.z};
}
} // namespace q4_dense
