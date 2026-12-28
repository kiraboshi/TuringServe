#pragma once

#include "../ggml-q4-submission.hpp"
#include "dense-tile.hpp"

#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Host selection evidence only. No device operations or tensor contents.
namespace q4_dense {
enum class path { other, mmvq, mmq, split_mmvq, split_mmq };

inline const char * label(path p) {
    switch (p) {
        case path::mmvq:       return "mmvq";
        case path::mmq:        return "mmq";
        case path::split_mmvq: return "split_mmvq";
        case path::split_mmq:  return "split_mmq";
        default:               return "other";
    }
}

inline bool enabled() {
    static const bool on = [] {
        const char * flag = std::getenv("TURINGSERVE_Q4_DENSE_TRACE");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    return on;
}

struct selection {
    path selected = path::other;
    tile launch{};

    tile * direct_mmq() {
        return selected == path::mmq ? &launch : nullptr;
    }
};

class trace {
    struct row {
        int index;
        int type;
        int64_t k, m, n;
        selection choice;
    };
    std::vector<row> rows;
    uint64_t invocation = 0;
    int device = -1;
    const char * mode = nullptr;
    bool replay = false;
    q4_submission::record context{};

public:
    void prepare(int dev, int nodes, bool graph, bool update, q4_submission::record metadata = {}) {
        context = metadata;
        static std::atomic<uint64_t> next{0};
        invocation = next.fetch_add(1, std::memory_order_relaxed) + 1;
        device = dev;
        replay = graph && !update;
        mode = graph ? (update ? "capture" : "replay") : "direct";
        if (!replay) {
            rows.reserve(nodes);
        }
    }

    selection * slot(int index, int type, int64_t k, int64_t m, int64_t n) {
        if (!mode || replay) {
            return nullptr;
        }
        rows.push_back({index, type, k, m, n, {}});
        return &rows.back().choice;
    }

    void flush() const {
        if (!mode) {
            return;
        }
        const auto & src = context.source;
        char origin[160] = "submission=unknown ubatch=unknown request=unknown phase=unknown";
        if (src.submission) {
            if (src.request >= 0 && src.kind != q4_submission::phase::unknown) {
                std::snprintf(origin, sizeof(origin), "submission=%" PRIu64 " ubatch=%u request=%d phase=%s",
                              src.submission, src.ubatch, src.request, q4_submission::name(src.kind));
            } else {
                std::snprintf(origin, sizeof(origin), "submission=%" PRIu64 " ubatch=%u request=unknown phase=unknown",
                              src.submission, src.ubatch);
            }
        }
        char bounds[128] = "split=unknown view=unknown begin=unknown end=unknown";
        if (context.split >= 0) {
            std::snprintf(bounds, sizeof(bounds), "split=%d view=%s begin=%d end=%d", context.split,
                          q4_submission::name(context.part), context.begin, context.end);
        }
        std::fprintf(stderr, "q4-dense invocation=%" PRIu64 " device=%d mode=%s %s %s graph_id=unknown selections=%zu\n",
                     invocation, device, mode, origin, bounds, rows.size());
        for (const auto & r : rows) {
            char detail[384] = {};
            const auto & t = r.choice.launch;
            if (r.choice.selected == path::mmq && t.x) {
                std::snprintf(detail, sizeof(detail),
                        " tile=%d,%d grid=%u,%u,%u block=%u,%u,%u stream_k=%d check=%d fixup=%d"
                        " fixup_grid=%u,%u,%u fixup_block=%u,%u,%u",
                        t.x, t.y, t.grid.x, t.grid.y, t.grid.z, t.block.x, t.block.y, t.block.z,
                        int(t.stream_k), int(t.check), int(t.fixup),
                        t.fixup_grid.x, t.fixup_grid.y, t.fixup_grid.z,
                        t.fixup_block.x, t.fixup_block.y, t.fixup_block.z);
            }
            std::fprintf(stderr, "q4-dense invocation=%" PRIu64 " node=%d path=%s weight_type=%d "
                    "k=%" PRId64 " m=%" PRId64 " n=%" PRId64 "%s\n",
                    invocation, r.index, label(r.choice.selected), r.type, r.k, r.m, r.n, detail);
        }
    }
};
} // namespace q4_dense
