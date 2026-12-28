#pragma once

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

class trace {
    struct row {
        int index;
        int type;
        int64_t k, m, n;
        path selected;
    };
    std::vector<row> rows;
    uint64_t invocation = 0;
    int device = -1;
    const char * mode = nullptr;
    bool replay = false;

public:
    void prepare(int dev, int nodes, bool graph, bool update) {
        static std::atomic<uint64_t> next{0};
        invocation = next.fetch_add(1, std::memory_order_relaxed) + 1;
        device = dev;
        replay = graph && !update;
        mode = graph ? (update ? "capture" : "replay") : "direct";
        if (!replay) {
            rows.reserve(nodes);
        }
    }

    path * slot(int index, int type, int64_t k, int64_t m, int64_t n) {
        if (!mode || replay) {
            return nullptr;
        }
        rows.push_back({index, type, k, m, n, path::other});
        return &rows.back().selected;
    }

    void flush() const {
        if (!mode) {
            return;
        }
        std::fprintf(stderr, "q4-dense invocation=%" PRIu64 " device=%d mode=%s request=unknown phase=unknown "
                "ubatch=unknown split=unknown graph_id=unknown selections=%zu\n", invocation, device, mode, rows.size());
        for (const auto & r : rows) {
            std::fprintf(stderr, "q4-dense invocation=%" PRIu64 " node=%d path=%s weight_type=%d "
                    "k=%" PRId64 " m=%" PRId64 " n=%" PRId64 "\n",
                    invocation, r.index, label(r.selected), r.type, r.k, r.m, r.n);
        }
    }
};
} // namespace q4_dense
