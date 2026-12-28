#pragma once

#include "llama.h"
#include "../ggml/src/ggml-q4-submission.hpp"

#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace q4_provenance {
using phase = q4_submission::phase;

struct row {
    int request = -1;
    phase kind = phase::unknown;
};

inline bool enabled() {
    static const bool on = [] {
        const char * value = std::getenv("TURINGSERVE_Q4_ROW_TRACE");
        return value && std::strcmp(value, "1") == 0;
    }();
    return on;
}

// Borrowed only across the synchronous entry to decode. The allocator copies it.
struct slice {
    const row * first = nullptr;
    size_t count = 0;
};

struct batch_rows {
    std::vector<row> rows;

    void mark(int begin, int end, int request, phase kind) {
        if (begin < 0 || end <= begin) {
            return;
        }
        rows.resize(begin);
        rows.resize(end, row{request, kind});
    }

    slice view(size_t offset, size_t count) const {
        if (!count || offset > rows.size() || count > rows.size() - offset) {
            return {};
        }
        return {rows.data() + offset, count};
    }

    void copy(slice part, size_t expected) {
        rows.clear();
        if (part.first && part.count == expected) {
            rows.assign(part.first, part.first + part.count);
        }
    }

    row remap(const std::vector<int32_t> & indices) const {
        row result;
        for (int32_t i : indices) {
            if (i < 0 || size_t(i) >= rows.size()) {
                return {};
            }
            const row & current = rows[i];
            if (current.request < 0 || current.kind == phase::unknown ||
                    (result.request >= 0 && (current.request != result.request || current.kind != result.kind))) {
                return {};
            }
            result = current;
        }
        return result;
    }
};

inline uint64_t next_submission() {
    static std::atomic<uint64_t> next{0};
    return next.fetch_add(1, std::memory_order_relaxed) + 1;
}

inline void emit(uint64_t submission, unsigned ubatch, row tag) {
    const char * name = tag.kind == phase::prefill ? "prefill" :
                        tag.kind == phase::decode  ? "decode"  :
                        tag.kind == phase::verify  ? "verify"  : "unknown";
    if (tag.request < 0 || tag.kind == phase::unknown) {
        std::fprintf(stderr, "q4-row submission=%" PRIu64 " ubatch=%u request=unknown phase=unknown\n",
                     submission, ubatch);
    } else {
        std::fprintf(stderr, "q4-row submission=%" PRIu64 " ubatch=%u request=%d phase=%s\n",
                     submission, ubatch, tag.request, name);
    }
}

// Stack-owned for exactly one synchronous host call. Exceptions and interrupted
// calls deliberately leave an unmatched begin instead of inventing a return.
struct attempt {
    const slice labels;
    const uint64_t id = next_submission();
    unsigned count = 0;

    explicit attempt(slice part) : labels(part) {
        std::fprintf(stderr, "q4-row submission=%" PRIu64 " event=begin\n", id);
    }

    q4_submission::origin record(row tag) {
        emit(id, count, tag);
        return {id, count++, tag.request, tag.kind};
    }

    void host_return(int ret) const {
        std::fprintf(stderr, "q4-row submission=%" PRIu64 " event=host_return ret=%d ubatches=%u\n",
                     id, ret, count);
    }
};

// Private server/libllama bridge. No changes to llama_batch or the public decoder.
LLAMA_API int32_t decode(llama_context * ctx, llama_batch batch, slice part);
} // namespace q4_provenance
