#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace q4_stage_trace {

inline bool requested(const char * value) {
    return value && std::strcmp(value, "1") == 0;
}

struct counter {
    int layer = -1;
    const char * projection = nullptr;
    size_t calls = 0;
    size_t bytes = 0;

    counter(bool enabled, const char * name, int64_t experts, int64_t selected) {
        if (!enabled || experts != 256 || selected != 8 || !name) {
            return;
        }
        // Only emit known labels. Never print caller-provided tensor names.
        if (std::strncmp(name, "blk.", 4) != 0) {
            return;
        }
        const char * suffix = name + 4;
        if (*suffix < '0' || *suffix > '9') {
            return;
        }
        layer = *suffix++ - '0';
        if (*suffix >= '0' && *suffix <= '9') {
            layer = layer * 10 + (*suffix++ - '0');
        }
        if (layer >= 40 || *suffix++ != '.') {
            return;
        }
        if (std::strcmp(suffix, "ffn_gate_exps.weight") == 0) {
            projection = "gate";
        } else if (std::strcmp(suffix, "ffn_up_exps.weight") == 0) {
            projection = "up";
        } else if (std::strcmp(suffix, "ffn_down_exps.weight") == 0) {
            projection = "down";
        }
    }

    void stage(size_t weight_bytes) {
        if (projection) {
            ++calls;
            bytes += weight_bytes;
        }
    }

    void emit(std::FILE * out, int64_t tokens, int used, bool full, size_t unit, bool pinned) const {
        if (projection) {
            std::fprintf(out, "q4-stage layer=%d projection=%s tokens=%lld unique=%d policy=%s "
                         "expert_bytes=%zu weight_bytes=%zu stage_calls=%zu pinned=%d\n",
                         layer, projection, (long long) tokens, used, full ? "full" : "packed",
                         unit, bytes, calls, int(pinned));
        }
    }
};

} // namespace q4_stage_trace
