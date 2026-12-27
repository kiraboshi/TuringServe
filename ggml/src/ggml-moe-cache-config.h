#pragma once

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>

struct turing_moe_cache_config {
    int64_t requested_mb; // 0 = disabled, -2 = stream-only, -1 = auto budget, >0 = fixed MiB budget
    bool    enabled;
    bool    stream_only;
};

inline turing_moe_cache_config turing_moe_cache_parse_env(const char * value) {
    turing_moe_cache_config cfg = { 0, false, false };
    if (value == nullptr || value[0] == '\0') {
        return cfg;
    }
    if (std::strcmp(value, "stream") == 0) {
        cfg.requested_mb = -2;
    } else if (std::strcmp(value, "auto") == 0) {
        cfg.requested_mb = -1;
    } else {
        errno = 0;
        char * end = nullptr;
        const long long parsed = std::strtoll(value, &end, 10);
        if (end == value || *end != '\0' || errno != 0) {
            return cfg;
        }
        if (parsed == -2) {
            cfg.requested_mb = -2;
        } else if (parsed < 0) {
            cfg.requested_mb = -1;
        } else {
            cfg.requested_mb = (int64_t) parsed;
        }
    }
    cfg.enabled     = cfg.requested_mb != 0;
    cfg.stream_only = cfg.requested_mb == -2;
    return cfg;
}

inline const turing_moe_cache_config & turing_moe_cache_config_cached() {
    static const turing_moe_cache_config cached = turing_moe_cache_parse_env(std::getenv("TURINGSERVE_EXPERT_CACHE_MB"));
    return cached;
}
