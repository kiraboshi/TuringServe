#pragma once

#include "llama-arch.h"
#include <cstdlib>
#include <cstring>

// Called after device compatibility checks. Never force mmap on.
inline bool qwen4_demand_map(llm_arch arch, bool use_mmap) {
#if defined(__linux__)
    if (use_mmap && arch == LLM_ARCH_QWEN4EXP) {
        const char * value = std::getenv("TURINGSERVE_Q4_DEMAND_MAP");
        return value && std::strcmp(value, "1") == 0;
    }
#else
    (void) arch;
    (void) use_mmap;
#endif
    return false;
}
