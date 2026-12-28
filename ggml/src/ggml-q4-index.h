#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <unordered_map>

struct turing_expert_key {
    const void * base;
    int32_t      expert;

    bool operator==(const turing_expert_key & o) const {
        return base == o.base && expert == o.expert;
    }
};

struct turing_expert_key_hash {
    size_t operator()(const turing_expert_key & k) const noexcept {
        const size_t h1 = std::hash<const void *>{}(k.base);
        const size_t h2 = std::hash<int32_t>{}(k.expert);
        return h1 ^ (h2 * 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
};

// All access is under the owning cache mutex. A page is never removed or
// reassigned. Pointers to map elements survive unordered_map rehashes.
class q4_slot_index {
    struct page {
        int32_t slots[256];
        page() { std::fill_n(slots, 256, -1); }
    };
    std::unordered_map<const void *, page> pages;
    std::unordered_map<turing_expert_key, int32_t, turing_expert_key_hash> sparse;
    bool enabled = false;

public:
    void init(size_t capacity, bool direct) {
        sparse.reserve(capacity);
        enabled = direct;
        if (enabled) { pages.reserve(120); }
    }

    // One lookup per matrix, shared by both passes. Cap at 40 layers
    // times three projections. Overflow bases always stay sparse.
    int32_t * bind(const void * base) {
        if (!enabled) { return nullptr; }
        auto it = pages.find(base);
        if (it != pages.end()) { return it->second.slots; }
        if (pages.size() >= 120) { return nullptr; }
        return pages[base].slots;
    }

    int32_t lookup(const int32_t * slots, turing_expert_key key) const {
        if (slots && uint32_t(key.expert) < 256) { return slots[key.expert]; }
        auto it = sparse.find(key);
        return it == sparse.end() ? -1 : it->second;
    }

    void insert(int32_t * slots, turing_expert_key key, int32_t slot) {
        if (slots && uint32_t(key.expert) < 256) { slots[key.expert] = slot; }
        else { sparse.emplace(key, slot); }
    }

    void erase(turing_expert_key key) {
        if (enabled && uint32_t(key.expert) < 256) {
            auto it = pages.find(key.base);
            if (it != pages.end()) {
                it->second.slots[key.expert] = -1;
                return;
            }
        }
        sparse.erase(key);
    }
};
