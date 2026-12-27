#include "../ggml/src/ggml-q4-pools.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

#define GGML_ASSERT(x) assert(x)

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

struct op_input {
    const void * base;
    int bucket;
    int32_t n_experts;
    int n_tokens;
    std::vector<int32_t> ids;
};

struct op_output {
    std::vector<int32_t> remapped;
    std::vector<int32_t> touched_global_s; // s returned for each non-cold touch_or_insert call
    std::vector<uint8_t> touch_hit;        // hit flag for each touch_or_insert call
    uint64_t local_hits = 0;
    uint64_t local_misses = 0;
    uint64_t bypass = 0;
};

// Exact original LRU + unordered_map logic from moe_cache.cuh (pre-patch).
struct RefLRU {
    struct slot_node {
        uint8_t heat = 0;
        turing_expert_key key  = { nullptr, -1 };
        int32_t           prev = -1;
        int32_t           next = -1;
        bool              used = false;
    };

    q4_pools::pool pools_[3] = {};
    std::vector<slot_node> slots_;
    std::unordered_map<turing_expert_key, int32_t, turing_expert_key_hash> key_to_slot_;
    std::unordered_map<const void *, q4_pools::history> history_;
    bool heat_layers_on = true;
    int window_ = 0;
    int scratch_ = 0;

    int32_t touch_or_insert_locked(q4_pools::pool & pool, const void * base, int32_t expert, bool & hit) {
        const turing_expert_key key{ base, expert };
        auto it = key_to_slot_.find(key);
        if (it != key_to_slot_.end()) {
            const int32_t s = it->second;
            move_to_head(pool, s);
            hit = true;
            return s;
        }

        int32_t s = pool.tail;
        if (heat_layers_on && slots_[s].used) {
            int32_t cur = pool.tail;
            for (int j = 0; j < 16; ++j) {
                if (slots_[cur].heat == 0) {
                    s = cur;
                    break;
                }
                --slots_[cur].heat;
                if (slots_[cur].heat < slots_[s].heat) {
                    s = cur;
                }
                cur = slots_[cur].prev;
            }
        }
        slots_[s].heat = 0;
        if (slots_[s].used) {
            key_to_slot_.erase(slots_[s].key);
        }
        slots_[s].key  = key;
        slots_[s].used = true;
        key_to_slot_.emplace(key, s);
        move_to_head(pool, s);
        hit = false;
        return s;
    }

    void move_to_head(q4_pools::pool & pool, int32_t s) {
        if (s == pool.head) {
            return;
        }
        const int32_t p = slots_[s].prev;
        const int32_t n = slots_[s].next;
        if (p >= 0) {
            slots_[p].next = n;
        }
        if (n >= 0) {
            slots_[n].prev = p;
        } else {
            pool.tail = p;
        }
        slots_[s].prev = -1;
        slots_[s].next = pool.head;
        if (pool.head >= 0) {
            slots_[pool.head].prev = s;
        }
        pool.head = s;
    }

    bool resident_one(const void * base, int e) const {
        return key_to_slot_.count({base, e}) != 0;
    }

    op_output run_op(const op_input & in) {
        auto & pool = pools_[in.bucket];
        const size_t ne_ids = in.ids.size();
        op_output out;
        out.remapped.assign(ne_ids, -1);
        q4_pools::history * hist = nullptr;
        if (window_ && in.n_tokens == 1 && in.n_experts == 256 && ne_ids == 8) {
            hist = &history_[in.base];
            ++hist->step;
        }
        const int64_t n_experts = in.n_experts;
        (void) n_experts;

        for (size_t k = 0; k < ne_ids; ++k) {
            const int32_t e = in.ids[k];
            auto it = key_to_slot_.find(turing_expert_key{ in.base, e });
            if (it != key_to_slot_.end()) {
                auto & slot = slots_[it->second];
                if (slot.heat < 7) {
                    ++slot.heat;
                }
                move_to_head(pool, it->second);
                if (hist) { hist->touch(e, window_); }
                out.remapped[k] = it->second - pool.first;
                ++out.local_hits;
            } else {
                out.remapped[k] = -1;
            }
        }

        for (size_t k = 0; k < ne_ids; ++k) {
            if (out.remapped[k] >= 0) {
                continue;
            }
            const int32_t e = in.ids[k];
            bool hit = false;
            const bool cold = hist && !hist->touch(e, window_) && slots_[pool.tail].used;
            int32_t slot;
            if (cold) {
                slot = pool.count - scratch_ + int(k);
            } else {
                const int32_t s = touch_or_insert_locked(pool, in.base, e, hit);
                out.touched_global_s.push_back(s);
                out.touch_hit.push_back(hit ? 1 : 0);
                slot = s - pool.first;
            }
            out.bypass += cold;
            out.remapped[k] = slot;
            if (!hit) {
                ++out.local_misses;
            }
        }
        return out;
    }
};

// Exact new two-level tensor_map + LRU logic from patched moe_cache.cuh.
struct FastLRU {
    struct tensor_map {
        std::vector<int32_t> slot; // GLOBAL slots_ indices, -1 = absent
    };

    struct slot_node {
        uint8_t heat = 0;
        turing_expert_key key  = { nullptr, -1 };
        int32_t           prev = -1;
        int32_t           next = -1;
        bool              used = false;
        tensor_map      * map  = nullptr;
    };

    static constexpr size_t kBaseBuckets = 1024;
    struct base_bucket {
        const void * base = nullptr;
        tensor_map * map  = nullptr;
    };

    q4_pools::pool pools_[3] = {};
    std::vector<slot_node> slots_;
    base_bucket base_table_[kBaseBuckets] = {};
    std::vector<std::unique_ptr<tensor_map>> tensor_maps_;
    std::unordered_map<const void *, tensor_map *> base_overflow_;
    std::unordered_map<turing_expert_key, int32_t, turing_expert_key_hash> ref_key_to_slot_;
    uint64_t verify_op_count_ = 0;
    std::unordered_map<const void *, q4_pools::history> history_;
    bool heat_layers_on = true;
    bool shadow_verify = false;
    int window_ = 0;
    int scratch_ = 0;

    static size_t base_hash(const void * p) {
        const uint64_t x = (uint64_t)(uintptr_t) p >> 6;
        return (size_t)((x * 0x9E3779B97F4A7C15ULL) >> 54) & (kBaseBuckets - 1);
    }

    tensor_map * find_tensor_map(const void * base) const {
        const size_t h0 = base_hash(base);
        for (size_t i = 0; i < 32; ++i) {
            const base_bucket & b = base_table_[(h0 + i) & (kBaseBuckets - 1)];
            if (!b.base) { return nullptr; }
            if (b.base == base) { return b.map; }
        }
        auto it = base_overflow_.find(base);
        return it != base_overflow_.end() ? it->second : nullptr;
    }

    tensor_map * get_or_create_tensor_map(const void * base, int32_t n_experts) {
        const size_t h0 = base_hash(base);
        for (size_t i = 0; i < 32; ++i) {
            base_bucket & b = base_table_[(h0 + i) & (kBaseBuckets - 1)];
            if (b.base == base) {
                if (b.map->slot.size() < (size_t) n_experts) {
                    b.map->slot.resize((size_t) n_experts, -1);
                }
                return b.map;
            }
            if (!b.base) {
                auto tm = std::make_unique<tensor_map>();
                tm->slot.assign((size_t) std::max(n_experts, 1), -1);
                tensor_maps_.push_back(std::move(tm));
                b.base = base;
                b.map  = tensor_maps_.back().get();
                return b.map;
            }
        }
        auto it = base_overflow_.find(base);
        if (it != base_overflow_.end()) {
            if (it->second->slot.size() < (size_t) n_experts) {
                it->second->slot.resize((size_t) n_experts, -1);
            }
            return it->second;
        }
        auto tm = std::make_unique<tensor_map>();
        tm->slot.assign((size_t) std::max(n_experts, 1), -1);
        tensor_maps_.push_back(std::move(tm));
        return base_overflow_.emplace(base, tensor_maps_.back().get()).first->second;
    }

    void verify_tables_locked() const {
        size_t cells = 0;
        for (const auto & m : tensor_maps_) {
            for (const int32_t s : m->slot) {
                if (s >= 0) { ++cells; }
            }
        }
        if (cells != ref_key_to_slot_.size()) {
            size_t used_cnt = 0;
            for (const auto & sn : slots_) if (sn.used) ++used_cnt;
            std::fprintf(stderr, "MISMATCH cells=%zu ref=%zu used_slots=%zu tensor_maps=%zu\n",
                         cells, ref_key_to_slot_.size(), used_cnt, tensor_maps_.size());
            for (const auto & kv : ref_key_to_slot_) {
                const int32_t s = kv.second;
                const bool ok_slot = slots_[s].used && slots_[s].key == kv.first;
                const tensor_map * tm = find_tensor_map(kv.first.base);
                const int32_t cell = (tm && uint32_t(kv.first.expert) < tm->slot.size()) ? tm->slot[kv.first.expert] : -999;
                if (!ok_slot || cell != s) {
                    std::fprintf(stderr, "ref key expert=%d base=%p -> s=%d slot_ok=%d cell=%d\n",
                                 kv.first.expert, kv.first.base, s, int(ok_slot), cell);
                }
            }
            std::fflush(stderr);
            abort();
        }
        for (size_t i = 0; i < slots_.size(); ++i) {
            const slot_node & sn = slots_[i];
            if (sn.used) {
                auto it = ref_key_to_slot_.find(sn.key);
                GGML_ASSERT(it != ref_key_to_slot_.end() && it->second == (int32_t) i);
                GGML_ASSERT(sn.map && uint32_t(sn.key.expert) < sn.map->slot.size() &&
                            sn.map->slot[sn.key.expert] == (int32_t) i);
            }
        }
    }

    int32_t touch_or_insert_locked(tensor_map & tm, q4_pools::pool & pool,
                                   const void * base, int32_t expert, bool & hit) {
        GGML_ASSERT(expert >= 0);
        if (uint32_t(expert) >= tm.slot.size()) {
            tm.slot.resize(size_t(expert) + 1, -1);
        }
        if (shadow_verify) {
            auto it = ref_key_to_slot_.find(turing_expert_key{ base, expert });
            const int32_t ref_s = it != ref_key_to_slot_.end() ? it->second : -1;
            GGML_ASSERT(tm.slot[expert] == ref_s);
        }
        if (tm.slot[expert] >= 0) {
            const int32_t s = tm.slot[expert];
            move_to_head(pool, s);
            hit = true;
            if (shadow_verify) {
                GGML_ASSERT(hit && ref_key_to_slot_.find({ base, expert })->second == s);
            }
            return s;
        }

        int32_t s = pool.tail;
        if (heat_layers_on && slots_[s].used) {
            int32_t cur = pool.tail;
            for (int j = 0; j < 16; ++j) {
                if (slots_[cur].heat == 0) {
                    s = cur;
                    break;
                }
                --slots_[cur].heat;
                if (slots_[cur].heat < slots_[s].heat) {
                    s = cur;
                }
                cur = slots_[cur].prev;
            }
        }
        slots_[s].heat = 0;
        if (slots_[s].used) {
            if (slots_[s].map && uint32_t(slots_[s].key.expert) < slots_[s].map->slot.size()) {
                slots_[s].map->slot[slots_[s].key.expert] = -1;
            }
            if (shadow_verify) {
                ref_key_to_slot_.erase(slots_[s].key);
            }
        }
        slots_[s].key  = { base, expert };
        slots_[s].used = true;
        slots_[s].map  = &tm;
        tm.slot[expert] = s;
        move_to_head(pool, s);
        hit = false;
        if (shadow_verify) {
            ref_key_to_slot_[{ base, expert }] = s;
        }
        return s;
    }

    void move_to_head(q4_pools::pool & pool, int32_t s) {
        if (s == pool.head) {
            return;
        }
        const int32_t p = slots_[s].prev;
        const int32_t n = slots_[s].next;
        if (p >= 0) {
            slots_[p].next = n;
        }
        if (n >= 0) {
            slots_[n].prev = p;
        } else {
            pool.tail = p;
        }
        slots_[s].prev = -1;
        slots_[s].next = pool.head;
        if (pool.head >= 0) {
            slots_[pool.head].prev = s;
        }
        pool.head = s;
    }

    bool resident_one(const void * base, int e) const {
        const tensor_map * tm = find_tensor_map(base);
        return tm && uint32_t(e) < tm->slot.size() && tm->slot[e] >= 0;
    }

    op_output run_op(const op_input & in) {
        auto & pool = pools_[in.bucket];
        const size_t ne_ids = in.ids.size();
        op_output out;
        out.remapped.assign(ne_ids, -1);
        q4_pools::history * hist = nullptr;
        if (window_ && in.n_tokens == 1 && in.n_experts == 256 && ne_ids == 8) {
            hist = &history_[in.base];
            ++hist->step;
        }

        tensor_map * tm = find_tensor_map(in.base);
        for (size_t k = 0; k < ne_ids; ++k) {
            const int32_t e = in.ids[k];
            const int32_t s = (tm && uint32_t(e) < tm->slot.size()) ? tm->slot[e] : -1;
            if (shadow_verify) {
                auto it = ref_key_to_slot_.find(turing_expert_key{ in.base, e });
                const int32_t ref_s = it != ref_key_to_slot_.end() ? it->second : -1;
                GGML_ASSERT(s == ref_s && (s >= 0) == (it != ref_key_to_slot_.end()));
            }
            if (s >= 0) {
                auto & slot = slots_[s];
                if (slot.heat < 7) {
                    ++slot.heat;
                }
                move_to_head(pool, s);
                if (hist) { hist->touch(e, window_); }
                out.remapped[k] = s - pool.first;
                ++out.local_hits;
            } else {
                out.remapped[k] = -1;
            }
        }

        tensor_map * tm_insert = get_or_create_tensor_map(in.base, in.n_experts);
        for (size_t k = 0; k < ne_ids; ++k) {
            if (out.remapped[k] >= 0) {
                continue;
            }
            const int32_t e = in.ids[k];
            bool hit = false;
            const bool cold = hist && !hist->touch(e, window_) && slots_[pool.tail].used;
            int32_t slot;
            if (cold) {
                slot = pool.count - scratch_ + int(k);
            } else {
                const int32_t s = touch_or_insert_locked(*tm_insert, pool, in.base, e, hit);
                out.touched_global_s.push_back(s);
                out.touch_hit.push_back(hit ? 1 : 0);
                slot = s - pool.first;
            }
            out.bypass += cold;
            out.remapped[k] = slot;
            if (!hit) {
                ++out.local_misses;
            }
        }
        if (shadow_verify && (++verify_op_count_ % 4096) == 0) {
            verify_tables_locked();
        }
        return out;
    }
};

template <typename Sim>
static void init_sim_slots(Sim & sim) {
    int max_idx = 0;
    for (int b = 0; b < 3; ++b) {
        max_idx = std::max(max_idx, sim.pools_[b].first + sim.pools_[b].count);
    }
    sim.slots_.resize(max_idx + 32);
    for (const auto & pool : sim.pools_) {
        if (!pool.count) { continue; }
        for (int i = pool.head; i <= pool.tail; ++i) {
            sim.slots_[i].prev = i == pool.head ? -1 : i - 1;
            sim.slots_[i].next = i == pool.tail ? -1 : i + 1;
        }
    }
}

static uint64_t g_checks = 0;

static void check_equiv(const FastLRU & f, const RefLRU & r, const op_input & in,
                        const op_output & fo, const op_output & ro, bool deep_map_check) {
    ++g_checks;
    assert(fo.remapped == ro.remapped);
    assert(fo.touched_global_s == ro.touched_global_s);
    assert(fo.touch_hit == ro.touch_hit);
    assert(fo.local_hits == ro.local_hits);
    assert(fo.local_misses == ro.local_misses);
    assert(fo.bypass == ro.bypass);

    size_t f_used = 0;
    for (size_t i = 0; i < f.slots_.size(); ++i) {
        assert(f.slots_[i].heat == r.slots_[i].heat);
        assert(f.slots_[i].prev == r.slots_[i].prev);
        assert(f.slots_[i].next == r.slots_[i].next);
        assert(f.slots_[i].used == r.slots_[i].used);
        if (f.slots_[i].used) {
            assert(f.slots_[i].key == r.slots_[i].key);
            ++f_used;
        }
    }
    assert(f_used == r.key_to_slot_.size());
    // Complete reference unordered_map -> fast table mapping check after every op.
    for (const auto & kv : r.key_to_slot_) {
        const int32_t s = kv.second;
        assert(s >= 0 && size_t(s) < f.slots_.size());
        assert(f.slots_[s].used && f.slots_[s].key == kv.first);
        const FastLRU::tensor_map * tm = f.find_tensor_map(kv.first.base);
        assert(tm && uint32_t(kv.first.expert) < tm->slot.size() && tm->slot[kv.first.expert] == s);
        assert(f.slots_[s].map == tm);
    }

    for (int b = 0; b < 3; ++b) {
        const auto & pf = f.pools_[b];
        const auto & pr = r.pools_[b];
        assert(pf.head == pr.head && pf.tail == pr.tail);
        assert(pf.first == pr.first && pf.count == pr.count);
        size_t fwd = 0, bwd = 0;
        for (int cur = pf.head; cur != -1; cur = f.slots_[cur].next) {
            assert(++fwd <= size_t(pf.count - f.scratch_));
        }
        for (int cur = pf.tail; cur != -1; cur = f.slots_[cur].prev) {
            assert(++bwd <= size_t(pf.count - f.scratch_));
        }
        assert(fwd == bwd && fwd == size_t(pf.count - f.scratch_));
    }

    if (deep_map_check) {
        // Full sweep of all tensor_map cells for exact bijection (catches any stale non-negative cell).
        size_t nonneg = 0;
        for (const auto & m : f.tensor_maps_) {
            for (size_t e = 0; e < m->slot.size(); ++e) {
                const int32_t s = m->slot[e];
                if (s >= 0) {
                    ++nonneg;
                    assert(s >= 0 && size_t(s) < f.slots_.size());
                    assert(f.slots_[s].used);
                    assert(f.slots_[s].key.expert == int32_t(e));
                    assert(f.slots_[s].map == m.get());
                }
            }
        }
        assert(nonneg == r.key_to_slot_.size());
        for (const auto & kv : r.key_to_slot_) {
            const int32_t s = kv.second;
            assert(f.slots_[s].used && f.slots_[s].key == kv.first);
            const FastLRU::tensor_map * tm = f.find_tensor_map(kv.first.base);
            assert(tm && uint32_t(kv.first.expert) < tm->slot.size() && tm->slot[kv.first.expert] == s);
        }
        for (int i = 0; i < in.n_experts; ++i) {
            assert(f.resident_one(in.base, i) == r.resident_one(in.base, i));
        }
        for (int e = 0; e < 600; e += 31) {
            assert(f.resident_one(in.base, e) == r.resident_one(in.base, e));
        }
    }
}

static std::vector<const void *> make_bases(int n, int pool_stride_id) {
    std::vector<const void *> bases;
    bases.reserve(n);
    uintptr_t addr = 0x100000000ULL + uintptr_t(pool_stride_id) * 0x100000000ULL;
    for (int i = 0; i < n; ++i) {
        addr += 0x1000;
        bases.push_back(reinterpret_cast<const void *>(addr));
    }
    return bases;
}

static op_input gen_input(std::mt19937_64 & rng, const std::vector<const void *> & bases,
                          const std::vector<int> & base_pool, const std::vector<int32_t> & base_nexp) {
    const size_t bi = size_t(rng() % bases.size());
    op_input in;
    in.base = bases[bi];
    in.bucket = base_pool[bi];
    in.n_experts = base_nexp[bi];
    const uint64_t mode = rng() % 100;
    int nexp = in.n_experts;
    if (mode < 62) {
        nexp = 256;
    } else if (mode < 78) {
        nexp = 64;
    } else if (mode < 92) {
        nexp = 512;
    } else {
        nexp = in.n_experts; // allow wider expert IDs than initial vector on this base
    }
    in.n_experts = nexp;
    if (mode % 10 < 6) {
        in.n_tokens = 1;
    } else {
        in.n_tokens = int(2 + rng() % 7);
    }
    int ne_ids;
    if (in.n_tokens == 1 && nexp == 256 && (rng() % 3 == 0)) {
        ne_ids = 8;
    } else {
        ne_ids = int(8 + rng() % 57); // 8..64
    }
    in.ids.resize(size_t(ne_ids));
    // Mix of locality and duplicates: hot subset + Zipf-ish + uniform
    const int32_t hot_span = std::max(8, std::min(nexp, int(12 + rng() % 48)));
    for (int k = 0; k < ne_ids; ++k) {
        const uint64_t r = rng() % 100;
        if (r < 45) {
            in.ids[k] = int32_t(rng() % uint64_t(hot_span));
        } else if (r < 75 && k > 0) {
            in.ids[k] = in.ids[size_t(rng() % uint64_t(k))]; // duplicate within batch
        } else {
            in.ids[k] = int32_t(rng() % uint64_t(nexp));
        }
    }
    return in;
}

static void run_suite(const char * name, int ops, int window_, bool heat_on, bool shadow_verify, uint64_t seed) {
    auto bases = make_bases(120, int(seed & 0xffff));
    std::vector<int> base_pool(120);
    std::vector<int32_t> base_nexp(120);
    std::mt19937_64 rng(seed);
    for (int i = 0; i < 120; ++i) {
        base_pool[i] = i % 3;
        base_nexp[i] = (i % 7 == 0) ? 64 : 256;
    }
    const int scratch = window_ ? 8 : 0;

    FastLRU f;
    RefLRU r;
    for (int b = 0; b < 3; ++b) {
        const int counts[3] = { 160, 192, 144 };
        const int starts[3] = { 16, 224, 480 };
        f.pools_[b] = { size_t(452760 + b * 4096), size_t(starts[b] * 452760), starts[b], counts[b],
                        starts[b], starts[b] + counts[b] - scratch - 1 };
    }
    init_sim_slots(f);
    for (int b = 0; b < 3; ++b) { r.pools_[b] = f.pools_[b]; }
    init_sim_slots(r);
    f.window_ = r.window_ = window_;
    f.scratch_ = r.scratch_ = scratch;
    f.heat_layers_on = r.heat_layers_on = heat_on;
    f.shadow_verify = shadow_verify;
    if (shadow_verify) { f.ref_key_to_slot_.reserve(1024); }
    r.key_to_slot_.reserve(1024);

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < ops; ++i) {
        const op_input in = gen_input(rng, bases, base_pool, base_nexp);
        op_output fo = f.run_op(in);
        op_output ro = r.run_op(in);
        check_equiv(f, r, in, fo, ro, (i % 16) == 0);
    }
    if (shadow_verify) { f.verify_tables_locked(); }
    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    std::printf("PASS %-34s ops=%d sec=%.2f shadow=%d window=%d heat=%d\n",
                name, ops, sec, int(shadow_verify), window_, int(heat_on));
    std::fflush(stdout);
}

static void run_collision_stress(int ops, uint64_t seed) {
    // Find 40 base pointers that ALL hash to the same bucket h0 = 1010 (wraps around index 1023).
    const size_t target_h0 = 1010;
    std::vector<const void *> bases;
    for (uintptr_t p = 0x200000000ULL; bases.size() < 40; p += 64) {
        const void * ptr = reinterpret_cast<const void *>(p);
        if (FastLRU::base_hash(ptr) == target_h0) {
            bases.push_back(ptr);
        }
    }
    assert(bases.size() == 40);
    assert(FastLRU::base_hash(bases[0]) == target_h0);

    FastLRU f;
    RefLRU r;
    const int scratch = 8;
    const int counts[3] = { 150, 170, 130 };
    const int starts[3] = { 32, 300, 700 };
    for (int b = 0; b < 3; ++b) {
        f.pools_[b] = { size_t(452760 + b * 4096), size_t(starts[b] * 452760), starts[b], counts[b],
                        starts[b], starts[b] + counts[b] - scratch - 1 };
    }
    init_sim_slots(f);
    for (int b = 0; b < 3; ++b) { r.pools_[b] = f.pools_[b]; }
    init_sim_slots(r);
    f.window_ = r.window_ = 32;
    f.scratch_ = r.scratch_ = scratch;
    f.heat_layers_on = r.heat_layers_on = true;
    f.shadow_verify = true;
    r.key_to_slot_.reserve(1024);

    // Pre-populate all 40 colliding bases through get_or_create_tensor_map first.
    std::mt19937_64 rng(seed);
    for (int i = 0; i < 40; ++i) {
        const int32_t nexp = (i % 3 == 0) ? 64 : (i % 3 == 1 ? 256 : 512);
        FastLRU::tensor_map * tm = f.get_or_create_tensor_map(bases[i], nexp);
        assert(tm != nullptr);
    }
    // Exactly 32 fit in base_table_ probes; remaining 8 must be in base_overflow_.
    assert(f.base_overflow_.size() == 8);
    size_t in_table = 0;
    for (size_t b = 0; b < FastLRU::kBaseBuckets; ++b) {
        if (f.base_table_[b].base != nullptr) { ++in_table; }
    }
    assert(in_table == 32);
    for (int i = 0; i < 40; ++i) {
        assert(f.find_tensor_map(bases[i]) != nullptr);
        assert(f.get_or_create_tensor_map(bases[i], 256) != nullptr); // also tests overflow resize
    }
    // A non-existent colliding key must return nullptr via overflow path without corrupting probes.
    const void * extra_ptr = nullptr;
    for (uintptr_t p = 0x900000000ULL; ; p += 64) {
        if (FastLRU::base_hash(reinterpret_cast<const void *>(p)) == target_h0) {
            extra_ptr = reinterpret_cast<const void *>(p);
            break;
        }
    }
    assert(f.find_tensor_map(extra_ptr) == nullptr);

    int64_t overflow_hits_seen = 0;
    for (int i = 0; i < ops; ++i) {
        const int bi = int(rng() % 40);
        op_input in;
        in.base = bases[bi];
        in.bucket = bi % 3; // fixed pool per base? bi%3 fixed per base index bi -> yes fixed per base
        in.n_experts = (bi % 3 == 0 && i % 5 != 0) ? 64 : ((bi % 3 == 2) ? 512 : 256);
        in.n_tokens = (rng() % 4 == 0) ? 1 : int(1 + rng() % 4);
        const int ne_ids = int(8 + rng() % 57);
        in.ids.resize(size_t(ne_ids));
        for (int k = 0; k < ne_ids; ++k) {
            in.ids[k] = int32_t(rng() % uint64_t(in.n_experts));
        }
        const bool f_found = f.find_tensor_map(in.base) != nullptr;
        op_output fo = f.run_op(in);
        op_output ro = r.run_op(in);
        assert(f_found);
        // find_tensor_map after op must match exact cell values for all ids
        FastLRU::tensor_map * tm = f.find_tensor_map(in.base);
        for (int32_t e : in.ids) {
            if (uint32_t(e) < tm->slot.size() && tm->slot[e] >= 0) {
                auto it = r.key_to_slot_.find({ in.base, e });
                assert(it != r.key_to_slot_.end() && it->second == tm->slot[e]);
            } else if (uint32_t(e) < tm->slot.size()) {
                assert(r.key_to_slot_.find({ in.base, e }) == r.key_to_slot_.end());
            }
        }
        if (f.base_overflow_.count(in.base)) { ++overflow_hits_seen; }
        check_equiv(f, r, in, fo, ro, (i % 16) == 0);
    }
    f.verify_tables_locked();
    assert(overflow_hits_seen > ops / 8);
    std::printf("PASS collision-overflow-stress         ops=%d h0=%zu table=%zu overflow=%zu wrap+evictions OK\n",
                ops, target_h0, size_t(32), f.base_overflow_.size());
}

int main() {
    const double scale = std::getenv("FASTMAP_OPS_SCALE") ? std::atof(std::getenv("FASTMAP_OPS_SCALE")) : 1.0;
    const auto nops = [scale](int full) { return std::max(1, int(double(full) * scale)); };
    const auto t0 = std::chrono::steady_clock::now();
    run_suite("window-on heat-on shadow-on", nops(1500000), 64, true, true, 0xA2A2ULL);
    run_suite("window-on heat-on shadow-off", nops(600000), 24, true, false, 0xB1B1ULL);
    run_suite("window-off heat-on shadow-off", nops(450000), 0, true, false, 0xC3C3ULL);
    run_suite("window-off heat-off shadow-on", nops(450000), 0, false, true, 0xD4D4ULL);
    run_collision_stress(nops(200000), 0xE5E5ULL);
    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    std::printf("ALL PASS: main randomized ops=%d (+collision stress), total=%.2fs, checks=%d\n",
                nops(1500000) + nops(600000) + nops(450000) + nops(450000), sec, int(g_checks));
    std::fflush(stdout);
    return 0;
}
