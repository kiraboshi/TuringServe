// Standalone Linux host replay. Use bench_eviction.py for validated input.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {
using Sizes = std::array<int, 3>;
constexpr Sizes bytes{401408, 450560, 557056};
constexpr Sizes stock{7280, 2184, 1456};
constexpr int lengths[] = {3, 1800, 3, 45960, 3, 45960, 3, 45960};
struct Call { int matrix, bucket, observed, ids[8]; };
struct Counts {
    int64_t misses = 0, evictions = 0, visits = 0, payload = 0;
    bool operator==(const Counts &) const = default;
};
using Report = std::array<Counts, 8>;
struct Key {
    uintptr_t base;
    int32_t expert;
    bool operator==(const Key &) const = default;
};
struct Hash {
    size_t operator()(Key k) const noexcept {
        const size_t h = k.base;
        return h ^ (k.expert * 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
    }
};
struct Slot {
    uint8_t heat = 0;
    Key key{};
    int prev = -1, next = -1;
    bool used = false;
};
struct Pool { int head, tail; };

struct Cache {
    std::array<Pool, 3> pools;
    std::vector<Slot> slots;
    std::unordered_map<Key, int, Hash> index;

    explicit Cache(Sizes sizes) {
        int first = 0;
        for (int b = 0; b < 3; ++b) {
            int end = first + sizes[b];
            pools[b] = {first, end-1};
            slots.resize(end);
            for (int i = first; i < end; ++i) {
                slots[i].prev = i == first ? -1 : i-1;
                slots[i].next = i == end-1 ? -1 : i+1;
            }
            first = end;
        }
        index.reserve(2*slots.size());
    }

    void touch(Pool &p, int i) {
        if (i == p.head) return;
        Slot &s = slots[i];
        slots[s.prev].next = s.next;
        if (s.next < 0) p.tail = s.prev;
        else slots[s.next].prev = s.prev;
        s.prev = -1;
        s.next = p.head;
        slots[p.head].prev = i;
        p.head = i;
    }

    void apply(const Call &r, int scan, Counts &out) {
        auto &p = pools[r.bucket];
        // Deterministic synthetic matrix addresses, never dereferenced.
        const uintptr_t base = 0x100000000ULL + uintptr_t(r.matrix)*0x8000000ULL;
        bool missing[8];
        for (int j = 0; j < 8; ++j) {
            auto it = index.find({base, r.ids[j]});
            missing[j] = it == index.end();
            if (!missing[j]) {
                Slot &s = slots[it->second];
                if (s.heat < 7) ++s.heat;
                touch(p, it->second);
            }
        }
        for (int j = 0; j < 8; ++j) {
            if (!missing[j]) continue;
            const Key key{base, r.ids[j]};
            auto it = index.find(key);
            if (it != index.end()) {
                touch(p, it->second);
                continue;
            }
            int victim = p.tail;
            if (slots[victim].used) {
                ++out.evictions;
                int cur = p.tail;
                for (int k = 0; k < scan; ++k) {
                    ++out.visits;
                    if (!slots[cur].heat) {
                        victim = cur;
                        break;
                    }
                    --slots[cur].heat;
                    if (slots[cur].heat < slots[victim].heat) victim = cur;
                    cur = slots[cur].prev;
                }
                index.erase(slots[victim].key);
            }
            Slot &s = slots[victim];
            s.heat = 0;
            s.key = key;
            s.used = true;
            index.emplace(key, victim);
            touch(p, victim);
            ++out.misses;
            out.payload += bytes[r.bucket];
        }
    }
};

int64_t cpu_ns() {
    timespec ts{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts)) throw std::runtime_error("thread clock");
    return ts.tv_sec*1000000000LL + ts.tv_nsec;
}

template<bool check>
void replay(Cache &cache, const std::vector<Call> &calls, int scan, Report &report) {
    int i = 0;
    for (int phase = 0; phase < 8; ++phase) {
        auto &out = report[phase];
        for (int j = 0; j < lengths[phase]; ++j) {
            const auto &r = calls[i++];
            const auto before = out.misses;
            cache.apply(r, scan, out);
            if (check && out.misses-before != r.observed) throw std::runtime_error("reference miss");
        }
    }
}
} // namespace

int main() {
    std::vector<Call> calls(139692);
    for (auto &r : calls) {
        if (!(std::cin >> r.matrix >> r.bucket >> r.observed) ||
            r.matrix < 0 || r.matrix >= 120 || r.bucket < 0 || r.bucket > 2) return 2;
        for (int &id : r.ids) if (!(std::cin >> id) || id < 0 || id > 255) return 2;
    }
    {
        Cache original({5820, 1746, 1164});
        Report report{};
        replay<true>(original, calls, 16, report);
    }
    std::unordered_map<int, Report> expected;
    for (int scan : {16, 4, 0}) {
        for (auto &c : expected[scan]) {
            if (!(std::cin >> c.misses >> c.evictions >> c.visits >> c.payload)) return 2;
        }
        Cache warm(stock);
        Report report{};
        replay<false>(warm, calls, scan, report);
        if (report != expected.at(scan)) return 3;
    }
    constexpr int orders[][3] = {{16,4,0},{0,4,16},{4,0,16},{16,0,4},{0,16,4},{4,16,0}};
    for (int round = 0; round < 24; ++round) {
        for (int scan : orders[round%6]) {
            Cache cache(stock);
            Report report{};
            const auto wall = std::chrono::steady_clock::now();
            const auto cpu = cpu_ns();
            replay<false>(cache, calls, scan, report);
            const auto elapsed = cpu_ns()-cpu;
            const auto span = std::chrono::steady_clock::now()-wall;
            if (report != expected.at(scan)) return 3;
            std::cout << round << ' ' << scan << ' ' << elapsed << ' '
                      << std::chrono::duration_cast<std::chrono::nanoseconds>(span).count() << '\n';
        }
    }
}
