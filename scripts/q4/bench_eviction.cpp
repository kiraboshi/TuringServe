// Standalone Linux host replay. Use bench_eviction.py for validated input.
#include "../../ggml/src/ggml-q4-index.h"
#include <string>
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
using Key = turing_expert_key;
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
    q4_slot_index index;

    explicit Cache(Sizes sizes, bool direct = false) {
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
        index.init(2*slots.size(), direct);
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

    template<bool local, bool audit>
    void apply(const Call &r, int scan, Counts &out, std::array<int,8> *chosen) {
        auto &p = pools[r.bucket];
        // Deterministic synthetic matrix addresses, never dereferenced.
        const void * base = reinterpret_cast<const void *>(0x100000000ULL + uintptr_t(r.matrix)*0x8000000ULL);
        auto * page = index.bind(base);
        bool missing[8];
        for (int j = 0; j < 8; ++j) {
            const int found = index.lookup(page, {base, r.ids[j]});
            missing[j] = found < 0;
            if (!missing[j]) {
                Slot &s = slots[found];
                if (s.heat < 7) ++s.heat;
                touch(p, found);
            }
        }
        for (int j = 0; j < 8; ++j) {
            if (!missing[j]) continue;
            const Key key{base, r.ids[j]};
            const int found = index.lookup(page, key);
            if (found >= 0) {
                touch(p, found);
                continue;
            }
            int victim = p.tail;
            if (slots[victim].used) {
                ++out.evictions;
                int cur = p.tail;
                int best = 256; // first nonzero slot always establishes the minimum
                for (int k = 0; k < scan; ++k) {
                    ++out.visits;
                    if (!slots[cur].heat) {
                        victim = cur;
                        break;
                    }
                    --slots[cur].heat;
                    if constexpr (local) {
                        // Strictly smaller after aging. Only a preexisting zero ends the scan.
                        if (slots[cur].heat < best) {
                            best = slots[cur].heat;
                            victim = cur;
                        }
                    } else if (slots[cur].heat < slots[victim].heat) victim = cur;
                    cur = slots[cur].prev;
                }
                index.erase(slots[victim].key);
            }
            if constexpr (audit) (*chosen)[j] = victim;
            Slot &s = slots[victim];
            s.heat = 0;
            s.key = key;
            s.used = true;
            index.insert(page, key, victim);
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

template<bool check, bool local = false>
void replay(Cache &cache, const std::vector<Call> &calls, int scan, Report &report) {
    int i = 0;
    for (int phase = 0; phase < 8; ++phase) {
        auto &out = report[phase];
        for (int j = 0; j < lengths[phase]; ++j) {
            const auto &r = calls[i++];
            const auto before = out.misses;
            cache.apply<local, false>(r, scan, out, nullptr);
            if (check && out.misses-before != r.observed) throw std::runtime_error("reference miss");
        }
    }
}
// Compare every insertion slot (including free slots), miss position and per-call
// counters outside timing. The timed specializations omit decision recording.
void verify(const std::vector<Call> &calls, Sizes sizes, bool direct, bool historical) {
    Cache a(sizes, direct), b(sizes, direct);
    for (const auto &r : calls) {
        Counts x{}, y{};
        std::array<int,8> u, v;
        u.fill(-1);
        v.fill(-1);
        a.apply<false,true>(r, 16, x, &u);
        b.apply<true,true>(r, 16, y, &v);
        if (u != v || x != y || (historical && x.misses != r.observed))
            throw std::runtime_error("victim decision mismatch");
    }
    for (size_t i = 0; i < a.slots.size(); ++i) {
        const auto &x = a.slots[i], &y = b.slots[i];
        if (x.heat != y.heat || x.prev != y.prev || x.next != y.next ||
            x.used != y.used || !(x.key == y.key)) throw std::runtime_error("final slot mismatch");
    }
}
} // namespace

int main(int argc, char ** argv) {
    const bool compare = argc == 2 && std::string(argv[1]) == "--index";
    const bool victims = argc == 2 && std::string(argv[1]) == "--victims";
    if (argc > 1 && !compare && !victims) return 2;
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
    if (victims) {
        for (bool direct : {false,true}) {
            verify(calls, {5820,1746,1164}, direct, true);
            verify(calls, stock, direct, false);
            for (int round = -2; round < 24; ++round) {
                for (int local : {int(round % 2 != 0), int(round % 2 == 0)}) {
                    Cache cache(stock,direct);
                    Report report{};
                    const auto start = cpu_ns();
                    if (local) replay<false,true>(cache,calls,16,report);
                    else replay<false,false>(cache,calls,16,report);
                    const auto elapsed = cpu_ns()-start;
                    if (report != expected.at(16)) return 3;
                    if (round >= 0) std::cout << direct << ' ' << round << ' ' << local << ' ' << elapsed << '\n';
                }
            }
        }
        return 0;
    }
    if (compare) {
        Cache direct({5820, 1746, 1164}, true);
        Report checked{};
        replay<true>(direct, calls, 16, checked);
        for (int round = 0; round < 24; ++round) {
            for (int mode : {round % 2, 1 - round % 2}) {
                Cache cache(stock, mode);
                Report report{};
                const auto cpu = cpu_ns();
                replay<false>(cache, calls, 16, report);
                const auto elapsed = cpu_ns() - cpu;
                if (report != expected.at(16)) return 3;
                std::cout << round << ' ' << mode << ' ' << elapsed << '\n';
            }
        }
        return 0;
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
