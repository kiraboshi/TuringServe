#pragma once
#include "offload.hpp"

#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <thread>

namespace ds {
// Only the inference thread mutates the cache. Workers fault in immutable
// file ranges or populate an exclusively owned packed buffer.
struct Readers {
    std::deque<std::packaged_task<void()>> jobs;
    std::mutex                             mu;
    std::condition_variable                ready;
    bool                                   stop = false;
    vector<std::thread>                    threads;

    void start(int n) {
        require(n >= 0 && n <= 8, "Use 0..8 readers");
        for (int i = 0; i < n; i++) {
            threads.emplace_back([this] {
                for (;;) {
                    std::unique_lock<std::mutex> lock(mu);
                    ready.wait(lock, [&] { return stop || !jobs.empty(); });
                    if (jobs.empty()) {
                        return;
                    }
                    auto job = std::move(jobs.front());
                    jobs.pop_front();
                    lock.unlock();
                    job();
                }
            });
        }
    }

    std::future<void> submit(std::function<void()> task) {
        std::lock_guard<std::mutex> lock(mu);
        jobs.emplace_back(std::move(task));
        auto result = jobs.back().get_future();
        ready.notify_one();
        return result;
    }

    ~Readers() {
        {
            std::lock_guard<std::mutex> lock(mu);
            stop = true;
        }
        ready.notify_all();
        for (auto & t : threads) {
            t.join();
        }
    }
};

struct HostTier {
    using Matrices = std::array<const Tensor *, 3>;

    struct Block {
        vector<uint8_t> data;
        size_t          last = 0;
    };

    struct Request {
        std::shared_ptr<Block> block;
        std::future<void>      done;
    };

    size_t                                          limit = 0, used = 0, hits = 0, requests = 0, loads = 0, queued = 0;
    std::array<unsigned, 384 * 40>                  counts{};
    std::unordered_map<int, std::shared_ptr<Block>> entries;
    Readers                                         readers;

    Request schedule(int layer, int id, Matrices w) {
        Request r;
        if (!limit && readers.threads.empty()) {
            return r;
        }
        int key = 384 * layer + id;
        if (++requests % 7680 == 0) {
            for (auto & c : counts) {
                c /= 2;
            }
        }
        auto score = ++counts.at(key);
        auto it    = entries.find(key);
        if (it != entries.end()) {
            ++hits;
            r.block       = it->second;
            r.block->last = requests;
            return r;
        }
        size_t size = 0;
        for (auto t : w) {
            size += t->t->nb[2];
        }
        if (score >= 3 && size <= limit) {
            while (used + size > limit) {
                auto victim = entries.end();
                for (auto i = entries.begin(); i != entries.end(); ++i) {
                    if (i->second.use_count() != 1 || counts[i->first] >= score) {
                        continue;
                    }
                    if (victim == entries.end() || counts[i->first] < counts[victim->first] ||
                        (counts[i->first] == counts[victim->first] && i->second->last < victim->second->last)) {
                        victim = i;
                    }
                }
                if (victim == entries.end()) {
                    break;
                }
                used -= victim->second->data.size();
                entries.erase(victim);
            }
            if (size + used <= limit) {
                r.block = std::make_shared<Block>();
                r.block->data.resize(size);
                r.block->last = requests;
                entries.emplace(key, r.block);
                used += size;
                ++loads;
            }
        }
        auto load = [w, id, block = r.block] {
            static const size_t page   = sysconf(_SC_PAGESIZE);
            size_t              offset = 0;
            for (auto t : w) {
                size_t n = t->t->nb[2];
                auto   p = t->data() + id * n;
                if (block) {
                    std::memcpy(block->data.data() + offset, p, n);
                } else {
                    size_t rem = reinterpret_cast<uintptr_t>(p) % page;
#ifdef MADV_POPULATE_READ
                    if (madvise(const_cast<uint8_t *>(p - rem), n + rem, MADV_POPULATE_READ) != 0)
#endif
                    {
                        volatile uint8_t sample = 0;
                        for (size_t j = 0; j < n; j += page)
                            sample = p[j];
                        sample = p[n - 1];
                        (void) sample;
                    }
                }
                offset += n;
            }
        };
        if (!readers.threads.empty()) {
            r.done = readers.submit(load);
            ++queued;
        } else if (r.block) {
            load();
        }
        return r;
    }
};

// LocalMaxxer v0.3.0 rank-four records (standin.rs, MIT).
struct Standins {
    static constexpr int dim = 5120, bytes = 64 + 9 * dim;
    vector<int8_t>       data;
    int                  count    = 0;
    size_t               replaced = 0, routed = 0;

    void init(const fs::path & path, int n) {
        require(n >= 1 && n <= 6 && fs::file_size(path) == size_t(bytes) * 384 * 40,
                "Invalid stand-ins or replacement count");
        data.resize(bytes * 384 * 40);
        std::ifstream f(path, std::ios::binary);
        require(bool(f.read(reinterpret_cast<char *>(data.data()), data.size())), "Stand-in read failed");
        count = n;
    }

    float scale(int key, int i) const {
        float v;
        std::memcpy(&v, data.data() + bytes * key + i * 4, 4);
        return v;
    }

    void add(int key, float weight, const floats & x, floats & out) {
        ++replaced;
        auto  v    = data.data() + bytes * key + 64;
        float bias = weight * scale(key, 0);
#pragma omp simd
        for (int j = 0; j < dim; j++) {
            out[j] += bias * v[j];
        }
        for (int i = 0; i < 4; i++) {
            float sum = 0;
#pragma omp simd reduction(+ : sum)
            for (int j = 0; j < dim; j++) {
                sum += v[(i + 1) * dim + j] * x[j];
            }
            float a = weight * (sum * scale(key, 1 + i) + scale(key, 9 + i)) * scale(key, 5 + i);
#pragma omp simd
            for (int j = 0; j < dim; j++) {
                out[j] += a * v[(5 + i) * dim + j];
            }
        }
    }
};
}  // namespace ds
