#pragma once

#include "common.cuh"
#include "../ggml-moe-cache-config.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

// TuringServe unified host-resident MoE accelerator for 8 GB Turing GPUs:
//   1. Pinned 4x4 MiB H2D staging ring: converts pageable/mmap host weight copies
//      from ~1.2 GB/s WDDM bounce transfers into ~10-12 GB/s pipelined PCIe DMA.
//   2. Cross-layer LRU GPU Expert Cache (decode / speculative verify):
//      Stores hot individual expert matrices across all 40 layers in a unified
//      VRAM pool using kSlotStride = 942,480 bytes (exact integer multiple of
//      every common GGML quant block size: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K,
//      Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, MXFP4, F16, F32, BF16).
//   3. Pinned double-buffered PCIe streaming prefill (dedicated staging buffer):
//      Streams active experts (or contiguous tensor when >= 75% used) into a
//      reusable ~195 MiB GPU buffer without evicting the decode LRU cache, then
//      runs Turing INT8 Tensor Core MMQ.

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

static inline int64_t turing_moe_cache_requested_mb() {
    return turing_moe_cache_config_cached().requested_mb;
}

static inline bool turing_moe_cache_enabled() {
    return turing_moe_cache_config_cached().enabled;
}

static inline bool turing_moe_stream_only() {
    return turing_moe_cache_config_cached().stream_only;
}

static inline bool turing_moe_cache_stats_enabled() {
    static bool enabled = []() -> bool {
        const char * env = std::getenv("TURINGSERVE_EXPERT_CACHE_STATS");
        return env != nullptr && env[0] != '\0' && env[0] != '0';
    }();
    return enabled;
}

class turing_pinned_h2d_ring {
public:
    static constexpr int    kSlots     = 4;
    static constexpr size_t kSlotBytes = 4ULL * 1024ULL * 1024ULL; // 4 MiB per slot x 4 = 16 MiB L3-friendly ring

    void ensure_init(int device) {
        std::lock_guard<std::mutex> lock(mutex_);
        ensure_init_locked(device);
    }

    ~turing_pinned_h2d_ring() {
        if (!initialized_) {
            return;
        }
        for (int i = 0; i < kSlots; ++i) {
            if (slot_done_[i]) {
                (void) cudaEventDestroy(slot_done_[i]);
            }
            if (host_buf_[i]) {
                (void) cudaFreeHost(host_buf_[i]);
            }
        }
    }

    // Pipeline a pageable host->device transfer through the 4x4 MiB WriteCombined pinned ring.
    void copy_async(int device, void * dst_dev, const void * src_host, size_t nbytes, cudaStream_t stream) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (nbytes == 0) {
            return;
        }
        ensure_init_locked(device);

        const uint8_t * s = (const uint8_t *) src_host;
        uint8_t       * d = (uint8_t *) dst_dev;
        size_t off = 0;
        while (off < nbytes) {
            const size_t chunk = std::min(kSlotBytes, nbytes - off);
            const int idx = next_slot_++ & (kSlots - 1);
            if (slot_used_[idx]) {
                CUDA_CHECK(cudaEventSynchronize(slot_done_[idx]));
            }
            std::memcpy(host_buf_[idx], s + off, chunk);
            CUDA_CHECK(cudaMemcpyAsync(d + off, host_buf_[idx], chunk, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaEventRecord(slot_done_[idx], stream));
            slot_used_[idx] = true;
            off += chunk;
        }
    }

private:
    void ensure_init_locked(int device) {
        if (initialized_) {
            return;
        }
        ggml_cuda_set_device(device);
        for (int i = 0; i < kSlots; ++i) {
            CUDA_CHECK(cudaHostAlloc(&host_buf_[i], kSlotBytes, cudaHostAllocWriteCombined));
            CUDA_CHECK(cudaEventCreateWithFlags(&slot_done_[i], cudaEventDisableTiming));
            slot_used_[i] = false;
        }
        initialized_ = true;
    }

    std::mutex  mutex_;
    bool        initialized_        = false;
    void      * host_buf_[kSlots]   = {};
    cudaEvent_t slot_done_[kSlots]  = {};
    bool        slot_used_[kSlots]  = {};
    int         next_slot_          = 0;
};

static inline turing_pinned_h2d_ring & turing_global_h2d_ring() {
    static turing_pinned_h2d_ring ring;
    return ring;
}

class turing_moe_gpu_cache {
public:
    // LCM(136, 144, 176, 210) = 942,480 bytes (~920.4 KiB): exact integer multiple of
    // Q4_0(18), Q4_1(20), Q5_0(22), Q5_1(24), Q8_0(34), Q2_K(84), Q3_K(110),
    // Q4_K(144), Q5_K(176), Q6_K(210), IQ4_XS(136), IQ4_NL(18), MXFP4(17? no, 17*55440=942480!),
    // F16(2), BF16(2), F32(4).
    static constexpr size_t kSlotStride = 942480ULL;

    struct slot_node {
        turing_expert_key key  = { nullptr, -1 };
        int32_t           prev = -1;
        int32_t           next = -1;
        bool              used = false;
    };

    ~turing_moe_gpu_cache() {
        if (cache_dev_) {
            (void) cudaFree(cache_dev_);
        }
        if (staging_dev_) {
            (void) cudaFree(staging_dev_);
        }
        if (ids_pinned_) {
            (void) cudaFreeHost(ids_pinned_);
        }
    }

    void ensure_cache(int device, size_t reserve_staging_bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        ensure_cache_locked(device, reserve_staging_bytes);
    }

    // Standalone callers get thread-safe allocation, but the returned pointer is only guaranteed
    // stable while cache mutex_ is held (see mul_mat_id_host_src0).
    void * ensure_staging(int device, size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        return ensure_staging_locked(device, bytes);
    }

    int32_t * ensure_ids_pinned(int device, size_t count) {
        std::lock_guard<std::mutex> lock(mutex_);
        return ensure_ids_pinned_locked(device, count);
    }

    // Lookup or insert an expert into the LRU cache; returns slot index and sets `hit`.
    int32_t touch_or_insert(const void * base, int32_t expert, bool & hit) {
        std::lock_guard<std::mutex> lock(mutex_);
        return touch_or_insert_locked(base, expert, hit);
    }

    void mul_mat_id_host_src0(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
        // Locking scheme: cache mutex_ and ring mutex_ are separate non-recursive mutexes with strict
        // lock order cache -> ring (ring never touches cache). Holding cache mutex_ for the whole op
        // protects LRU slots/key_to_slot_ and keeps staging_dev_/ids_pinned_ and the pointers returned
        // by ensure_* alive and unmodified by other threads until all enqueued host accesses finish.
        std::lock_guard<std::mutex> lock(mutex_);
        const ggml_tensor * src0 = dst->src[0];
        const ggml_tensor * src1 = dst->src[1];
        const ggml_tensor * ids  = dst->src[2];

        const int device = ctx.device;
        cudaStream_t stream = ctx.stream();
        const int cc = ggml_cuda_info().devices[device].cc;

        const size_t ts_src0      = ggml_type_size(src0->type);
        const size_t expert_bytes = src0->nb[2];
        const int64_t n_experts   = src0->ne[2];
        const int64_t n_exp_used  = ids->ne[0];
        const int64_t n_tokens    = ids->ne[1];
        const int64_t ne_ids      = n_exp_used * n_tokens;

        const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
        const bool want_decode_lru =
            !turing_moe_stream_only() &&
            (dst->ne[2] <= mmvq_mmid_max) &&
            ggml_is_quantized(src0->type) &&
            (src0->ne[0] % QK8_1 == 0) &&
            (expert_bytes <= kSlotStride) &&
            (kSlotStride % ts_src0 == 0);

        // Lazily initialize cache (reserving ~200 MiB for prefill staging so both coexist safely)
        ensure_cache_locked(device, 200ULL * 1024ULL * 1024ULL);

        // Allocate 4 slices of ne_ids: slice 0 = raw D2H ids, slices 1..3 = per-op (gate/up/down)
        // remapped H2D ids so async H2D DMA never races with the next op before the next sync.
        int32_t * ids_host = ensure_ids_pinned_locked(device, (size_t) ne_ids * 4);
        const bool reuse_ids =
            (ids == last_ids_tensor_) &&
            (ids->data == last_ids_data_) &&
            (ne_ids == last_ne_ids_) &&
            (src0->data != last_src0_data_) &&
            (ids_reuse_count_ < 2);
        if (reuse_ids) {
            ++ids_reuse_count_;
            last_src0_data_ = src0->data;
        } else {
            const bool ids_contiguous = (ids->nb[0] == sizeof(int32_t)) && (ids->nb[1] == (size_t) n_exp_used * sizeof(int32_t));
            if (ids_contiguous) {
                CUDA_CHECK(cudaMemcpyAsync(ids_host, ids->data, (size_t) ne_ids * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            } else {
                CUDA_CHECK(cudaMemcpy2DAsync(ids_host, (size_t) n_exp_used * sizeof(int32_t),
                        ids->data, ids->nb[1], (size_t) n_exp_used * sizeof(int32_t), (size_t) n_tokens,
                        cudaMemcpyDeviceToHost, stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            last_ids_tensor_ = ids;
            last_ids_data_   = ids->data;
            last_ne_ids_     = ne_ids;
            last_src0_data_  = src0->data;
            ids_reuse_count_ = 0;
        }
        int32_t * remapped_slice = ids_host + (size_t) (1 + ids_reuse_count_) * (size_t) ne_ids;

        if (want_decode_lru && cache_dev_ != nullptr && n_slots_ >= ne_ids * 2) {
            int32_t * remapped_host = remapped_slice;
            uint64_t local_hits = 0, local_misses = 0;

            // Pass 1: touch all existing cache hits first so none of them can be evicted by misses in this same op
            for (int64_t k = 0; k < ne_ids; ++k) {
                const int32_t e = ids_host[k];
                auto it = key_to_slot_.find(turing_expert_key{ src0->data, e });
                if (it != key_to_slot_.end()) {
                    move_to_head(it->second);
                    remapped_host[k] = it->second;
                    ++local_hits;
                } else {
                    remapped_host[k] = -1;
                }
            }

            // Pass 2: insert misses and enqueue pinned H2D DMA into their LRU slots
            for (int64_t k = 0; k < ne_ids; ++k) {
                if (remapped_host[k] >= 0) {
                    continue;
                }
                const int32_t e = ids_host[k];
                bool hit = false;
                const int32_t slot = touch_or_insert_locked(src0->data, e, hit);
                remapped_host[k] = slot;
                if (!hit) {
                    ++local_misses;
                    const uint8_t * src_ptr = (const uint8_t *) src0->data + (size_t) e * expert_bytes;
                    uint8_t       * dst_ptr = (uint8_t *) cache_dev_ + (size_t) slot * kSlotStride;
                    turing_global_h2d_ring().copy_async(device, dst_ptr, src_ptr, expert_bytes, stream);
                }
            }

            decode_hits_   += local_hits;
            decode_misses_ += local_misses;
            ++decode_calls_;
            if (turing_moe_cache_stats_enabled() && (decode_calls_ % 1200 == 0)) {
                const uint64_t tot = decode_hits_ + decode_misses_;
                std::fprintf(stderr, "turing_moe_cache: decode calls=%llu hits=%llu misses=%llu (hit_rate=%.1f%%)\n",
                        (unsigned long long) decode_calls_,
                        (unsigned long long) decode_hits_,
                        (unsigned long long) decode_misses_,
                        tot ? (100.0 * (double) decode_hits_ / (double) tot) : 0.0);
                std::fflush(stderr);
            }

            // Upload remapped slot ids (tiny: 32..256 bytes)
            ggml_cuda_pool_alloc<int32_t> ids_dev(ctx.pool(), (size_t) ne_ids);
            CUDA_CHECK(cudaMemcpyAsync(ids_dev.ptr, remapped_host, (size_t) ne_ids * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

            ggml_tensor src0_view = *src0;
            src0_view.data  = cache_dev_;
            src0_view.ne[2] = n_slots_;
            src0_view.nb[2] = kSlotStride;
            src0_view.nb[3] = (size_t) n_slots_ * kSlotStride;

            ggml_tensor ids_view = *ids;
            ids_view.data  = ids_dev.ptr;
            ids_view.nb[0] = sizeof(int32_t);
            ids_view.nb[1] = (size_t) n_exp_used * sizeof(int32_t);
            ids_view.nb[2] = (size_t) ne_ids * sizeof(int32_t);
            ids_view.nb[3] = ids_view.nb[2];

            ggml_cuda_mul_mat_vec_q(ctx, &src0_view, src1, &ids_view, dst);
            return;
        }

        // Prefill / streaming path: dedicated staging buffer + pinned H2D ring -> Turing MMQ
        used_mask_.assign((size_t) n_experts, 0);
        int32_t n_used = 0;
        for (int64_t k = 0; k < ne_ids; ++k) {
            const int32_t e = ids_host[k];
            if (!used_mask_[e]) {
                used_mask_[e] = 1;
                ++n_used;
            }
        }

        const bool stream_full = (n_used * 4 >= n_experts * 3);
        const size_t copy_experts_count = stream_full ? (size_t) n_experts : (size_t) n_used;
        const size_t staging_need = copy_experts_count * expert_bytes + 512;
        void * staging_ptr = ensure_staging_locked(device, staging_need);

        ggml_tensor src0_staged = *src0;
        src0_staged.data  = staging_ptr;
        src0_staged.ne[2] = (int64_t) copy_experts_count;
        src0_staged.nb[2] = expert_bytes;
        src0_staged.nb[3] = copy_experts_count * expert_bytes;

        const ggml_tensor * ids_for_mmq = ids;
        ggml_cuda_pool_alloc<int32_t> ids_dev(ctx.pool());
        ggml_tensor ids_view = *ids;

        if (stream_full) {
            turing_global_h2d_ring().copy_async(device, staging_ptr, src0->data, (size_t) n_experts * expert_bytes, stream);
        } else {
            remap_.assign((size_t) n_experts, -1);
            int32_t compact = 0;
            for (int32_t e = 0; e < (int32_t) n_experts; ) {
                if (!used_mask_[e]) {
                    ++e;
                    continue;
                }
                int32_t run_end = e;
                while (run_end < (int32_t) n_experts && used_mask_[run_end]) {
                    remap_[run_end] = compact++;
                    ++run_end;
                }
                const int32_t run_len   = run_end - e;
                const int32_t dst_start = compact - run_len;
                turing_global_h2d_ring().copy_async(
                        device,
                        (uint8_t *) staging_ptr + (size_t) dst_start * expert_bytes,
                        (const uint8_t *) src0->data + (size_t) e * expert_bytes,
                        (size_t) run_len * expert_bytes,
                        stream);
                e = run_end;
            }
            int32_t * remapped_host = remapped_slice;
            for (int64_t k = 0; k < ne_ids; ++k) {
                remapped_host[k] = remap_[ids_host[k]];
            }
            ids_dev.alloc((size_t) ne_ids);
            CUDA_CHECK(cudaMemcpyAsync(ids_dev.ptr, remapped_host, (size_t) ne_ids * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            ids_view.data  = ids_dev.ptr;
            ids_view.nb[0] = sizeof(int32_t);
            ids_view.nb[1] = (size_t) n_exp_used * sizeof(int32_t);
            ids_view.nb[2] = (size_t) ne_ids * sizeof(int32_t);
            ids_view.nb[3] = ids_view.nb[2];
            ids_for_mmq    = &ids_view;
        }

        if (dst->ne[2] <= mmvq_mmid_max && ggml_is_quantized(src0->type) && (src0->ne[0] % QK8_1 == 0)) {
            ggml_cuda_mul_mat_vec_q(ctx, &src0_staged, src1, ids_for_mmq, dst);
        } else {
            ggml_cuda_mul_mat_q(ctx, &src0_staged, src1, ids_for_mmq, dst);
        }
    }

private:
    void ensure_cache_locked(int device, size_t reserve_staging_bytes) {
        if (cache_init_) {
            return;
        }
        cache_init_ = true;
        device_     = device;
        ggml_cuda_set_device(device);

        const int64_t req_mb = turing_moe_cache_requested_mb();
        if (req_mb == -2) {
            // Pure packed-streaming mode: skip LRU cache allocation so static GPU blocks stay resident.
            return;
        }
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));

        // Leave generous WDDM + compute headroom so Windows never spills VRAM to PCIe.
        const size_t headroom = 640ULL * 1024ULL * 1024ULL + reserve_staging_bytes;
        const size_t max_safe = free_b > headroom ? (free_b - headroom) : 0;
        size_t budget = (req_mb < 0)
            ? max_safe
            : std::min<size_t>((size_t) req_mb * 1024ULL * 1024ULL, max_safe);

        const size_t n_slots = budget / kSlotStride;
        if (n_slots < 64) {
            std::fprintf(stderr, "turing_moe_cache: insufficient free VRAM (free=%.1f MiB, budget=%.1f MiB); LRU decode cache disabled\n",
                    free_b / (1024.0 * 1024.0), budget / (1024.0 * 1024.0));
            std::fflush(stderr);
            return;
        }

        const size_t alloc_bytes = n_slots * kSlotStride;
        cudaError_t err = cudaMalloc(&cache_dev_, alloc_bytes);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "turing_moe_cache: cudaMalloc(%.1f MiB) failed; LRU decode cache disabled\n",
                    alloc_bytes / (1024.0 * 1024.0));
            std::fflush(stderr);
            cache_dev_ = nullptr;
            return;
        }

        n_slots_ = (int32_t) n_slots;
        slots_.resize(n_slots);
        key_to_slot_.reserve(n_slots * 2);
        head_ = 0;
        tail_ = n_slots_ - 1;
        for (int32_t i = 0; i < n_slots_; ++i) {
            slots_[i].prev = i - 1;
            slots_[i].next = (i + 1 < n_slots_) ? (i + 1) : -1;
            slots_[i].used = false;
        }

        std::fprintf(stderr, "turing_moe_cache: allocated %.1f MiB (%d slots x %zu B; free VRAM before=%.1f MiB)\n",
                alloc_bytes / (1024.0 * 1024.0), n_slots_, kSlotStride, free_b / (1024.0 * 1024.0));
        std::fflush(stderr);
    }

    static size_t grow_alloc_bytes(size_t needed, size_t current, size_t min_bytes) {
        const size_t doubled = (current > (SIZE_MAX / 2)) ? needed : current * 2;
        return std::max({ needed, doubled, min_bytes });
    }

    void * ensure_staging_locked(int device, size_t bytes) {
        if (bytes <= staging_bytes_ && staging_dev_ != nullptr) {
            return staging_dev_;
        }
        ggml_cuda_set_device(device);
        const size_t old_bytes = staging_bytes_;
        if (staging_dev_) {
            CUDA_CHECK(cudaFree(staging_dev_));
            staging_dev_   = nullptr;
            staging_bytes_ = 0;
        }
        const size_t alloc = grow_alloc_bytes(bytes, old_bytes, 8ULL * 1024ULL * 1024ULL);
        CUDA_CHECK(cudaMalloc(&staging_dev_, alloc));
        staging_bytes_ = alloc;
        return staging_dev_;
    }

    int32_t * ensure_ids_pinned_locked(int device, size_t count) {
        const size_t bytes = count * sizeof(int32_t);
        if (bytes <= ids_pinned_bytes_ && ids_pinned_ != nullptr) {
            return ids_pinned_;
        }
        ggml_cuda_set_device(device);
        const size_t old_bytes = ids_pinned_bytes_;
        if (ids_pinned_) {
            CUDA_CHECK(cudaFreeHost(ids_pinned_));
            ids_pinned_       = nullptr;
            ids_pinned_bytes_ = 0;
        }
        const size_t alloc = grow_alloc_bytes(bytes, old_bytes, 64ULL * 1024ULL);
        CUDA_CHECK(cudaHostAlloc(&ids_pinned_, alloc, cudaHostAllocDefault));
        ids_pinned_bytes_ = alloc;
        return ids_pinned_;
    }

    int32_t touch_or_insert_locked(const void * base, int32_t expert, bool & hit) {
        const turing_expert_key key{ base, expert };
        auto it = key_to_slot_.find(key);
        if (it != key_to_slot_.end()) {
            const int32_t s = it->second;
            move_to_head(s);
            hit = true;
            return s;
        }

        // Evict tail (least recently used)
        const int32_t s = tail_;
        if (slots_[s].used) {
            key_to_slot_.erase(slots_[s].key);
        }
        slots_[s].key  = key;
        slots_[s].used = true;
        key_to_slot_.emplace(key, s);
        move_to_head(s);
        hit = false;
        return s;
    }

    void move_to_head(int32_t s) {
        if (s == head_) {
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
            tail_ = p;
        }
        slots_[s].prev = -1;
        slots_[s].next = head_;
        if (head_ >= 0) {
            slots_[head_].prev = s;
        }
        head_ = s;
    }

    std::mutex mutex_;

    bool   cache_init_    = false;
    int    device_        = 0;
    void * cache_dev_     = nullptr;
    int32_t n_slots_      = 0;
    int32_t head_         = -1;
    int32_t tail_         = -1;
    std::vector<slot_node> slots_;
    std::unordered_map<turing_expert_key, int32_t, turing_expert_key_hash> key_to_slot_;

    void * staging_dev_   = nullptr;
    size_t staging_bytes_ = 0;

    int32_t * ids_pinned_       = nullptr;
    size_t    ids_pinned_bytes_ = 0;

    std::vector<uint8_t> used_mask_;
    std::vector<int32_t> remap_;

    uint64_t decode_hits_   = 0;
    uint64_t decode_misses_ = 0;
    uint64_t decode_calls_  = 0;

    const ggml_tensor * last_ids_tensor_ = nullptr;
    const void        * last_ids_data_   = nullptr;
    const void        * last_src0_data_  = nullptr;
    int64_t             last_ne_ids_     = 0;
    int                 ids_reuse_count_ = 0;
};

static inline turing_moe_gpu_cache & turing_global_moe_cache() {
    static turing_moe_gpu_cache cache;
    return cache;
}
