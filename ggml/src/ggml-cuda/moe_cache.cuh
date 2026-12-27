#pragma once

#include "common.cuh"
#include "mmvq-q4.cuh"
#include "../ggml-q4-resident.h"
#include "../ggml-q4-pools.h"
#include "../ggml-q4-overlap.h"
#include "../ggml-moe-cache-config.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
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

// Only mapped tensors registered by this model loader are eligible.
// The model owns each mapping until all of its inference contexts are gone.
static std::mutex q4_pin_mutex;
static std::unordered_map<const void *, size_t> q4_pins;
static std::atomic<bool> q4_have_pins{false};

#if defined(__linux__) && CUDART_VERSION >= 11010 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static bool q4_pin_tensor(void * ptr, size_t bytes) {
    std::lock_guard<std::mutex> lock(q4_pin_mutex);
    if (!bytes || q4_pins.count(ptr)) { return false; }
    auto err = cudaHostRegister(ptr, bytes, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        if (q4_pins.empty()) { std::fprintf(stderr, "q4-pin: %s\n", cudaGetErrorString(err)); }
        (void) cudaGetLastError();
        return false;
    }
    q4_pins.emplace(ptr, bytes);
    q4_have_pins.store(true);
    return true;
}

static void q4_unpin_tensor(void * ptr) {
    std::lock_guard<std::mutex> lock(q4_pin_mutex);
    if (q4_pins.erase(ptr)) {
        CUDA_CHECK(cudaHostUnregister(ptr));
        q4_have_pins.store(!q4_pins.empty());
    }
}
#endif

static bool q4_is_pinned(const void * ptr, size_t bytes) {
    if (!q4_have_pins.load()) { return false; }
    std::lock_guard<std::mutex> lock(q4_pin_mutex);
    auto it = q4_pins.find(ptr);
    return it != q4_pins.end() && it->second >= bytes;
}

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

    // Stage multiple matrices per pinned slab. Launch each DMA as soon
    // as its CPU copy completes, fencing only the last transfer per slab.
    void copy_group(int device, void ** dst, const void ** src, int count, size_t bytes,
                    cudaStream_t stream, cudaEvent_t start = nullptr) {
        std::lock_guard<std::mutex> lock(mutex_);
        ensure_init_locked(device);
        GGML_ASSERT(bytes > 0 && bytes <= kSlotBytes);
        for (int i = 0; i < count;) {
            const int idx = next_slot_++ & (kSlots - 1);
            if (slot_used_[idx]) { CUDA_CHECK(cudaEventSynchronize(slot_done_[idx])); }
            for (size_t off = 0; i < count && off + bytes <= kSlotBytes; off += bytes, ++i) {
                auto * pinned = static_cast<uint8_t *>(host_buf_[idx]) + off;
                std::memcpy(pinned, src[i], bytes);
                if (start && i == 0) { CUDA_CHECK(cudaEventRecord(start, stream)); }
                CUDA_CHECK(cudaMemcpyAsync(dst[i], pinned, bytes, cudaMemcpyHostToDevice, stream));
            }
            CUDA_CHECK(cudaEventRecord(slot_done_[idx], stream));
            slot_used_[idx] = true;
        }
    }

private:
    void ensure_init_locked(int device) {
        if (initialized_) {
            return;
        }
        ggml_cuda_set_device(device);
        const char * blocking = std::getenv("TURINGSERVE_CUDA_BLOCKING");
        const unsigned event_flags = cudaEventDisableTiming |
            (blocking && std::strcmp(blocking, "1") == 0 ? cudaEventBlockingSync : 0);
        for (int i = 0; i < kSlots; ++i) {
            CUDA_CHECK(cudaHostAlloc(&host_buf_[i], kSlotBytes, cudaHostAllocWriteCombined));
            CUDA_CHECK(cudaEventCreateWithFlags(&slot_done_[i], event_flags));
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

// Opt-in hybrid Qwen4 policy. Only the first N blocks can use the
// cache. Other host blocks keep their normal CPU decode path.
static inline int turing_q4_cache_layers() {
    static const int layers = [] {
        const char * value = std::getenv("TURINGSERVE_Q4_CACHE_LAYERS");
        if (!value || !*value) {
            return 0;
        }
        char * end = nullptr;
        const long n = std::strtol(value, &end, 10);
        return *end == 0 && n > 0 && n <= 40 ? int(n) : 0;
    }();
    return layers;
}

class turing_moe_gpu_cache {
public:
    // LCM(136, 144, 176, 210) = 942,480 bytes (~920.4 KiB): exact integer multiple of
    // Q4_0(18), Q4_1(20), Q5_0(22), Q5_1(24), Q8_0(34), Q2_K(84), Q3_K(110),
    // Q4_K(144), Q5_K(176), Q6_K(210), IQ4_XS(136), IQ4_NL(18), MXFP4(17? no, 17*55440=942480!),
    // F16(2), BF16(2), F32(4).
    static constexpr size_t kSlotStride = 942480ULL;

    // Qwen4 Q2_K_XL blocks 0..15 use IQ3_XXS and IQ3_S. MMVQ
    // measures channel strides in quant blocks, not bytes.
    static constexpr size_t kQ4Stride = 452760;
    static_assert(kQ4Stride % sizeof(block_iq3_xxs) == 0 && kQ4Stride % sizeof(block_iq3_s) == 0,
                  "Qwen4 expert alignment");
    // Later blocks also contain larger IQ4_XS matrices (557056 bytes).
    // Allow one row of alignment padding for these mixed slots.
    const size_t slot_stride_ = turing_q4_cache_layers() > 16 ? 560560 :
                                turing_q4_cache_layers() ? kQ4Stride : kSlotStride;

    static bool option(const char * key) {
        const char * v = std::getenv(key);
        return v && std::strcmp(v, "1") == 0;
    }
    const bool split_ = turing_q4_cache_layers() == 40 && option("TURINGSERVE_Q4_POOLS");
    const bool slabs_ = turing_q4_cache_layers() == 40 && option("TURINGSERVE_Q4_SLABS");
    const int window_ = [] {
        const char * v = std::getenv("TURINGSERVE_Q4_ADMIT");
        if (!v || turing_q4_cache_layers() != 40) { return 0; }
        char * end = nullptr;
        long n = std::strtol(v, &end, 10);
        return *end || n < 1 || n > 4096 ? 0 : int(n);
    }();
    const int scratch_ = window_ ? 8 : 0;
    q4_pools::pool pools_[3] = {};
    std::unordered_map<const void *, q4_pools::history> history_;

    const int overlap_ = [] {
        const char * v = std::getenv("TURINGSERVE_Q4_DMA");
        return v && !std::strcmp(v, "2") ? 2 : v && !std::strcmp(v, "1") ? 1 : 0;
    }();
    cudaStream_t transfer_ = nullptr;
    cudaStream_t consumer_ = nullptr;
    cudaEvent_t ready_ = nullptr;
    bool can_overlap_ = false;
    // Diagnostic events are only allocated in traced runs. Collect the
    // previous group's measurements after the existing ID synchronization.
    struct span {
        cudaEvent_t begin = nullptr;
        cudaEvent_t end = nullptr;
        bool active = false;
        void init() {
            CUDA_CHECK(cudaEventCreate(&begin));
            CUDA_CHECK(cudaEventCreate(&end));
        }
        void release() {
            if (begin) { (void) cudaEventDestroy(begin); }
            if (end) { (void) cudaEventDestroy(end); }
        }
    };
    struct {
        span copies[3], prefix[3], compute[3];
        int count = 0;
        int64_t groups = 0, batches = 0, splits = 0;
        double dma_us = 0, overlap_us = 0;
    } timing_;
    void collect_overlap() {
        auto & t = timing_;
        if (!t.count) { return; }
        for (int i = 0; i < t.count; ++i) {
            auto & copy = t.copies[i];
            if (!copy.active) { continue; }
            float duration;
            CUDA_CHECK(cudaEventElapsedTime(&duration, copy.begin, copy.end));
            t.dma_us += duration * 1000;
            ++t.batches;
            auto intersect = [&](const span & work) {
                if (!work.active) { return; }
                float a, b;
                CUDA_CHECK(cudaEventElapsedTime(&a, copy.begin, work.begin));
                CUDA_CHECK(cudaEventElapsedTime(&b, copy.begin, work.end));
                t.overlap_us += 1000 * std::max(0.f, std::min(duration, b) - std::max(0.f, a));
            };
            for (int j = 0; j <= i; ++j) {
                intersect(t.prefix[j]);
                intersect(t.compute[j]);
            }
        }
        t.count = 0;
        if (++t.groups % 400 == 0) {
            std::fprintf(stderr, "q4-dma mode=%d groups=%lld batches=%lld splits=%lld dma_us=%.0f overlap_us=%.0f\n",
                overlap_, (long long)t.groups, (long long)t.batches, (long long)t.splits, t.dma_us, t.overlap_us);
        }
    }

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

    ~turing_moe_gpu_cache() {
        if (ready_) { (void) cudaEventDestroy(ready_); }
        if (transfer_) { (void) cudaStreamDestroy(transfer_); }
        for (int i = 0; i < 3; ++i) {
            timing_.copies[i].release();
            timing_.prefix[i].release();
            timing_.compute[i].release();
        }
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

    // Deliberately synchronous reference for measuring the routing tradeoff.
    // The unmodified top-k output and the probability vector stay on device
    // unless the single-row Qwen4 graph explicitly opts in.
    void prefer_resident(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
        static const float bonus = route_bonus();
        static const int protect = std::getenv("TURINGSERVE_Q4_PROTECT") ?
            std::atoi(std::getenv("TURINGSERVE_Q4_PROTECT")) : 7;
        const int layer = dst->op_params[3];
        const auto * src = dst->src[0];
        if (!(bonus > 0 && bonus <= 0.2f) || protect < 5 || protect > 7 || layer < 0 || layer >= 40 ||
            turing_q4_cache_layers() != 40 || !src || src->type != GGML_TYPE_F32 ||
            dst->type != GGML_TYPE_I32 || ggml_nelements(src) != 256 || ggml_nelements(dst) != 8 ||
            !ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        const auto & matrices = layer_ptrs_[layer];
        if (!matrices[0] || !matrices[1] || !matrices[2]) {
            return;
        }
        float prob[256];
        int ids[8];
        auto stream = ctx.stream();
        CUDA_CHECK(cudaMemcpyAsync(prob, src->data, sizeof(prob), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(ids, dst->data, sizeof(ids), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto resident = [&](int e) {
            for (const auto base : matrices) {
                const tensor_map * tm = find_tensor_map(base);
                const bool present = tm && uint32_t(e) < tm->slot.size() && tm->slot[e] >= 0;
                if (map_verify_enabled()) {
                    GGML_ASSERT(present == (ref_key_to_slot_.find({ base, e }) != ref_key_to_slot_.end()));
                }
                if (!present) {
                    return false;
                }
            }
            return true;
        };
        const auto change = q4_resident::prefer(prob, ids, bonus, protect, resident);
        replacements_ += change.count;
        if (change.count > 0) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, ids, sizeof(ids), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        route_mass_ += change.mass;
        if (++route_rows_ % 40 == 0) {
            std::fprintf(stderr, "q4-route rows=%lld replacements=%lld mean_mass=%.7f\n",
                         route_rows_, replacements_, route_mass_ / route_rows_);
        }
    }

    const int project_mode_ = [] {
        const char * v = std::getenv("TURINGSERVE_Q4_PROJECT");
        return v && !std::strcmp(v, "2") ? 2 : v && !std::strcmp(v, "1") ? 1 : 0;
    }();

    bool project_shape(const ggml_tensor * dst) const {
        const auto * w = dst->src[0];
        const auto * x = dst->src[1];
        const auto * ids = dst->src[2];
        const bool in = w->type == GGML_TYPE_IQ3_XXS;
        return (in || w->type == GGML_TYPE_IQ3_S || w->type == GGML_TYPE_IQ4_XS) &&
            w->ne[0] == (in ? 2048 : 512) && w->ne[1] == (in ? 512 : 2048) &&
            w->ne[2] == 256 && w->ne[3] == 1 && ggml_is_contiguous(w) &&
            w->buffer && ggml_backend_buffer_is_host(w->buffer) &&
            ids->type == GGML_TYPE_I32 && ids->ne[0] == 8 && ggml_nelements(ids) == 8 &&
            x->type == GGML_TYPE_F32 && x->ne[0] == w->ne[0] && x->ne[1] == (in ? 1 : 8) &&
            x->ne[2] == 1 && x->ne[3] == 1 && ggml_is_contiguous(x) &&
            dst->type == GGML_TYPE_F32 && dst->ne[0] == w->ne[1] && dst->ne[1] == 8 &&
            dst->ne[2] == 1 && dst->ne[3] == 1 && ggml_is_contiguous(dst);
    }

    // Pair only adjacent operations with an identical activation and route
    // tensor. Both graph outputs remain materialized for GLU and observers.
    bool try_pair(ggml_backend_cuda_context & ctx, ggml_tensor * a, ggml_tensor * b) {
        if (project_mode_ != 2 || !split_ || !slabs_ || window_ || overlap_ || route_bonus() ||
            ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_TURING ||
            b->op != GGML_OP_MUL_MAT_ID || !(b->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            a->src[1] != b->src[1] || a->src[2] != b->src[2] ||
            a->src[0]->type != GGML_TYPE_IQ3_XXS || b->src[0]->type != GGML_TYPE_IQ3_XXS ||
            !project_shape(a) || !project_shape(b) || a->src[0]->data == b->src[0]->data ||
            !std::strstr(a->src[0]->name, ".ffn_gate_exps.") ||
            !std::strstr(b->src[0]->name, ".ffn_up_exps.")) { return false; }
        const auto first = uintptr_t(a->data), second = uintptr_t(b->data);
        if ((first > second ? first - second : second - first) < ggml_nbytes(a)) { return false; }
        std::lock_guard<std::mutex> lock(mutex_);
        ensure_cache_locked(ctx.device, 200ULL * 1024ULL * 1024ULL);
        // The MRU window must protect the first eight slots throughout
        // insertion of the second eight, in the same pool, under one lock.
        if (!cache_dev_ || device_ != ctx.device || pools_[0].count < 32 ||
            turing_moe_stream_only() || pools_[0].stride != a->src[0]->nb[2]) { return false; }
        q4_projection pair;
        project_locked(ctx, a, &pair, nullptr);
        project_locked(ctx, b, &pair, static_cast<float *>(a->data));
        return true;
    }

    void mul_mat_id_host_src0(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
        // Locking scheme: cache mutex_ and ring mutex_ are separate non-recursive mutexes with strict
        // lock order cache -> ring (ring never touches cache). Holding cache mutex_ for the whole op
        // protects LRU slots/tensor maps and keeps staging_dev_/ids_pinned_ and the pointers returned
        // by ensure_* alive and unmodified by other threads until all enqueued host accesses finish.
        std::lock_guard<std::mutex> lock(mutex_);
        project_locked(ctx, dst, nullptr, nullptr);
    }

private:
    void project_locked(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                        q4_projection * pair, float * first_output) {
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

        static const bool wide = [] {
            const char * opt = std::getenv("TURINGSERVE_Q4_WIDE");
            return opt && std::strcmp(opt, "1") == 0;
        }();
        const bool wide_type = src0->type == GGML_TYPE_IQ3_S || src0->type == GGML_TYPE_IQ3_XXS ||
                               src0->type == GGML_TYPE_Q2_K;
        const int mmvq_mmid_max = wide && wide_type && turing_q4_cache_layers() == 40 && cc == GGML_CUDA_CC_TURING ?
            8 : get_mmvq_mmid_max_batch(src0->type, cc);
        // MMVQ indexes the channel as id * (nb[2] / type_size). Where
        // the physical slot is not block-aligned, express IDs in whole
        // rows, rounding each start up inside its slot.
        ensure_cache_locked(device, 200ULL * 1024ULL * 1024ULL);
        const int bucket = !split_ ? 0 : src0->type == GGML_TYPE_IQ3_S ? 1 :
                           src0->type == GGML_TYPE_IQ4_XS ? 2 : 0;
        auto & pool = pools_[bucket];
        const bool align_rows = turing_q4_cache_layers() && pool.stride % ts_src0 != 0;
        const size_t step = align_rows ? src0->nb[1] : pool.stride;
        const auto channel = [=](int32_t slot) -> int32_t {
            return align_rows ? int32_t((size_t(slot) * pool.stride + step - 1) / step) : slot;
        };
        const bool want_decode_lru =
            !turing_moe_stream_only() && (!split_ || expert_bytes == pool.stride) &&
            (dst->ne[2] <= mmvq_mmid_max) &&
            ggml_is_quantized(src0->type) &&
            (src0->ne[0] % QK8_1 == 0) &&
            (expert_bytes <= pool.stride) &&
            step && step % ts_src0 == 0 &&
            (!align_rows || (step <= pool.stride - expert_bytes && step >= 64));

        // Allocate 4 slices of ne_ids: slice 0 = raw D2H ids, slices 1..3 = per-op (gate/up/down)
        // remapped H2D ids so async H2D DMA never races with the next op before the next sync.
        int32_t * ids_host = ensure_ids_pinned_locked(device, (size_t) ne_ids * 4);
        static const bool trace = [] {
            const char * value = std::getenv("TURINGSERVE_Q4_IO");
            return value && std::strcmp(value, "1") == 0;
        }();
        const int64_t id_start = trace ? ggml_time_us() : 0;
        const bool reuse_ids = (!pair || first_output) &&
            (consumer_ == stream) && (ids == last_ids_tensor_) &&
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
            // With direct transfers the previous expert work is usually still
            // queued here. Optionally sleep through part of that wait. Always
            // synchronize before reading IDs, even when the timer overshoots.
            static const int nap_us = [] {
                const char * value = std::getenv("TURINGSERVE_Q4_NAP_US");
                if (!value) { return 0; }
                char * end = nullptr;
                const long us = std::strtol(value, &end, 10);
                return !*end && us > 0 && us <= 400 ? int(us) : 0;
            }();
            if (nap_us && n_tokens == 1 && ne_ids == 8 && q4_is_pinned(src0->data, size_t(n_experts) * expert_bytes)) {
                std::this_thread::sleep_for(std::chrono::microseconds(nap_us));
                if (trace) { ++trace_naps_; }
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (trace) { collect_overlap(); }
            consumer_ = stream;
            can_overlap_ = split_ && slabs_ && !window_ && device == device_ && route_bonus() == 0 &&
                (overlap_ || trace) && cache_dev_ && n_tokens == 1 && ne_ids == 8;
            last_ids_tensor_ = ids;
            last_ids_data_   = ids->data;
            last_ne_ids_     = ne_ids;
            last_src0_data_  = src0->data;
            ids_reuse_count_ = 0;
        }
        if (trace) {
            if (!reuse_ids) {
                trace_sync_us_ += ggml_time_us() - id_start;
                trace_reads_++;
            }
            if (std::strstr(src0->name, ".ffn_gate_exps.")) {
                int layer = -1;
                if (std::sscanf(src0->name, "blk.%d", &layer) == 1 && layer == 0) {
                    trace_sync_us_ = ggml_time_us() - id_start;
                    trace_direct_ = trace_stage_us_ = 0;
                    trace_inline_ = trace_pairs_ = 0;
                    trace_reads_ = 1;
                    trace_bypass_ = trace_bytes_ = trace_unique_ = trace_cached_ = trace_misses_ = 0;
                }
                used_mask_.assign((size_t) n_experts, 0);
                for (int64_t k = 0; k < ne_ids; ++k) {
                    const int e = ids_host[k];
                    GGML_ASSERT(e >= 0 && e < n_experts);
                    if (!used_mask_[e]) {
                        used_mask_[e] = 1;
                        ++trace_unique_;
                    }
                }
            }
        }
        int32_t * remapped_slice = ids_host + (size_t) (1 + ids_reuse_count_) * (size_t) ne_ids;

        can_overlap_ = can_overlap_ && want_decode_lru &&
            q4_overlap::eligible(n_tokens, n_exp_used, n_experts, pool.count, src1->ne[1], dst->ne[1]);
        if (want_decode_lru && cache_dev_ != nullptr && pool.count - scratch_ >= ne_ids * 2) {
            int32_t * remapped_host = remapped_slice;
            uint64_t local_hits = 0, local_misses = 0;

            if (route_bonus() > 0) {
                int layer;
                if (std::sscanf(src0->name, "blk.%d.", &layer) == 1 && layer >= 0 && layer < 40) {
                    const char * names[] = { ".ffn_gate_exps.", ".ffn_up_exps.", ".ffn_down_exps." };
                    for (int i = 0; i < 3; ++i) {
                        if (std::strstr(src0->name, names[i])) {
                            layer_ptrs_[layer][i] = src0->data;
                        }
                    }
                }
            }
            auto * base = static_cast<uint8_t *>(cache_dev_) + pool.offset;
            // Only one-token Qwen4 decode can bypass admission. A cold
            // matrix still runs normally in a private scratch slot.
            q4_pools::history * hist = nullptr;
            if (window_ && n_tokens == 1 && n_experts == 256 && ne_ids == 8) {
                hist = &history_[src0->data];
                ++hist->step;
            }
            uint64_t bypass = 0;
            const bool group = slabs_ && ne_ids <= 8;
            void * destinations[8];
            const void * sources[8];
            // Pass 1: touch all existing cache hits first so none of them can be evicted by misses in this same op
            tensor_map * tm = find_tensor_map(src0->data);
            for (int64_t k = 0; k < ne_ids; ++k) {
                const int32_t e = ids_host[k];
                const int32_t s = (tm && uint32_t(e) < tm->slot.size()) ? tm->slot[e] : -1;
                if (map_verify_enabled()) {
                    auto it = ref_key_to_slot_.find(turing_expert_key{ src0->data, e });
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
                    remapped_host[k] = s - pool.first;
                    ++local_hits;
                } else {
                    remapped_host[k] = -1;
                }
            }

            const int prefix = can_overlap_ && overlap_ == 2 ? q4_overlap::resident_prefix(remapped_host) : 0;
            // Pass 2: insert misses and enqueue pinned H2D DMA into their LRU slots
            tensor_map * tm_insert = get_or_create_tensor_map(src0->data, (int32_t) n_experts);
            for (int64_t k = 0; k < ne_ids; ++k) {
                if (remapped_host[k] >= 0) {
                    continue;
                }
                const int32_t e = ids_host[k];
                bool hit = false;
                const bool cold = hist && !hist->touch(e, window_) && slots_[pool.tail].used;
                const int32_t slot = cold ? pool.count - scratch_ + int(k) :
                    touch_or_insert_locked(*tm_insert, pool, src0->data, e, hit) - pool.first;
                bypass += cold;
                remapped_host[k] = slot;
                if (!hit) {
                    ++local_misses;
                    const uint8_t * src_ptr = (const uint8_t *) src0->data + (size_t) e * expert_bytes;
                    uint8_t       * dst_ptr = base + (size_t) channel(slot) * step;
                    if (group) {
                        destinations[local_misses - 1] = dst_ptr;
                        sources[local_misses - 1] = src_ptr;
                    } else {
                        turing_global_h2d_ring().copy_async(device, dst_ptr, src_ptr, expert_bytes, stream);
                    }
                }
            }

            const bool async_copy = can_overlap_ && overlap_ && local_misses;
            const bool measure = trace && can_overlap_;
            const int index = ids_reuse_count_;
            auto & copy = timing_.copies[index];
            auto & early = timing_.prefix[index];
            auto & late = timing_.compute[index];
            if (measure) {
                if (!copy.begin) {
                    copy.init();
                    early.init();
                    late.init();
                }
                timing_.count = index + 1;
                copy.active = local_misses != 0;
                early.active = late.active = false;
            }
            if (async_copy && !transfer_) {
                CUDA_CHECK(cudaStreamCreateWithFlags(&transfer_, cudaStreamNonBlocking));
                CUDA_CHECK(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming));
            }
            // Post routing IDs first so the tiny copy cannot queue
            // behind weight transfers on devices with one H2D engine.
            const bool by_value = pair || (project_mode_ && split_ && slabs_ && !overlap_ &&
                    cc == GGML_CUDA_CC_TURING && project_shape(dst));
            ggml_cuda_pool_alloc<int32_t> ids_dev(ctx.pool());
            if (!by_value) { ids_dev.alloc(size_t(ne_ids)); }
            if (trace && by_value) {
                ++trace_inline_;
                if (first_output) { ++trace_pairs_; }
            }
            auto upload = [&] {
                if (align_rows) {
                    for (int64_t k = 0; k < ne_ids; ++k) {
                        remapped_host[k] = channel(remapped_host[k]);
                    }
                }
                CUDA_CHECK(cudaMemcpyAsync(ids_dev.ptr, remapped_host, (size_t) ne_ids * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream));
            };
            if (async_copy) { upload(); }
            if (group && local_misses) {
                // All earlier layers completed at the ID barrier. The
                // current layer's slots are protected by the MRU window.
                cudaStream_t dma = async_copy ? transfer_ : stream;
                const auto stage_start = trace ? ggml_time_us() : 0;
                if (q4_is_pinned(src0->data, size_t(n_experts) * expert_bytes)) {
                    if (measure) { CUDA_CHECK(cudaEventRecord(copy.begin, dma)); }
                    for (size_t i = 0; i < local_misses; ++i) {
                        CUDA_CHECK(cudaMemcpyAsync(destinations[i], sources[i], expert_bytes, cudaMemcpyHostToDevice, dma));
                    }
                    if (trace) { trace_direct_ += local_misses * expert_bytes; }
                } else {
                    turing_global_h2d_ring().copy_group(device, destinations, sources, int(local_misses),
                        expert_bytes, dma, measure ? copy.begin : nullptr);
                }
                if (trace) { trace_stage_us_ += ggml_time_us() - stage_start; }
                if (measure) { CUDA_CHECK(cudaEventRecord(copy.end, dma)); }
                if (async_copy) { CUDA_CHECK(cudaEventRecord(ready_, dma)); }
            }
            if (trace) {
                trace_bypass_ += bypass;
                trace_cached_++;
                trace_misses_ += local_misses;
                trace_io(src0->name, n_tokens, local_misses * expert_bytes);
            }
            decode_hits_   += local_hits;
            decode_misses_ += local_misses;
            ++decode_calls_;
            if (map_verify_enabled() && (++verify_op_count_ % 4096) == 0) {
                verify_tables_locked();
            }
            if (turing_moe_cache_stats_enabled() && (decode_calls_ % 600 == 0)) {
                const uint64_t tot = decode_hits_ + decode_misses_;
                std::fprintf(stderr, "turing_moe_cache: decode calls=%llu hits=%llu misses=%llu (hit_rate=%.1f%%)\n",
                        (unsigned long long) decode_calls_,
                        (unsigned long long) decode_hits_,
                        (unsigned long long) decode_misses_,
                        tot ? (100.0 * (double) decode_hits_ / (double) tot) : 0.0);
                std::fflush(stderr);
            }

            if (!by_value && !async_copy) { upload(); }
            ggml_tensor src0_view = *src0;
            src0_view.data  = base;
            src0_view.ne[2] = channel(pool.count - 1) + 1;
            src0_view.nb[2] = step;
            src0_view.nb[3] = (size_t) pool.count * pool.stride;

            if (by_value) {
                q4_projection single;
                auto & routes = pair ? *pair : single;
                for (int k = 0; k < 8; ++k) {
                    routes.slot[(first_output ? 8 : 0) + k] = channel(remapped_host[k]);
                }
                if (pair && !first_output) { return; }
                float * output = static_cast<float *>(dst->data);
                if (first_output) { routes.second = output; }
                if (measure) { CUDA_CHECK(cudaEventRecord(late.begin, stream)); }
                ggml_cuda_q4_project(ctx, src0_view, *src1, first_output ? first_output : output, routes);
                if (measure) {
                    CUDA_CHECK(cudaEventRecord(late.end, stream));
                    late.active = true;
                }
                return;
            }

            ggml_tensor ids_view = *ids;
            ids_view.data  = ids_dev.ptr;
            ids_view.nb[0] = sizeof(int32_t);
            ids_view.nb[1] = (size_t) n_exp_used * sizeof(int32_t);
            ids_view.nb[2] = (size_t) ne_ids * sizeof(int32_t);
            ids_view.nb[3] = ids_view.nb[2];

            // Keep both launches on the original compute stream. Splitting
            // consecutive channels preserves down-input and output order.
            const int cut = async_copy && prefix > 0 && prefix < 8 ? prefix : 0;
            auto project = [&](int start, int count, span & work) {
                ggml_tensor x = *src1, y = *dst, routes = ids_view;
                if (cut) {
                    routes.data = ids_dev.ptr + start;
                    routes.ne[0] = count;
                    if (x.ne[1] > 1) {
                        x.data = static_cast<uint8_t *>(x.data) + start * x.nb[1];
                        x.ne[1] = count;
                    }
                    y.data = static_cast<uint8_t *>(y.data) + start * y.nb[1];
                    y.ne[1] = count;
                }
                if (measure) { CUDA_CHECK(cudaEventRecord(work.begin, stream)); }
                ggml_cuda_mul_mat_vec_q(ctx, &src0_view, &x, &routes, &y);
                if (measure) {
                    CUDA_CHECK(cudaEventRecord(work.end, stream));
                    work.active = true;
                }
            };
            if (cut) {
                project(0, cut, early);
                if (measure) { ++timing_.splits; }
            }
            if (async_copy) { CUDA_CHECK(cudaStreamWaitEvent(stream, ready_, 0)); }
            project(cut, int(n_exp_used) - cut, late);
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
        if (trace) { trace_io(src0->name, n_tokens, copy_experts_count * expert_bytes); }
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

        const bool direct = q4_is_pinned(src0->data, size_t(n_experts) * expert_bytes);
        auto stage = [&](void * dst_ptr, const void * src_ptr, size_t bytes) {
            if (direct) {
                CUDA_CHECK(cudaMemcpyAsync(dst_ptr, src_ptr, bytes, cudaMemcpyHostToDevice, stream));
            } else {
                turing_global_h2d_ring().copy_async(device, dst_ptr, src_ptr, bytes, stream);
            }
        };
        if (stream_full) {
            stage(staging_ptr, src0->data, size_t(n_experts) * expert_bytes);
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
                stage((uint8_t *) staging_ptr + (size_t) dst_start * expert_bytes,
                        (const uint8_t *) src0->data + (size_t) e * expert_bytes,
                        (size_t) run_len * expert_bytes);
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
    // One summary per Qwen4 evaluation. The ID wait includes upstream
    // CUDA work on the same stream and is not pure PCIe transfer time.
    int64_t trace_inline_ = 0, trace_pairs_ = 0;
    int64_t trace_naps_ = 0, trace_direct_ = 0, trace_stage_us_ = 0;
    int64_t trace_sync_us_ = 0, trace_reads_ = 0, trace_bytes_ = 0;
    int64_t trace_bypass_ = 0, trace_unique_ = 0, trace_cached_ = 0, trace_misses_ = 0;
    void trace_io(const char * name, int64_t width, size_t bytes) {
        trace_bytes_ += bytes;
        if (std::strcmp(name, "blk.39.ffn_down_exps.weight") == 0) {
            std::fprintf(stderr, "q4-io width=%lld unique=%lld bytes=%lld reads=%lld wait_us=%lld cached=%lld misses=%lld bypass=%lld direct=%lld stage_us=%lld naps_total=%lld inline_ids=%lld pairs=%lld\n",
                (long long) width, (long long) trace_unique_, (long long) trace_bytes_,
                (long long) trace_reads_, (long long) trace_sync_us_,
                (long long) trace_cached_, (long long) trace_misses_, (long long) trace_bypass_,
                (long long) trace_direct_, (long long) trace_stage_us_, (long long) trace_naps_,
                (long long) trace_inline_, (long long) trace_pairs_);
        }
    }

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

        const size_t n_slots = q4_pools::layout(pools_, budget, slot_stride_, split_, scratch_);
        if (n_slots < 64) {
            std::fprintf(stderr, "turing_moe_cache: insufficient free VRAM (free=%.1f MiB, budget=%.1f MiB); LRU decode cache disabled\n",
                    free_b / (1024.0 * 1024.0), budget / (1024.0 * 1024.0));
            std::fflush(stderr);
            return;
        }

        const auto & last = pools_[split_ ? 2 : 0];
        const size_t alloc_bytes = last.offset + last.count * last.stride;
        cudaError_t err = cudaMalloc(&cache_dev_, alloc_bytes);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "turing_moe_cache: cudaMalloc(%.1f MiB) failed; LRU decode cache disabled\n",
                    alloc_bytes / (1024.0 * 1024.0));
            std::fflush(stderr);
            cache_dev_ = nullptr;
            return;
        }

        slots_.resize(n_slots);
        if (map_verify_enabled()) {
            ref_key_to_slot_.reserve(n_slots * 2);
        }
        for (const auto & pool : pools_) {
            if (!pool.count) { continue; }
            for (int i = pool.head; i <= pool.tail; ++i) {
                slots_[i].prev = i == pool.head ? -1 : i - 1;
                slots_[i].next = i == pool.tail ? -1 : i + 1;
            }
        }
        std::fprintf(stderr, "turing_moe_cache: allocated %.1f MiB (%zu slots, pools=%d slabs=%d admission=%d; free VRAM before=%.1f MiB)\n",
                alloc_bytes / (1024.0 * 1024.0), n_slots, int(split_), int(slabs_), window_, free_b / (1024.0 * 1024.0));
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

    static constexpr size_t kBaseBuckets = 1024;
    struct base_bucket {
        const void * base = nullptr;
        tensor_map * map  = nullptr;
    };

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

    static bool map_verify_enabled() {
        static const bool enabled = [] {
            const char * v = std::getenv("TURINGSERVE_MOE_MAP_VERIFY");
            return v && std::strcmp(v, "1") == 0;
        }();
        return enabled;
    }

    void verify_tables_locked() const {
        size_t cells = 0;
        for (const auto & m : tensor_maps_) {
            for (const int32_t s : m->slot) {
                if (s >= 0) { ++cells; }
            }
        }
        GGML_ASSERT(cells == ref_key_to_slot_.size());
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
        if (map_verify_enabled()) {
            auto it = ref_key_to_slot_.find(turing_expert_key{ base, expert });
            const int32_t ref_s = it != ref_key_to_slot_.end() ? it->second : -1;
            GGML_ASSERT(tm.slot[expert] == ref_s);
        }
        if (tm.slot[expert] >= 0) {
            const int32_t s = tm.slot[expert];
            move_to_head(pool, s);
            hit = true;
            if (map_verify_enabled()) {
                GGML_ASSERT(hit && ref_key_to_slot_.find({ base, expert })->second == s);
            }
            return s;
        }

        // Age a bounded window of cold candidates. The current op
        // touches at most half the cache and those slots are at the head.
        int32_t s = pool.tail;
        if (turing_q4_cache_layers() && slots_[s].used) {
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
            if (map_verify_enabled()) {
                ref_key_to_slot_.erase(slots_[s].key);
            }
        }
        slots_[s].key  = { base, expert };
        slots_[s].used = true;
        slots_[s].map  = &tm;
        tm.slot[expert] = s;
        move_to_head(pool, s);
        hit = false;
        if (map_verify_enabled()) {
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

    std::mutex mutex_;

    static float route_bonus() {
        static const char * value = std::getenv("TURINGSERVE_Q4_ROUTE_BONUS");
        static const float bonus = value ? std::strtof(value, nullptr) : 0.0f;
        return bonus;
    }
    const void * layer_ptrs_[40][3] = {};
    long long route_rows_ = 0, replacements_ = 0;
    double route_mass_ = 0;

    bool   cache_init_    = false;
    int    device_        = 0;
    void * cache_dev_     = nullptr;
    std::vector<slot_node> slots_;
    base_bucket base_table_[kBaseBuckets] = {};
    std::vector<std::unique_ptr<tensor_map>> tensor_maps_;
    std::unordered_map<const void *, tensor_map *> base_overflow_;
    std::unordered_map<turing_expert_key, int32_t, turing_expert_key_hash> ref_key_to_slot_;
    uint64_t verify_op_count_ = 0;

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
