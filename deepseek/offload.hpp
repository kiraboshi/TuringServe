#pragma once
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "model.hpp"

#include <array>
#include <cstdlib>
#include <cstring>

namespace ds {
// Optional resident matrix path. Never upload entire routed expert slabs or the
// Engram lookup table. Cache the backend graph and allocation per projection.
struct Resident {
    using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    using Buffer  = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
    Context       context{ nullptr, ggml_free };
    Buffer        buffer{ nullptr, ggml_backend_buffer_free };
    ggml_tensor * w     = nullptr;
    ggml_tensor * input = nullptr, *output = nullptr;
    ggml_cgraph * graph = nullptr;

    bool prepare(ggml_backend_t backend, const Tensor & t, size_t room, int groups = 1, int id = 0) {
        auto * src = t.t;
        require(groups > 0 && src->ne[1] % groups == 0 && id >= 0 && id < src->ne[2], "Invalid projection slice");
        context.reset(ggml_init({ ggml_graph_overhead_custom(8, false) + 8 * ggml_tensor_overhead(), nullptr, true }));
        require(bool(context), "Cannot create offload context");
        auto ctx = context.get();
        w        = ggml_new_tensor_3d(ctx, src->type, src->ne[0], src->ne[1] / groups, groups);
        input    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, src->ne[0], 1, groups);
        output   = ggml_mul_mat(ctx, w, input);
        if (!ggml_backend_supports_op(backend, output)) {
            return false;
        }
        graph = ggml_new_graph_custom(ctx, 8, false);
        ggml_build_forward_expand(graph, output);
        auto buft = ggml_backend_get_default_buffer_type(backend);
        if (ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, buft) > room) {
            return false;
        }
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx, backend));
        if (!buffer) {
            return false;
        }
        ggml_backend_tensor_set(w, t.data() + id * src->nb[2], 0, ggml_nbytes(w));
        return true;
    }

    floats run(ggml_backend_t backend, const floats & x) {
        floats y(ggml_nelements(output));
        require(ggml_nbytes(input) == x.size() * sizeof(float) && ggml_nbytes(output) == y.size() * sizeof(float),
                "Resident matrix dimensions");
        ggml_backend_tensor_set(input, x.data(), 0, ggml_nbytes(input));
        require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "Backend projection failed");
        ggml_backend_tensor_get(output, y.data(), 0, ggml_nbytes(output));
        return y;
    }
};

struct Offload {
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>   engine{ nullptr, ggml_backend_free };
    std::unordered_map<const Tensor *, std::unique_ptr<Resident>> graphs;
    size_t                                                        used = 0, hits = 0;

    struct Entry {
        std::array<Resident, 3> ops;
        size_t                  bytes = 0, last = 0;
    };

    std::unordered_map<int, std::unique_ptr<Entry>> experts;
    std::array<unsigned, 40 * 384>                  freq{};
    size_t expert_limit = 0, expert_bytes = 0, requests = 0, cache_hits = 0, admissions = 0, failed = 0;
    bool   prefetch = false;

    // Misses can reuse one synchronized staging projection per shape and type.
    // Reserve this within the expert budget before filling persistent slots.
    bool                              stream        = false;
    size_t                            staging_bytes = 0, streamed_bytes = 0;
    vector<std::unique_ptr<Resident>> staging;
    static constexpr size_t           scratch_limit = 16 << 20;

    Resident * stage(const Tensor & t, int id) {
        auto src = t.t;
        require(id >= 0 && id < src->ne[2], "Bad staging index");
        for (auto & slot : staging) {
            auto w = slot->w;
            if (w->type == src->type && w->ne[0] == src->ne[0] && w->ne[1] == src->ne[1]) {
                ggml_backend_tensor_set(w, t.data() + id * src->nb[2], 0, ggml_nbytes(w));
                streamed_bytes += ggml_nbytes(w);
                return slot.get();
            }
        }
        auto op = std::make_unique<Resident>();
        if (!op->prepare(engine.get(), t, scratch_limit - staging_bytes, 1, id)) {
            ++failed;
            return nullptr;
        }
        staging_bytes += ggml_backend_buffer_get_size(op->buffer.get());
        require(staging_bytes <= scratch_limit, "Staging budget exceeded");
        streamed_bytes += ggml_nbytes(op->w);
        staging.push_back(std::move(op));
        return staging.back().get();
    }

    bool frozen = false;

    // Admit recurrent experts only. Break frequency ties by recency on
    // eviction, and require a strictly higher score to replace a resident.
    Entry * lookup(int layer, int id, const std::array<const Tensor *, 3> & weights) {
        if (!expert_limit) {
            return nullptr;
        }
        int key = 384 * layer + id;
        if (++requests % 7680 == 0) {
            for (auto & f : freq) {
                f /= 2;
            }
        }
        auto score = ++freq.at(key);
        auto it    = experts.find(key);
        if (it != experts.end()) {
            ++cache_hits;
            it->second->last = requests;
            return it->second.get();
        }
        if (frozen || score < 2) {
            return nullptr;
        }
        size_t need = 0;
        for (auto t : weights) {
            need += t->t->nb[2] + sizeof(float) * (t->t->ne[0] + t->t->ne[1]);
        }
        if (need > expert_limit) {
            return nullptr;
        }
        while (need > expert_limit - expert_bytes) {
            auto victim = std::min_element(experts.begin(), experts.end(), [&](auto & a, auto & b) {
                auto x = freq[a.first], y = freq[b.first];
                return x != y ? x < y : a.second->last < b.second->last;
            });
            if (victim == experts.end() || freq[victim->first] >= score) {
                return nullptr;
            }
            expert_bytes -= victim->second->bytes;
            experts.erase(victim);
        }
        auto item  = std::make_unique<Entry>();
        item->last = requests;
        for (int i = 0; i < 3; i++) {
            auto & op = item->ops[i];
            if (!op.prepare(engine.get(), *weights[i], expert_limit - expert_bytes - item->bytes, 1, id)) {
                ++failed;
                return nullptr;
            }
            item->bytes += ggml_backend_buffer_get_size(op.buffer.get());
            require(item->bytes + expert_bytes <= expert_limit, "Expert budget exceeded");
        }
        expert_bytes += item->bytes;
        ++admissions;
        return experts.emplace(key, std::move(item)).first->second.get();
    }

    void init(const Model & model, const char * name, int mib, int expert_mib = 0) {
        require(expert_mib >= 0 && expert_mib <= 8192, "Invalid expert budget");
        expert_limit = size_t(expert_mib) << 20;
        require(mib > 0 && mib <= 8192, "Offload budget must be 1..8192 MiB");
        auto dev = ggml_backend_dev_by_name(name);
        require(dev != nullptr, "Requested ggml backend unavailable. Check build options.");
        const size_t limit = size_t(mib) << 20;
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            size_t avail = 0, total = 0;
            ggml_backend_dev_memory(dev, &avail, &total);
            require(avail >= limit + expert_limit + (size_t(1) << 30),
                    "Insufficient free VRAM for budget plus 1 GiB headroom");
        }
        if (stream) {
            require(expert_limit >= scratch_limit, "Streaming requires at least 16 MiB of expert space");
            expert_limit -= scratch_limit;
        }
        engine.reset(ggml_backend_dev_init(dev, nullptr));
        require(bool(engine), "Cannot initialize backend");
        // Keep close to the memory cap without partial expert uploads.
        vector<const Tensor *> order;
        for (auto & [key, t] : model.tensors) {
            if (t.t->ne[2] != 1 || t.t->ne[3] != 1 || !ggml_is_quantized(t.t->type) || key == "token_embd.weight" ||
                key == "per_layer_token_embd.weight" || ggml_nbytes(t.t) < (1 << 20)) {
                continue;
            }
            order.push_back(&t);
        }
        std::sort(order.begin(), order.end(), [](auto a, auto b) {
            auto x = ggml_nbytes(a->t), y = ggml_nbytes(b->t);
            return x != y ? x > y : std::strcmp(a->t->name, b->t->name) < 0;
        });
        for (auto t : order) {
            if (ggml_nbytes(t->t) > limit - used) {
                continue;
            }
            auto slot = std::make_unique<Resident>();
            if (!slot->prepare(engine.get(), *t, limit - used,
                               string(t->t->name).find("attn_output_a.") != string::npos ? 8 : 1)) {
                continue;
            }
            used += ggml_backend_buffer_get_size(slot->buffer.get());
            require(used <= limit, "Offload exceeded configured budget");
            graphs.emplace(t, std::move(slot));
        }
        require(!graphs.empty(), "No supported projections fit requested offload budget");
        std::cerr << "backend=" << name << " resident_matrices=" << graphs.size() << " allocated_bytes=" << used
                  << "\n";
    }

    bool apply(const Tensor & t, const floats & x, floats & result) {
        auto it = graphs.find(&t);
        if (it == graphs.end()) {
            return false;
        }
        result = it->second->run(engine.get(), x);
        ++hits;
        return true;
    }
};
}  // namespace ds
