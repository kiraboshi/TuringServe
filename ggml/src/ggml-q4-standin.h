#pragma once

#include "ggml-impl.h"
#include "ggml-backend.h"
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// Single-token Qwen4 CPU split, before the unmodified weighted reduction.
namespace q4_standin {
constexpr int D = 2048, K = 8, E = 256;
struct key {
    uint32_t layer, dim, experts, gate, up, down;
    uint64_t hash;
};
static_assert(sizeof(key) == 32, "fixed-width key");

struct layer {
    key id{};
    FILE * log = nullptr;
    const void * bases[3]{};
    ~layer() { if (log) { fclose(log); } }

    struct fit {
        float residual = 1;
        std::vector<float> values;
    };
    std::array<fit,E> models;
    unsigned rank = 0;
    void load(const char * root) {
        FILE * f = fopen((std::string(root) + "/layer-" + std::to_string(id.layer) + ".bin").c_str(), "rb");
        if (!f) { return; }
        char magic[8];
        key saved;
        unsigned r;
        bool ok = fread(magic, 8, 1, f) && memcmp(magic, "Q4RIDGE1", 8) == 0 &&
            fread(&saved, sizeof(saved), 1, f) && !memcmp(&id, &saved, sizeof(id)) &&
            fread(&r, 4, 1, f) && (r == 4 || r == 8 || r == 16);
        int loaded = 0;
        while (ok) {
            struct { uint32_t expert, train, valid; float error; } h;
            const auto bytes = fread(&h, 1, sizeof(h), f);
            if (!bytes && feof(f)) { break; }
            if (bytes != sizeof(h) || h.expert >= E || !models[h.expert].values.empty()) { ok = false; break; }
            auto & m = models[h.expert];
            m.values.resize(D*(2*r+1));
            ok = fread(m.values.data(), sizeof(float), m.values.size(), f) == m.values.size() &&
                std::all_of(m.values.begin(), m.values.end(), [](float v) { return std::isfinite(v); });
            if (ok && h.train >= 4*r && h.valid >= 4 && h.error >= 0 && h.error < 1) {
                m.residual = h.error;
                ++loaded;
            }
        }
        fclose(f);
        if (ok) { rank = r; }
        fprintf(stderr, "q4-fit layer=%u rank=%u accepted=%d\n", id.layer, rank, ok ? loaded : 0);
    }

    void init(ggml_tensor ** nodes, int il, const char * capture) {
        ggml_tensor * w[] = {nodes[0]->src[0], nodes[1]->src[0], nodes[3]->src[0]};
        id = {uint32_t(il), D, E, uint32_t(w[0]->type), uint32_t(w[1]->type), uint32_t(w[2]->type),
              UINT64_C(14695981039346656037)};
        for (int k = 0; k < 3; ++k) {
            bases[k] = w[k]->data;
            const auto * p = static_cast<const uint8_t *>(bases[k]);
            const size_t bytes = ggml_nbytes(w[k]);
            for (size_t j = 0; j < bytes; ++j) {
                id.hash = (id.hash ^ p[j]) * UINT64_C(1099511628211);
            }
        }
        const char * root = getenv("TURINGSERVE_Q4_STANDINS");
        if (!capture && root && *root) { load(root); }
        if (capture && *capture) {
            log = fopen((std::string(capture) + "/layer-" + std::to_string(il) + ".bin").c_str(), "wbx");
            if (log) {
                fwrite("Q4TRACE1", 8, 1, log);
                fwrite(&id, sizeof(id), 1, log);
            } else {
                fprintf(stderr, "Q4 capture unavailable for layer %d\n", il);
            }
        }
    }
};

struct settings {
    int limit = 0;
    float mass = 0.12f, error = 0.95f;
    bool skip = false;
    settings() {
        const auto read = [](const char * name, float fallback, float max) {
            const auto * s = getenv(name);
            if (!s) { return fallback; }
            char * end = nullptr;
            const float v = strtof(s, &end);
            return !*end && v >= 0 && v <= max ? v : 0.0f;
        };
        limit = int(read("TURINGSERVE_Q4_LIMIT", 0, 2));
        mass = read("TURINGSERVE_Q4_MASS", mass, 0.25f);
        error = read("TURINGSERVE_Q4_ERROR", error, 0.9999f);
        skip = read("TURINGSERVE_Q4_SKIP", 0, 1) == 1;
    }
};

struct counters {
    uint64_t calls = 0, hits = 0, replaced = 0, exact = 0;
    double mass = 0;
    void report() const {
        fprintf(stderr, "q4-route calls=%llu covered=%llu replaced=%llu mass=%.6f fallback=%llu\n",
            (unsigned long long) calls, (unsigned long long) hits, (unsigned long long) replaced,
            mass, (unsigned long long) exact);
    }
    ~counters() { if (calls) { report(); } }
};

static inline void predict(const float * values, unsigned rank, const float * x, float * y) {
    std::copy_n(values, D, y);
    const float * v = values + D;
    const float * u = v + rank*D;
    for (unsigned j = 0; j < rank; ++j, v += D, u += D) {
        float dot = 0;
        for (int i = 0; i < D; ++i) { dot += v[i]*x[i]; }
        for (int i = 0; i < D; ++i) { y[i] += dot*u[i]; }
    }
}

static inline int select(const layer & l, const settings & cfg, const float * weights,
                         const int32_t * ids, bool * replace, counters & stats) {
    int order[K];
    float sum = 0;
    for (int i = 0; i < K; ++i) {
        if (!(weights[i] >= 0 && weights[i] <= 1) || ids[i] < 0 || ids[i] >= E) { return 0; }
        sum += weights[i];
        order[i] = i;
    }
    if (std::abs(sum - 1) > 0.001f) { return 0; }
    std::sort(order, order+K, [weights](int i, int j) { return weights[i] < weights[j]; });
    int count = 0;
    float mass = 0;
    for (int j = 0; j < K; ++j) {
        const int i = order[j];
        const float residual = l.models[ids[i]].residual;
        if (!l.rank || residual > cfg.error) { continue; }
        ++stats.hits;
        if (j >= K/2 || count == cfg.limit || mass + weights[i] > cfg.mass ||
            residual*weights[i] > 0.08f) { continue; }
        replace[i] = true;
        ++count;
        mass += weights[i];
    }
    stats.mass += mass;
    return count;
}

struct request {
    layer * state = nullptr;
    int32_t ids[K];
    float x[D];
    ggml_tensor * down = nullptr;

    bool replace[K]{};
    int32_t compact[K];
    ggml_tensor route_copy;
    ggml_tensor * original = nullptr;
    ggml_tensor ** nodes = nullptr;
    bool skip = false;

    void reduce(ggml_tensor ** n, ggml_cgraph * next) {
        static const settings cfg;
        static thread_local counters stats;
        if (!cfg.limit || !state->rank) { return; }
        auto * weighted = next->nodes[0];
        if (weighted->op != GGML_OP_MUL || strncmp(weighted->name, "ffn_moe_weighted-", 17) != 0) { return; }
        auto * weights = weighted->src[1];
        if (!weights || weights->type != GGML_TYPE_F32 || ggml_nelements(weights) != K ||
            !ggml_is_contiguous(weights)) { return; }
        float w[K];
        ggml_backend_tensor_get(weights, w, 0, sizeof(w));
        int replaced = select(*state, cfg, w, ids, replace, stats);
        stats.calls++;
        stats.replaced += replaced;
        stats.exact += replaced == 0;
        if (stats.calls == 1 || stats.calls % 128 == 0) { stats.report(); }
        if (!replaced) { return; }
        nodes = n;
        original = down->src[2];
        route_copy = *original;
        route_copy.data = compact;
        int count = 0;
        for (int i = 0; i < K; ++i) {
            if (!replace[i]) { compact[count++] = ids[i]; }
        }
        route_copy.ne[0] = count;
        route_copy.nb[1] = route_copy.nb[2] = route_copy.nb[3] = count*sizeof(int32_t);
        skip = cfg.skip;
        // Synchronous CPU graph. Preserve node identity for use counts and fusion.
        for (int j = 0; j < 4; ++j) {
            auto * node = nodes[j];
            if (j != 2) { node->src[2] = &route_copy; }
            node->ne[1] = count;
            node->nb[2] = node->nb[3] = node->nb[1]*count;
        }
    }

    void restore(bool success) {
        for (int j = 0; j < 4; ++j) {
            auto * node = nodes[j];
            if (j != 2) { node->src[2] = original; }
            node->ne[1] = K;
            node->nb[2] = node->nb[3] = node->nb[1]*K;
        }
        if (!success) { return; }
        // Scatter from the back so no exact row is overwritten before it is read.
        auto * data = static_cast<float *>(down->data);
        int count = int(route_copy.ne[0]);
        for (int i = K-1; i >= 0; --i) {
            float * dst = data + i*D;
            if (!replace[i]) {
                if (--count != i) { memcpy(dst, data + count*D, D*sizeof(float)); }
            } else if (skip) {
                std::fill_n(dst, D, 0.0f);
            } else {
                predict(state->models[ids[i]].values.data(), state->rank, x, dst);
            }
        }
    }

    void prepare(ggml_cgraph & graph, ggml_backend_t backend, ggml_cgraph * next) {
        if (graph.n_nodes != 4 || !next || !next->n_nodes || strcmp(ggml_backend_name(backend), "CPU")) { return; }
        auto ** n = graph.nodes;
        down = n[3];
        if (down->op != GGML_OP_MUL_MAT_ID || down->op_params[1] <= 0) { return; }
        const int il = down->op_params[1] - 1;
        if (il < 0 || il >= 40 ||
            n[0]->op != GGML_OP_MUL_MAT_ID || n[1]->op != GGML_OP_MUL_MAT_ID ||
            n[2]->op != GGML_OP_GLU || ggml_get_glu_op(n[2]) != GGML_GLU_OP_SWIGLU ||
            n[2]->src[0] != n[0] || n[2]->src[1] != n[1] || down->src[1] != n[2] ||
            n[0]->src[1] != n[1]->src[1] || n[0]->src[2] != n[1]->src[2] ||
            down->src[2] != n[0]->src[2] || down->op_params[0] || n[0]->op_params[0] || n[1]->op_params[0]) { return; }
        const auto * input = n[0]->src[1];
        const auto * route = down->src[2];
        if (input->type != GGML_TYPE_F32 || !ggml_is_vector(input) || input->ne[0] != D ||
            route->type != GGML_TYPE_I32 || !ggml_is_vector(route) || route->ne[0] != K ||
            !ggml_is_contiguous(route) || !ggml_is_contiguous(input) ||
            down->ne[0] != D || n[0]->ne[0] != 512 || n[1]->ne[0] != 512) { return; }
        for (int i = 0; i < 4; ++i) {
            if (n[i]->type != GGML_TYPE_F32 || !ggml_is_contiguous(n[i]) || n[i]->ne[1] != K ||
                !ggml_is_matrix(n[i]) || (i != 2 && n[i]->src[0]->ne[2] != E)) { return; }
        }
        static thread_local layer layers[40];
        layer & current = layers[il];
        if (!current.bases[0]) { current.init(n, il, getenv("TURINGSERVE_Q4_CAPTURE")); }
        if (current.bases[0] != n[0]->src[0]->data || current.bases[1] != n[1]->src[0]->data ||
            current.bases[2] != down->src[0]->data) { return; }
        state = &current;
        memcpy(ids, route->data, sizeof(ids));
        memcpy(x, input->data, sizeof(x));
        if (!getenv("TURINGSERVE_Q4_CAPTURE")) { reduce(n, next); }
    }

    void finish(bool success) {
        if (nodes) { restore(success); }
        if (state && state->log && success) {
            FILE * f = state->log;
            fwrite(ids, sizeof(ids), 1, f);
            fwrite(x, sizeof(x), 1, f);
            fwrite(down->data, D*K*sizeof(float), 1, f);
            fflush(f);
        }
    }
};
}
