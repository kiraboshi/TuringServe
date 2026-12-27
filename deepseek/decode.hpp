#pragma once
// DeepSeek V4.1 Flash 1214 short-context text decoder. See DeepSeek-LICENSE.
#include "tiers.hpp"

#include <array>
#include <chrono>
#include <cstring>
#include <deque>
#include <iomanip>
#include <sstream>

namespace ds {
constexpr int D = 5120, H = 64, K = 512, W = 128, C = 4;
// 2048 candidate blocks of eight. Longer contexts need a second pruning stage.
constexpr int max_context = 16384;

float sigmoid(float v) {
    return 1.f / (1.f + std::exp(-v));
}

float dot(const float * a, const float * b, int n) {
    float sum = 0;
#pragma omp simd reduction(+ : sum)
    for (int i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

float inv_rms(const float * x, int n) {
    return 1.f / std::sqrt(dot(x, x, n) / n + 1e-20f);
}

const float * raw(const Tensor & t, int n) {
    require(t.t->type == GGML_TYPE_F32 && ggml_nelements(t.t) == n, t.t->name);
    return reinterpret_cast<const float *>(t.data());
}

void rms(floats & x, const Tensor & weight) {
    float scale = inv_rms(x.data(), x.size());
    auto  w     = raw(weight, x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] *= scale * w[i];
    }
}

// Independent input per group for the block-diagonal attention output.
// Only the selected expert's rows are touched in a routed matrix.
floats mv(const Tensor & t, const floats & x, int expert = 0, int groups = 1, const uint8_t * cached = nullptr) {
    const int n = t.t->ne[0], m = t.t->ne[1];
    require(groups > 0 && m % groups == 0 && size_t(n) * groups == x.size() && expert >= 0 && expert < t.t->ne[2] &&
                t.t->ne[3] == 1,
            t.t->name);
    const auto * base   = cached ? cached : t.data() + t.t->nb[2] * expert;
    const size_t stride = t.t->nb[1];
    floats       result(m);
#ifdef DS_CPU_DOT
    auto traits = ggml_get_type_traits_cpu(t.t->type);
    if (traits && traits->vec_dot) {
        const auto   type  = traits->vec_dot_type;
        const auto   pack  = ggml_get_type_traits_cpu(type)->from_float;
        const size_t width = ggml_row_size(type, n);
        require(pack != nullptr, "Missing activation packer");
        vector<uint8_t> packed(width * groups);
        for (int g = 0; g < groups; ++g) {
            pack(x.data() + g * n, packed.data() + g * width, n);
        }
#    pragma omp parallel for schedule(static) if (m >= 256)
        for (int j = 0; j < m; ++j) {
            traits->vec_dot(n, &result[j], 0, base + j * stride, 0, packed.data() + (j / (m / groups)) * width, 0, 1);
        }
        return result;
    }
#endif
    auto unpack = ggml_get_type_traits(t.t->type)->to_float;
    require(unpack || t.t->type == GGML_TYPE_F32, t.t->name);
#pragma omp parallel if (m >= 256)
    {
        floats row(n);
#pragma omp for schedule(static)
        for (int j = 0; j < m; ++j) {
            if (t.t->type == GGML_TYPE_F32) {
                std::memcpy(row.data(), base + j * stride, n * sizeof(float));
            } else {
                unpack(base + j * stride, row.data(), n);
            }
            result[j] = dot(row.data(), x.data() + (j / (m / groups)) * n, n);
        }
    }
    return result;
}

struct Mix {
    float pre[C], post[C], comb[C][C];
};

Mix sinkhorn(const floats & logits, const float * scale, const float * bias) {
    constexpr float eps = 1e-6f;
    Mix             out{};
    for (int i = 0; i < C; ++i) {
        out.pre[i]  = sigmoid(logits[i] * scale[0] + bias[i]) + eps;
        out.post[i] = 2 * sigmoid(logits[C + i] * scale[1] + bias[C + i]);
        auto & row  = out.comb[i];
        for (int j = 0; j < C; ++j) {
            int k  = 2 * C + C * i + j;
            row[j] = logits[k] * scale[2] + bias[k];
        }
        float mx = *std::max_element(row, row + C), total = 0;
        for (float & v : row) {
            total += (v = std::exp(v - mx));
        }
        for (float & v : row) {
            v = v / total + eps;
        }
    }
    for (int iter = 0; iter < 20; ++iter) {
        if (iter) {
            for (auto & row : out.comb) {
                float s = std::accumulate(row, row + C, eps);
                for (float & v : row) {
                    v /= s;
                }
            }
        }
        for (int j = 0; j < C; ++j) {
            float s = eps;
            for (auto & row : out.comb) {
                s += row[j];
            }
            for (auto & row : out.comb) {
                row[j] /= s;
            }
        }
    }
    return out;
}

floats collapse(const floats & h, const float * pre) {
    floats y(D);
    for (int c = 0; c < C; ++c) {
        for (int j = 0; j < D; ++j) {
            y[j] += pre[c] * h[c * D + j];
        }
    }
    return y;
}

void expand(floats & h, const floats & v, const Mix & m) {
    floats y(C * D);
    for (int c = 0; c < C; ++c) {
        for (int j = 0; j < D; ++j) {
            y[c * D + j] = m.post[c] * v[j];
        }
        for (int s = 0; s < C; ++s) {
            for (int j = 0; j < D; ++j) {
                y[c * D + j] += m.comb[s][c] * h[s * D + j];
            }
        }
    }
    h.swap(y);
}

struct RoPE {
    float cs[32], sn[32];

    RoPE(int pos, bool compressed) {
        double base       = compressed ? 160000. : 10000.;
        auto   correction = [&](double rotations) {
            return 32. * std::log(65536. / (6.283185307179586 * rotations)) / std::log(base);
        };
        double lo = std::floor(correction(32)), hi = std::ceil(correction(1));
        for (int i = 0; i < 32; ++i) {
            double ramp = compressed ? std::clamp((i - lo) / (hi - lo), 0., 1.) : 0.;
            double a    = pos * std::pow(base, -i / 32.) * (1. - ramp * 15. / 16.);
            cs[i]       = std::cos(a);
            sn[i]       = std::sin(a);
        }
    }

    void rotate(float * vec, bool inverse = false, int dim = K) const {
        for (int i = 0; i < 32; ++i) {
            auto * v = vec + dim - 64 + 2 * i;
            float  a = v[0], b = v[1], s = inverse ? -sn[i] : sn[i];
            v[0] = a * cs[i] - b * s;
            v[1] = a * s + b * cs[i];
        }
    }
};

struct Cache {
    std::deque<floats> recent;
    vector<floats>     compressed, keys;
    vector<int>        selected;
    floats             pending, gate;

    void push(floats v) {
        if (recent.size() == W) {
            recent.pop_front();
        }
        recent.push_back(std::move(v));
    }
};

// Index sources at 24, 28, 32 and 36 reuse the keys owned by layer 20.
// Within our context limit all candidate blocks fit, so only row top-k is needed.
vector<int> select_rows(const vector<floats> & keys, const floats & queries, const floats & weights) {
    require(queries.size() == 32 * 128 && weights.size() == 32 && keys.size() <= max_context, "Indexer geometry");
    vector<int> ids(keys.size());
    std::iota(ids.begin(), ids.end(), 0);
    if (keys.size() <= 512) {
        return ids;
    }
    floats scores(keys.size());
    for (const auto & k : keys) {
        require(k.size() == 128, "Indexer key width");
    }
#pragma omp parallel for schedule(static)
    for (int i = 0; i < int(keys.size()); ++i) {
        float score = 0;
        for (int h = 0; h < 32; ++h) {
            float logit = dot(queries.data() + h * 128, keys[i].data(), 128);
            score += weights[h] * std::max(0.f, logit);
        }
        scores[i] = score / 64.f;
    }
    std::partial_sort(ids.begin(), ids.begin() + 512, ids.end(),
                      [&](int i, int j) { return scores[i] == scores[j] ? i < j : scores[i] > scores[j]; });
    ids.resize(512);
    std::sort(ids.begin(), ids.end());
    return ids;
}

floats attend(const floats & q,
              const Cache &  local,
              const Cache *  shared,
              const float *  sink,
              size_t         visible = max_context) {
    vector<const float *> rows;
    for (auto & kv : local.recent) {
        rows.push_back(kv.data());
    }
    if (shared) {
        visible = std::min(visible, shared->compressed.size());
        if (visible <= 512) {
            for (size_t i = 0; i < visible; ++i) {
                rows.push_back(shared->compressed[i].data());
            }
        } else {
            require(shared->selected.size() == 512, "Missing sparse selection");
            for (int i : shared->selected) {
                rows.push_back(shared->compressed.at(i).data());
            }
        }
    }
    floats out(H * K);
#pragma omp parallel for schedule(static)
    for (int h = 0; h < H; ++h) {
        float  mx = sink[h];
        floats a(rows.size());
        for (size_t i = 0; i < a.size(); ++i) {
            a[i] = dot(q.data() + h * K, rows[i], K) / std::sqrt(float(K));
            mx   = std::max(mx, a[i]);
        }
        float sum = std::exp(sink[h] - mx);
        for (auto & v : a) {
            sum += (v = std::exp(v - mx));
        }
        for (size_t i = 0; i < a.size(); ++i) {
            float w = a[i] / sum;
            for (int j = 0; j < K; ++j) {
                out[h * K + j] += w * rows[i][j];
            }
        }
    }
    return out;
}

using Routes = std::array<std::pair<int, float>, 6>;

Routes route(floats scores, const float * bias) {
    require(scores.size() == 384, "Router size");
    std::array<int, 384> ids;
    std::iota(ids.begin(), ids.end(), 0);
    for (auto & v : scores) {
        v = std::sqrt(v > 20 ? v : std::log1p(std::exp(v)));
    }
    std::partial_sort(ids.begin(), ids.begin() + 6, ids.end(), [&](int a, int b) {
        float x = scores[a] + bias[a], y = scores[b] + bias[b];
        return x == y ? a < b : x > y;
    });
    Routes r;
    float  sum = 1e-20f;
    for (int i = 0; i < 6; ++i) {
        sum += scores[ids[i]];
    }
    for (int i = 0; i < 6; ++i) {
        r[i] = { ids[i], scores[ids[i]] * 1.5f / sum };
    }
    return r;
}

#include "drafter.hpp"

struct Decoder {
    std::unique_ptr<Drafter> draft;
    std::deque<floats>       ready;

    struct Verification {
        const int *                   targets;
        vector<std::array<Cache, 40>> checkpoints;
    };

    const Model &         model;
    mutable HostTier      host;
    mutable Standins      subs;
    mutable Offload       backend;
    std::array<Cache, 40> caches;
    vector<uint32_t>      history;
    int                   layer         = 0;
    bool                  trace         = false;
    bool                  index_enabled = true;

    explicit Decoder(const Model & m) : model(m) {}

    const Tensor & weight(const string & name) const {
        string key = "blk." + std::to_string(layer) + "." + name;
        auto   i   = model.tensors.find(key);
        require(i != model.tensors.end(), "Missing " + key);
        return i->second;
    }

    floats dense(const Tensor & w, const floats & x) const {
        floats result;
        if (backend.apply(w, x, result)) {
            return result;
        }
        return mv(w, x);
    }

    floats project(const string & name, const floats & x) const { return dense(weight(name + ".weight"), x); }

    Mix mix(const floats & h, const string & prefix) const {
        auto  values = project(prefix + "_fn", h);
        float s      = inv_rms(h.data(), h.size());
        for (float & v : values) {
            v *= s;
        }
        return sinkhorn(values, raw(weight(prefix + "_scale.weight"), 3), raw(weight(prefix + "_base.weight"), 24));
    }

    void engram(floats & h, const vector<uint64_t> & ids) const {
        auto & table = model.tensors.at("per_layer_token_embd.weight");
        floats input;
        for (int j = 0; j < 24; ++j) {
            auto v = table.row(ids[(layer == 1 ? 0 : 24) + j]);
            input.insert(input.end(), v.begin(), v.end());
        }
        auto kv = project("engram_kv", input);
        require(kv.size() == (C + 1) * D, "Engram projection shape");
        auto w = raw(weight("engram_gate.weight"), C * D);
        for (int c = 0; c < C; ++c) {
            auto  a = h.data() + c * D, k = kv.data() + c * D;
            float z = 0;
            for (int i = 0; i < D; ++i) {
                z += a[i] * k[i] * w[c * D + i];
            }
            z *= inv_rms(a, D) * inv_rms(k, D) / std::sqrt(float(D));
            float gate = sigmoid(std::copysign(std::sqrt(std::max(1e-6f, std::abs(z))), z));
            for (int i = 0; i < D; ++i) {
                a[i] += gate * kv[C * D + i];
            }
        }
    }

    void compress(Cache & state, const floats & x, int pos) {
        auto latent = project("attn_compressor_kv", x);
        int  anchor = pos;
        if (layer < 20) {
            auto score = project("attn_compressor_gate", x);
            if (pos % 2 == 0) {
                state.pending = std::move(latent);
                state.gate    = std::move(score);
                return;
            }
            for (int i = 0; i < K; ++i) {
                float a   = sigmoid(score[i] - state.gate[i]);
                latent[i] = a * latent[i] + (1 - a) * state.pending[i];
            }
            --anchor;
        }
        rms(latent, weight("attn_compressor_norm.weight"));
        if (index_enabled) {
            auto k = project("indexer.attn_k", latent);
            require(k.size() == 128, "Indexer key");
            rms(k, weight("indexer.k_norm.weight"));
            RoPE(anchor, true).rotate(k.data(), false, 128);
            state.keys.push_back(std::move(k));
        }
        RoPE(anchor, true).rotate(latent.data());
        state.compressed.push_back(std::move(latent));
    }

    floats attention(floats x, int pos) {
        rms(x, weight("attn_norm.weight"));
        auto qr = project("attn_q_a", x);
        rms(qr, weight("attn_q_a_norm.weight"));
        auto q  = project("attn_q_b", qr);
        auto kv = project("attn_kv", x);
        require(kv.size() == K && q.size() == H * K, "Attention shape");
        rms(kv, weight("attn_kv_a_norm.weight"));
        RoPE rope(pos, layer >= 2);
        for (int h = 0; h < H; ++h) {
            rope.rotate(q.data() + h * K);
        }
        rope.rotate(kv.data());
        auto & state = caches[layer];
        state.push(std::move(kv));
        const int source = layer >= 20 ? 20 : layer >= 14 ? 14 : layer >= 8 ? 8 : layer >= 2 ? 2 : -1;
        if (source == layer) {
            compress(state, x, pos);
        }
        if (source >= 0 && caches[source].compressed.size() > 512 &&
            (layer == source || (layer > 20 && layer % 4 == 0))) {
            auto & bank = caches[source];
            require(bank.keys.size() == bank.compressed.size(), "Uninitialized sparse keys");
            auto queries = project("indexer.attn_q_b", qr);
            require(queries.size() == 32 * 128, "Indexer query");
            for (int i = 0; i < 32; ++i) {
                rope.rotate(queries.data() + 128 * i, false, 128);
            }
            bank.selected = select_rows(bank.keys, queries, project("indexer.proj", x));
        }
        // A source may have already published the entire prompt chunk.
        // Later layers may only see completed groups through this position.
        const size_t visible = (pos + 1) / (layer < 20 ? 2 : 1);
        auto o = attend(q, state, source < 0 ? nullptr : &caches[source], raw(weight("attn_sinks.weight"), H), visible);
        for (int h = 0; h < H; ++h) {
            rope.rotate(o.data() + h * K, true);
        }
        floats a;
        auto & grouped = weight("attn_output_a.weight");
        if (!backend.apply(grouped, o, a)) {
            a = mv(grouped, o, 0, 8);
        }
        return project("attn_output_b", a);
    }

    floats expert(const floats & x, int id, float factor, const uint8_t * cached = nullptr) const {
        const string                  suffix  = id < 0 ? "_shexp.weight" : "_exps.weight";
        std::array<const Tensor *, 3> weights = { &weight("ffn_gate" + suffix), &weight("ffn_up" + suffix),
                                                  &weight("ffn_down" + suffix) };
        auto                          entry   = id < 0 ? nullptr : backend.lookup(layer, id, weights);
        auto                          mat     = [&](int op, const floats & input) {
            if (entry) {
                return entry->ops[op].run(backend.engine.get(), input);
            }
            if (id >= 0 && backend.stream) {
                if (auto slot = backend.stage(*weights[op], id)) {
                    return slot->run(backend.engine.get(), input);
                }
            }
            auto ptr = cached;
            if (ptr) {
                for (int j = 0; j < op; j++) {
                    ptr += weights[j]->t->nb[2];
                }
            }
            return id < 0 ? dense(*weights[op], input) : mv(*weights[op], input, id, 1, ptr);
        };
        auto  g = mat(0, x), u = mat(1, x);
        float limit = id < 0 ? model.shared_limits[layer] : model.limits[layer];
        for (size_t j = 0; j < g.size(); ++j) {
            float a = std::min(g[j], limit);
            g[j]    = factor * a * sigmoid(a) * std::clamp(u[j], -limit, limit);
        }
        return mat(2, g);
    }

    floats moe(floats x) const {
        rms(x, weight("ffn_norm.weight"));
        auto routes = route(project("ffn_gate_inp", x), raw(weight("exp_probs_b.bias"), 384));
        if (trace) {
            std::cerr << "layer " << layer << " experts";
            for (auto [id, w] : routes) {
                std::cerr << " " << id;
            }
            std::cerr << std::endl;
        }
        std::array<bool, 384> replace{};
        subs.routed += 6;
        if (subs.count) {
            auto ranked = routes;
            auto cost   = [&](auto r) {
                return r.second * r.second * subs.scale(384 * layer + r.first, 13);
            };
            std::stable_sort(ranked.begin(), ranked.end(), [&](auto a, auto b) { return cost(a) < cost(b); });
            for (int i = 0; i < subs.count; i++) {
                replace[ranked[i].first] = true;
            }
        }
        std::array<HostTier::Request, 6> requests;
        if (host.limit || !host.readers.threads.empty()) {
            HostTier::Matrices mats = { &weight("ffn_gate_exps.weight"), &weight("ffn_up_exps.weight"),
                                        &weight("ffn_down_exps.weight") };
            for (int i = 0; i < 6; i++) {
                auto id = routes[i].first;
                if (!replace[id] && !backend.experts.count(layer * 384 + id)) {
                    requests[i] = host.schedule(layer, id, mats);
                }
            }
        }
        if (backend.prefetch && host.readers.threads.empty()) {
            static const size_t page = sysconf(_SC_PAGESIZE);
            for (auto r : routes) {
                int id = r.first;
                if (replace[id] || host.entries.count(layer * 384 + id) || backend.experts.count(layer * 384 + id)) {
                    continue;
                }
                for (auto op : { "gate", "up", "down" }) {
                    auto & t   = weight(string("ffn_") + op + "_exps.weight");
                    auto   ptr = t.data() + id * t.t->nb[2];
                    size_t rem = reinterpret_cast<uintptr_t>(ptr) % page;
                    madvise(const_cast<uint8_t *>(ptr - rem), rem + t.t->nb[2], MADV_WILLNEED);
                }
            }
        }
        auto out = expert(x, -1, 1);
        for (int j = 0; j < 6; j++) {
            auto [id, w] = routes[j];
            if (replace[id]) {
                subs.add(layer * 384 + id, w, x, out);
                continue;
            }
            auto & req = requests[j];
            if (req.done.valid()) {
                req.done.get();
            }
            auto v = expert(x, id, w, req.block ? req.block->data.data() : nullptr);
            for (int i = 0; i < D; ++i) {
                out[i] += v[i];
            }
        }
        return out;
    }

    // Layer-major chunks keep a layer's dense pages and hot experts warm.
    // After position 512 the selected index set is per-query, so process
    // those positions serially until per-row sparse selections are stored.
    floats consume(const uint32_t * tokens, size_t n, bool logits, Verification * trial = nullptr) {
        vector<Drafter::Tap> taps(draft ? n : 0);
        if (trial) {
            trial->checkpoints.resize(n - 1);
        }
        const size_t start = history.size();
        require(n >= 1 && n <= 16 && start + n <= max_context, "Invalid chunk");
        require(n == 1 || start + n <= 512, "Sparse positions require serial processing");
        vector<vector<uint64_t>> ids(n);
        vector<floats>           states(n);
        vector<Mix>              previous(n);
        for (size_t i = 0; i < n; ++i) {
            require(tokens[i] < 129280, "Invalid token ID");
            history.push_back(tokens[i]);
            ids[i]   = model.rows(history);
            auto emb = model.tensors.at("token_embd.weight").row(tokens[i]);
            states[i].reserve(C * D);
            for (int c = 0; c < C; ++c) {
                states[i].insert(states[i].end(), emb.begin(), emb.end());
            }
            previous[i].pre[0] = 1;
        }
        for (layer = 0; layer < 40; ++layer) {
            for (size_t i = 0; i < n; ++i) {
                auto & h = states[i];
                if (layer == 1 || layer == 14) {
                    engram(h, ids[i]);
                }
                // Each pre vector is consumed by the NEXT sublayer.
                auto a = mix(h, "hc_attn");
                auto o = attention(collapse(h, previous[i].pre), start + i);
                expand(h, o, a);
                auto f = mix(h, "hc_ffn");
                auto v = moe(collapse(h, a.pre));
                expand(h, v, f);
                previous[i] = f;
                if (trial && i + 1 < n) {
                    trial->checkpoints[i][layer] = caches[layer];
                }
                if (draft && layer >= 36 && layer <= 38) {
                    float avg[4]        = { 0.25f, 0.25f, 0.25f, 0.25f };
                    taps[i][layer - 36] = collapse(h, avg);
                }
                if (trace) {
                    std::cerr << "residual " << layer << " " << norm(h) << " position " << start + i << "\n";
                }
            }
        }
        if (trial) {
            // Score all candidate inputs layer-major. The first rejected
            // proposal is replaced by the target argmax. The next call
            // consumes that correction, never an unverified suffix.
            for (size_t i = 0; i < n; i++) {
                auto h = collapse(states[i], previous[i].pre);
                rms(h, model.tensors.at("output_norm.weight"));
                ready.push_back(dense(model.tensors.at("output.weight"), h));
                auto &   y   = ready.back();
                uint32_t top = std::max_element(y.begin(), y.end()) - y.begin();
                if (i + 1 == n) {
                    break;
                }
                if (top != tokens[i + 1] || (trial->targets && uint32_t(trial->targets[i]) != top) || top == 1) {
                    caches = std::move(trial->checkpoints[i]);
                    history.resize(start + i + 1);
                    break;
                }
                ++draft->accepted;
            }
            for (size_t i = 0; i < ready.size(); i++) {
                draft->learn(taps[i], start + i);
            }
            return {};
        }
        if (draft) {
            for (size_t i = 0; i < n; i++) {
                draft->learn(taps[i], start + i);
            }
        }
        if (!logits) {
            return {};
        }
        auto out = collapse(states.back(), previous.back().pre);
        rms(out, model.tensors.at("output_norm.weight"));
        return dense(model.tensors.at("output.weight"), out);
    }

    floats verify(uint32_t seed, int remaining, const int * targets) {
        if (ready.empty()) {
            int n = std::min({ remaining - 1, draft->width, 511 - int(history.size()) });
            if (n <= 0) {
                return step(seed, true);
            }
            auto ids = draft->propose(seed, history.size(), n, backend);
            ids.insert(ids.begin(), seed);
            Verification state{ targets, {} };
            consume(ids.data(), ids.size(), true, &state);
        }
        auto y = std::move(ready.front());
        ready.pop_front();
        return y;
    }

    floats step(uint32_t token, bool logits) { return consume(&token, 1, logits); }

    floats prompt(const vector<uint32_t> & ids, size_t chunk) {
        require(!ids.empty() && chunk >= 1 && chunk <= 16, "Invalid prefill width");
        size_t i = 0;
        while (i < ids.size()) {
            size_t n      = i >= 512 ? 1 : std::min({ chunk, ids.size() - i, 512 - i });
            auto   logits = consume(ids.data() + i, n, i + n == ids.size());
            i += n;
            if (!logits.empty()) {
                return logits;
            }
        }
        throw std::logic_error("Empty prompt logits");
    }
};

int number(const char * s) {
    string v(s);
    require(!v.empty() && v.find_first_not_of("0123456789") == string::npos, "Expected unsigned integer");
    return std::stoi(v);
}

int generate(Model & model, int argc, char ** argv) {
    require(argc >= 5, "--generate COUNT ID [ID ...]");
    int count = number(argv[3]);
    require(count > 0 && size_t(argc - 4) + count <= max_context, "Prompt and completion must fit 16384 tokens");
    vector<uint32_t> tokens;
    for (int i = 4; i < argc; ++i) {
        int id = number(argv[i]);
        require(id < 129280, "Invalid token ID");
        tokens.push_back(id);
    }
    vector<int> forced;
    if (auto path = std::getenv("TS_DS_TARGETS")) {
        std::ifstream targets(path);
        string        id;
        while (targets >> id) {
            int v = number(id.c_str());
            require(v < 129280, "Invalid target");
            forced.push_back(v);
        }
        require(int(forced.size()) == count, "Expected one target per output");
    }
    Decoder decoder(model);
    if (auto s = std::getenv("TS_DS_HOST_MIB")) {
        int mib = number(s);
        require(mib <= 16384, "Host budget exceeds 16 GiB");
        decoder.host.limit = size_t(mib) << 20;
    }
    if (auto s = std::getenv("TS_DS_READERS")) {
        decoder.host.readers.start(number(s));
    }
    if (auto s = std::getenv("TS_DS_REPLACE")) {
        decoder.subs.init(fs::path(argv[1]).parent_path() / "aux/standins.bin", number(s));
    }
    decoder.backend.stream = std::getenv("TS_DS_STREAM") != nullptr;
    require(!decoder.backend.stream || std::getenv("TS_DS_OFFLOAD_MIB"), "Streaming needs offload");
    decoder.backend.prefetch = std::getenv("TS_DS_PREFETCH") != nullptr;
    auto cache               = std::getenv("TS_DS_EXPERT_MIB");
    require(!cache || std::getenv("TS_DS_OFFLOAD_MIB"), "Expert cache needs offload");
    if (auto budget = std::getenv("TS_DS_OFFLOAD_MIB")) {
        auto device = std::getenv("TS_DS_DEVICE");
        decoder.backend.init(model, device ? device : "CUDA0", number(budget), cache ? number(cache) : 0);
    }
    if (auto s = std::getenv("TS_DS_DRAFT")) {
        decoder.draft =
            std::make_unique<Drafter>(fs::path(argv[1]).parent_path() / "aux/drafter.bin", model, number(s));
    }
    decoder.index_enabled = tokens.size() + count > 512;
    decoder.trace         = std::getenv("TS_DS_TRACE") != nullptr;
    using clock           = std::chrono::steady_clock;
    auto         start    = clock::now();
    const char * width    = std::getenv("TS_DS_PREFILL");
    const int    chunk    = width ? number(width) : 1;
    auto         token    = tokens.back();
    for (int n = 0; n < count; ++n) {
        auto t      = clock::now();
        auto scores = n == 0        ? decoder.prompt(tokens, chunk) :
                      decoder.draft ? decoder.verify(token, count - n, forced.empty() ? nullptr : &forced[n]) :
                                      decoder.step(token, true);
        // Lock the CUDA placement after prefill. Speculative rows may warm
        // the host byte cache but must never change the target math.
        if (n == 0 && (decoder.draft || std::getenv("TS_DS_FREEZE"))) {
            decoder.backend.frozen = true;
        }
        require(scores.size() == 129280 &&
                    std::all_of(scores.begin(), scores.end(), [](float x) { return std::isfinite(x); }),
                "Invalid logits");
        token    = std::max_element(scores.begin(), scores.end()) - scores.begin();
        auto end = clock::now();
        if (!forced.empty()) {
            double sum = 0;
            for (auto v : scores) {
                sum += std::exp(double(v) - scores[token]);
            }
            std::cerr << "nll=" << std::log(sum) + scores[token] - scores[forced[n]] << " ";
        }
        std::ifstream io("/proc/self/io");
        string        key;
        uint64_t      value;
        while (io >> key >> value) {
            if (key == "read_bytes:") {
                std::cerr << "disk=" << value << " ";
            }
        }
        std::cerr << "position=" << tokens.size() + n << " top=" << token << " logit=" << scores[token]
                  << " offloaded=" << decoder.backend.hits << " requests=" << decoder.backend.requests
                  << " hits=" << decoder.backend.cache_hits << " admissions=" << decoder.backend.admissions
                  << " cache_bytes=" << decoder.backend.expert_bytes << " failed=" << decoder.backend.failed
                  << " staged=" << decoder.backend.staging_bytes << " streamed=" << decoder.backend.streamed_bytes
                  << " host_requests=" << decoder.host.requests << " host_hits=" << decoder.host.hits
                  << " host_bytes=" << decoder.host.used << " host_loads=" << decoder.host.loads
                  << " queued=" << decoder.host.queued << " replaced=" << decoder.subs.replaced
                  << " routed=" << decoder.subs.routed << " proposed=" << (decoder.draft ? decoder.draft->proposed : 0)
                  << " accepted=" << (decoder.draft ? decoder.draft->accepted : 0)
                  << " batches=" << (decoder.draft ? decoder.draft->batches : 0)
                  << " step_s=" << std::chrono::duration<double>(end - t).count()
                  << " elapsed_s=" << std::chrono::duration<double>(end - start).count() << "\n";
        std::cout << token << std::endl;
        if (!forced.empty()) {
            token = forced[n];
        } else if (token == 1) {
            break;
        }
    }
    return 0;
}
}  // namespace ds
