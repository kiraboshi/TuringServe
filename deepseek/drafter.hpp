#pragma once

// Included inside ds after attention primitives. Implements the three-block
// draft format published by LocalMaxxer v0.3.0 (see LocalMaxxer-LICENSE).
struct Drafter {
    Shard                                       file;
    const Model &                               target;
    int                                         width;
    std::unordered_map<string, Tensor>          weights;
    std::unordered_map<string, vector<uint8_t>> packed;
    Resident::Context    ctx{ ggml_init({ 1024 * ggml_tensor_overhead(), nullptr, true }), ggml_free };
    std::array<Cache, 3> memory;
    using Tap       = std::array<floats, 3>;
    size_t proposed = 0, accepted = 0, batches = 0;

    Drafter(const fs::path & path, const Model & m, int width) : file(path), target(m), width(width) {
        require(width >= 1 && width <= 5 && file.ctx && ctx && file.meta && fs::file_size(path) == 2139521024,
                "Invalid draft model or width");
        file.map(path);
        auto g = file.meta.get();
        for (int i = 0; i < gguf_get_n_tensors(g); i++) {
            string name = gguf_get_tensor_name(g, i);
            auto   t    = ggml_get_tensor(file.ctx, name.c_str());
            auto   pos  = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i);
            require(t && pos <= file.length && ggml_nbytes(t) <= file.length - pos, "Bad draft tensor");
            weights.emplace(name, Tensor{ &file, t, pos });
            if (t->type == GGML_TYPE_I8 && t->ne[1] > 1) {
                repack(name);
            }
        }
    }

    // Separate nibble and scale planes -> ggml block_q4_1. Each pair is
    // interleaved in the source, while ggml packs channels 16 apart.
    void repack(const string & key) {
        auto & w    = weights.at(key);
        int    rows = w.t->ne[1], cols = (w.t->ne[0] - 4) * 16 / 9;
        require(cols > 0 && cols % 32 == 0 && ggml_nbytes(w.t) == size_t(rows) * (cols / 2 + cols / 16 + 4),
                "Draft Q4 geometry");
        auto   t    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_1, cols, rows);
        auto & data = packed[key];
        data.resize(ggml_nbytes(t));
        auto src = w.data();
#pragma omp parallel for
        for (int r = 0; r < rows; ++r) {
            auto  s = src + rows * cols / 2 + r * (cols / 16 + 4);
            float top;
            std::memcpy(&top, s, 4);
            for (int j = 0; j < cols / 32; j++) {
                auto        q        = src + r * cols / 2 + j * 16;
                auto        dst      = data.data() + t->nb[1] * r + j * 20;
                float       scale    = top * std::exp2(-s[4 + 2 * j] / 16.f);
                ggml_fp16_t params[] = { ggml_fp32_to_fp16(scale), ggml_fp32_to_fp16(-scale * s[5 + 2 * j] / 16.f) };
                std::memcpy(dst, params, 4);
                for (int k = 0; k < 8; k++) {
                    dst[4 + 2 * k] = (q[k] & 15) | (q[k + 8] << 4);
                    dst[5 + 2 * k] = (q[k] >> 4) | (q[k + 8] & 240);
                }
            }
        }
        w.t = t;
    }

    floats mat(const string & key, const floats & x, int groups = 1) const {
        auto it = packed.find(key);
        return mv(weights.at(key), x, 0, groups, it == packed.end() ? nullptr : it->second.data());
    }

    static string prefix(int l) { return "blk." + std::to_string(l) + "."; }

    void learn(const Tap & taps, int pos) {
        floats x(D);
        for (int l = 0; l < 3; l++) {
            auto u = mat("fc." + std::to_string(l) + ".weight", taps[l]);
            require(u.size() == D, "Draft FC width");
            for (int k = 0; k < D; k++) {
                x[k] += u[k];
            }
        }
        rms(x, weights.at("enc.output_norm.weight"));
        for (int l = 0; l < 3; l++) {
            auto p  = prefix(l);
            auto kv = mat(p + "attn_kv.weight", x);
            rms(kv, weights.at(p + "attn_kv_a_norm.weight"));
            RoPE(pos, false).rotate(kv.data());
            memory[l].push(std::move(kv));
        }
    }

    floats feed(const string & p, floats x) {
        rms(x, weights.at(p + "ffn_norm.weight"));
        auto gate = mat(p + "ffn_gate_shexp.weight", x), up = mat(p + "ffn_up_shexp.weight", x);
        for (size_t j = 0; j < gate.size(); j++) {
            gate[j] *= sigmoid(gate[j]) * up[j];
        }
        auto                 y     = mat(p + "ffn_down_shexp.weight", gate);
        auto                 probs = mat(p + "ffn_gate_inp.weight", x);
        auto                 bias  = raw(weights.at(p + "exp_probs_b.bias"), 128);
        std::array<int, 128> order;
        std::iota(order.begin(), order.end(), 0);
        for (auto & v : probs) {
            v = std::sqrt(v > 20 ? v : std::log1p(std::exp(v)));
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) { return probs[a] + bias[a] > probs[b] + bias[b]; });
        for (int id : order) {
            auto it = weights.find(p + "expert." + std::to_string(id));
            if (it == weights.end()) {
                continue;
            }
            auto & w = it->second;
            size_t n = 2304 * ggml_row_size(GGML_TYPE_IQ2_XXS, D);
            require(ggml_nbytes(w.t) == 3 * n, "Bad draft expert");
            auto apply = [&](int i, const floats & a) {
                auto temp  = *w.t;
                temp.type  = GGML_TYPE_IQ2_XXS;
                temp.ne[0] = a.size();
                temp.ne[1] = i == 2 ? D : 2304;
                temp.nb[1] = ggml_row_size(temp.type, a.size());
                return mv(Tensor{ &file, &temp, w.offset + i * n }, a);
            };
            auto g = apply(0, x), u = apply(1, x);
            for (size_t j = 0; j < g.size(); j++) {
                g[j] *= sigmoid(g[j]) * u[j];
            }
            auto  z = apply(2, g);
            float a = 1.5f * probs[id] / (probs[order[0]] + probs[order[1]] + probs[order[2]] + 1e-20f);
            for (int j = 0; j < D; j++) {
                y[j] += a * z[j];
            }
            break;
        }
        return y;
    }

    vector<uint32_t> propose(uint32_t seed, int pos, int n, Offload & backend) {
        ++batches;
        vector<floats> states(n), queries(n);
        vector<Mix>    prev(n), mixes(n);
        for (int i = 0; i < n; i++) {
            auto e = target.tensors.at("token_embd.weight").row(i ? 128799 : seed);
            for (int c = 0; c < C; c++) {
                states[i].insert(states[i].end(), e.begin(), e.end());
            }
            prev[i].pre[0] = 1;
        }
        for (int l = 0; l < 3; l++) {
            auto  p    = prefix(l);
            Cache bank = memory[l];
            auto  mix  = [&](const floats & h, string name) {
                auto  u     = mat(p + name + "_fn.weight", h);
                float scale = inv_rms(h.data(), h.size());
                for (auto & v : u) {
                    v *= scale;
                }
                return sinkhorn(u, raw(weights.at(p + name + "_scale.weight"), 3),
                                raw(weights.at(p + name + "_base.weight"), 24));
            };
            for (int i = 0; i < n; i++) {
                auto x = collapse(states[i], prev[i].pre);
                rms(x, weights.at(p + "attn_norm.weight"));
                mixes[i] = mix(states[i], "hc_attn");
                auto qr  = mat(p + "attn_q_a.weight", x);
                rms(qr, weights.at(p + "attn_q_a_norm.weight"));
                auto & q = queries[i];
                q        = mat(p + "attn_q_b.weight", qr);
                auto kv  = mat(p + "attn_kv.weight", x);
                rms(kv, weights.at(p + "attn_kv_a_norm.weight"));
                RoPE rope(pos + i, false);
                rope.rotate(kv.data());
                for (int j = 0; j < H; j++) {
                    rope.rotate(q.data() + K * j);
                }
                bank.recent.push_back(std::move(kv));
            }
            for (int i = 0; i < n; i++) {
                auto o = attend(queries[i], bank, nullptr, raw(weights.at(p + "attn_sinks.weight"), H));
                RoPE rope(pos + i, false);
                for (int j = 0; j < H; j++) {
                    rope.rotate(o.data() + K * j, true);
                }
                auto y = mat(p + "attn_output_b.weight", mat(p + "attn_output_a.weight", o, 8));
                expand(states[i], y, mixes[i]);
                prev[i] = mix(states[i], "hc_ffn");
                expand(states[i], feed(p, collapse(states[i], mixes[i].pre)), prev[i]);
            }
        }
        vector<uint32_t> result;
        for (int i = 0; i < n; i++) {
            auto x = collapse(states[i], prev[i].pre);
            rms(x, weights.at("output_norm.weight"));
            floats logits;
            auto & head = target.tensors.at("output.weight");
            if (!backend.apply(head, x, logits)) {
                logits = mv(head, x);
            }
            auto e          = weights.at("markov_w1.weight").row(seed);
            auto correction = mat("markov_w2.weight", e);
            require(correction.size() == 49152, "Markov head");
            for (size_t j = 0; j < correction.size(); j++) {
                correction[j] += logits[j];
            }
            seed = std::max_element(correction.begin(), correction.end()) - correction.begin();
            result.push_back(seed);
            if (seed == 1) {
                break;
            }
        }
        proposed += result.size();
        return result;
    }
};
