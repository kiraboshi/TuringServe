#include "decode.hpp"

using namespace ds;

void near(float a, float b, float tolerance = 1e-5f) {
    require(std::abs(a - b) < tolerance, "expected " + std::to_string(b) + ", got " + std::to_string(a));
}

int main(int argc, char ** argv) try {
    if (argc == 3 && string(argv[2]) == "--block0") {
#ifdef DS_CPU_DOT
        ggml_cpu_init();
#endif
        Model m(argv[1]);
        m.validate_text();
        Decoder decoder(m);
        auto    input = m.tensors.at("token_embd.weight").row(0);
        floats  h;
        for (int i = 0; i < C; ++i) {
            h.insert(h.end(), input.begin(), input.end());
        }
        auto a = decoder.mix(h, "hc_attn");
        expand(h, decoder.attention(input, 0), a);
        auto f = decoder.mix(h, "hc_ffn");
        expand(h, decoder.moe(collapse(h, a.pre)), f);
        std::cout.write(reinterpret_cast<const char *>(h.data()), h.size() * sizeof(float));
        return 0;
    }
    {
        Standins sub;
        sub.data.resize(Standins::bytes);
        auto scale = [&](int i, float v) {
            std::memcpy(sub.data.data() + 4 * i, &v, 4);
        };
        scale(0, 0.5f);
        scale(1, 2);
        scale(5, 0.25f);
        scale(9, -1);
        sub.data[64]         = 4;
        sub.data[64 + D]     = 3;
        sub.data[64 + 5 * D] = -2;
        floats x(D, 1), y(D, 1);
        sub.add(0, 0.5f, x, y);
        near(y[0], 0.75f);
        near(y[1], 1);
    }
    // A bias changes selection but must never scale the weight itself.
    floats scores(384, 0), bias(384, 0);
    bias[383] = 3;
    auto r    = route(scores, bias.data());
    require(r[0].first == 383 && r[5].first == 4, "route order");
    for (auto [id, value] : r) {
        near(value, 0.25f);
    }
    scores[77] = 1000;
    scores[80] = -1000;
    r          = route(scores, bias.data());
    require(r[0].first == 77, "stable softplus");
    float sum = 0;
    for (auto p : r) {
        sum += p.second;
    }
    near(sum, 1.5f);

    floats scales(3, 1), base(24, 0), logits(24, 0);
    auto   mix = sinkhorn(logits, scales.data(), base.data());
    near(mix.pre[0], 0.500001f);
    near(mix.post[0], 1.f);
    for (auto & row : mix.comb) {
        for (float v : row) {
            near(v, 0.25f);
        }
    }
    for (int i = 0; i < 24; ++i) {
        logits[i] = std::sin(float(i)) * 1.4f;
    }
    mix = sinkhorn(logits, scales.data(), base.data());
    for (int i = 0; i < C; ++i) {
        float row = 0, col = 0;
        for (int j = 0; j < C; ++j) {
            row += mix.comb[i][j];
            col += mix.comb[j][i];
        }
        near(row, 1.f);
        near(col, 1.f);
    }
    floats h(C * D, 0);
    h[2 * D] = 1;
    expand(h, floats(D, 0), mix);
    for (int c = 0; c < C; ++c) {
        near(h[c * D], mix.comb[2][c]);
    }
    for (bool compressed : { false, true }) {
        RoPE   rope(371, compressed);
        floats x(K, 1);
        rope.rotate(x.data());
        near(x[K - 65], 1);
        near(x[K - 64], std::cos(371.f) - std::sin(371.f));
        rope.rotate(x.data(), true);
        for (float v : x) {
            near(v, 1);
        }
    }
    Cache a, b;
    a.push(floats(K, 3));
    b.compressed.push_back(floats(K, 6));
    floats q(H * K, 0), sink(H, 0);
    near(attend(q, a, nullptr, sink.data())[0], 1.5f);
    near(attend(q, a, &b, sink.data())[0], 3.f);
    b.compressed.push_back(floats(K, 1000));
    near(attend(q, a, &b, sink.data(), 1)[0], 3.f);
    near(attend(q, a, &b, sink.data(), 0)[0], 1.5f);
    for (int i = 0; i < W; ++i) {
        a.push(floats(K, i));
    }
    require(a.recent.size() == W && a.recent.front()[0] == 0 && a.recent.back()[0] == 127, "window eviction");
    vector<floats> keys(515, floats(128));
    for (int i = 0; i < 515; ++i) {
        keys[i][0] = float(i - 2);
    }
    floats queries(4096), weights(32);
    queries[0]    = 1;
    weights[0]    = 1;
    auto selected = select_rows(keys, queries, weights);
    require(selected.size() == 512 && selected[0] == 3 && selected.back() == 514, "top-512 selection");
    weights[0] = -1;
    selected   = select_rows(keys, queries, weights);
    require(selected[0] == 0 && selected.back() == 511, "negative index head");
    Cache shared, empty;
    shared.compressed.assign(515, floats(K, 1));
    shared.compressed.back().assign(K, 1e6f);
    shared.selected = selected;
    near(attend(q, empty, &shared, sink.data())[0], 512.f / 513.f);
    if (argc == 2) {
#ifdef DS_CPU_DOT
        ggml_cpu_init();
#endif
        Model   m(argv[1]);
        Decoder d(m);
        auto    x    = m.tensors.at("token_embd.weight").row(123);
        d.host.limit = 10 << 20;
        d.host.readers.start(2);
        HostTier::Matrices w = { &d.weight("ffn_gate_exps.weight"), &d.weight("ffn_up_exps.weight"),
                                 &d.weight("ffn_down_exps.weight") };
        for (int i = 0; i < 4; i++) {
            auto req = d.host.schedule(0, 0, w);
            if (req.done.valid()) {
                req.done.get();
            }
            require(bool(req.block) == (i >= 2), "Host admission");
            if (req.block) {
                require(d.expert(x, 0, 1, req.block->data.data()) == d.expert(x, 0, 1), "Host packed output");
            }
        }
        require(d.host.hits == 1 && d.host.loads == 1 && d.host.queued == 3 && d.host.used <= d.host.limit,
                "Host counters");
        if (std::getenv("TS_DS_TEST_DRAFT")) {
            Drafter draft(fs::path(argv[1]).parent_path() / "aux/drafter.bin", m, 2);
            draft.learn({ x, x, x }, 0);
            auto candidates = draft.propose(671, 1, 2, d.backend);
            require(!candidates.empty() && candidates.size() <= 2, "Draft block");
            std::cout << "draft candidate=" << candidates[0] << "\n";
        }
        auto device = std::getenv("TS_DS_TEST_DEVICE");
        if (device) {
            auto dev = ggml_backend_dev_by_name(device);
            require(dev, "Missing test device");
            d.backend.engine.reset(ggml_backend_dev_init(dev, nullptr));
            require(bool(d.backend.engine), "Cannot initialize backend");
            d.backend.expert_limit = 10 << 20;
        }
        for (int l : { 0, 20 }) {
            auto ref    = m.expert(l, 0, x);
            d.layer     = l;
            auto actual = d.expert(x, 0, 1);
            if (device) {
                for (int j = 0; j < (l ? 5 : 3); j++) {
                    auto cached = d.expert(x, 0, 1);
                    for (int k = 0; k < D; ++k) {
                        cached[k] -= actual[k];
                    }
                    require(std::sqrt(dot(cached.data(), cached.data(), D)) / norm(actual) < 0.05, "Cache output");
                }
                require(d.backend.experts.size() == 1 && d.backend.experts.count(l * 384) &&
                            d.backend.expert_bytes <= d.backend.expert_limit,
                        "Cache eviction");
            }
            for (int i = 0; i < D; ++i) {
                actual[i] -= ref[i];
            }
            double error = std::sqrt(dot(actual.data(), actual.data(), D)) / norm(ref);
            std::cout << "layer=" << l << " relative_l2=" << error << "\n";
            require(error < 0.05, "packed activation error");
        }
    }
    std::cout << "decode checks passed\n";
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << "\n";
    return 1;
}
