#include "../ggml/src/ggml-q4-overlap.h"
#include "../ggml/src/ggml-q4-pools.h"
#include "../ggml/src/ggml-q4-resident.h"
#include "../ggml/src/ggml-q4-standin.h"
#include "../tools/server/server-decode-pacer.h"
#include <cstdio>

#define CHECK(test) do { if (!(test)) { fprintf(stderr, "failed line %d\n", __LINE__); return 1; } } while (0)

int main() {
    {
        constexpr size_t budget = 3000ULL << 20;
        q4_pools::pool pools[3]{};
        CHECK(q4_pools::layout(pools, 0, 560560, true, 8) == 0);
        CHECK(q4_pools::layout(pools, budget, 560560, false, 0) == 5611);
        CHECK(q4_pools::layout(pools, budget, 560560, true, 8) == 7275);
        size_t last = 0;
        int index = 0;
        for (auto & pool : pools) {
            CHECK(pool.offset == last && pool.first == index && pool.head == index);
            CHECK(pool.tail + 1 + 8 == index + pool.count);
            CHECK(pool.stride % 4096 == 0 && pool.offset % 4096 == 0);
            last += pool.stride * pool.count;
            index += pool.count;
        }
        CHECK(last <= budget);
        q4_pools::history hist;
        hist.step = 1;
        CHECK(!hist.touch(255, 48));
        hist.step = 49;
        CHECK(hist.touch(255, 48));
        CHECK(!hist.touch(0, 48));
        hist.step = 98;
        CHECK(!hist.touch(255, 48));
    }
    {
        using q4_overlap::eligible;
        CHECK(eligible(1, 8, 256, 64, 1, 8));
        CHECK(eligible(1, 8, 256, 64, 8, 8));
        CHECK(!eligible(2, 8, 256, 64, 1, 8));
        CHECK(!eligible(1, 8, 256, 32, 1, 8));
        CHECK(!eligible(1, 8, 256, 64, 4, 8));
        CHECK(!eligible(1, 7, 256, 64, 1, 7));
        for (unsigned mask = 0; mask < 256; ++mask) {
            int32_t slots[8];
            int expected = 8;
            for (int i = 7; i >= 0; --i) {
                slots[i] = (mask & (1u << i)) ? i : -1;
                if (slots[i] < 0) { expected = i; }
            }
            CHECK(q4_overlap::resident_prefix(slots) == expected);
        }
    }
    using namespace q4_standin;
    CHECK(server_decode_pacer::pause_us(90000, 92000) == 0);
    CHECK(server_decode_pacer::pause_us(95000, 92000) == 6000);
    CHECK(server_decode_pacer::pause_us(120000, 92000) == 20000);
    {
        float p[256] = { .32f, .20f, .17f, .11f, .09f, .06f, .03f, .02f, .019f, .016f };
        int routes[] = { 7, 2, 4, 6, 0, 5, 3, 1 };
        auto hit = [](int id) { return id >= 8; };
        CHECK(!q4_resident::prefer(p, routes, 0, 7, hit).count);
        CHECK(!q4_resident::prefer(p, routes, .2f, 5, [](int) { return false; }).count);
        CHECK(!q4_resident::prefer(p, routes, .2f, 5, [](int) { return true; }).count);
        auto result = q4_resident::prefer(p, routes, .2f, 7, hit);
        CHECK(result.count == 1 && routes[0] == 8 && routes[3] == 6 && routes[4] == 0);
        routes[0] = 7;
        result = q4_resident::prefer(p, routes, .2f, 5, hit);
        CHECK(result.count == 2 && result.mass <= .05f && routes[0] == 8 && routes[3] == 9);
        CHECK(routes[5] == 5);
        routes[0] = routes[3];
        CHECK(!q4_resident::prefer(p, routes, .2f, 5, hit).count);
    }
    layer l;
    settings cfg;
    cfg.mass = 0.13f;
    cfg.error = 0.95f;
    cfg.limit = 2;
    counters stats;
    int32_t ids[K] = { 90, 21, 15, 4, 11, 69, 150, 151 };
    float w[K] = { .25f, .06f, .20f, .07f, .17f, .09f, .08f, .08f };
    bool mask[K]{};
    for (int id : ids) { l.models[id].residual = .5f; }
    CHECK(q4_standin::select(l, cfg, w, ids, mask, stats) == 0);
    l.rank = 4;
    cfg.limit = 0;
    CHECK(q4_standin::select(l, cfg, w, ids, mask, stats) == 0);
    cfg.limit = 2;
    CHECK(q4_standin::select(l, cfg, w, ids, mask, stats) == 2);
    CHECK(mask[1] && mask[3] && !mask[0] && !mask[2]);
    CHECK(std::abs(stats.mass - .13) < 1e-5);
    l.models[ids[1]].residual = 1;
    bool filtered[K]{};
    CHECK(q4_standin::select(l, cfg, w, ids, filtered, stats) == 1);
    CHECK(filtered[3] && !filtered[1]);
    ggml_tensor tensors[4]{};
    ggml_tensor * nodes[] = {tensors, tensors+1, tensors+2, tensors+3};
    std::vector<float> data(D*K);
    request req;
    req.state = &l;
    req.nodes = nodes;
    req.down = nodes[3];
    req.down->data = data.data();
    req.route_copy.ne[0] = 6;
    std::fill_n(req.x, D, 0.0f);
    req.x[0] = 2;
    int exact = 0;
    for (int i = 0; i < K; ++i) {
        req.ids[i] = ids[i];
        req.replace[i] = mask[i];
        if (!mask[i]) {
            std::fill_n(data.data() + exact++*D, D, float(i));
        } else {
            auto & v = l.models[ids[i]].values;
            v.resize(9*D);
            std::fill_n(v.begin(), D, float(i));
            v[D] = 3;
            v[5*D] = 1;
        }
    }
    req.restore(true);
    for (int i = 0; i < K; ++i) {
        CHECK(data[i*D] == i + (mask[i] ? 6 : 0));
        CHECK(data[i*D+D-1] == i);
    }
    return 0;
}
