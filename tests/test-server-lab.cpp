#include "server-lab.h"

#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

namespace {

template <typename F>
bool throws_any(F && fn) {
    try {
        fn();
    } catch (...) {
        return true;
    }
    return false;
}

template <typename F>
bool throws_invalid_arg(F && fn) {
    try {
        fn();
    } catch (const std::invalid_argument &) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

llama_lab_intervention_spec parse_iv(const std::string & text) {
    return server_lab_parse_interventions(json::parse(text));
}

std::vector<llama_residual_proj_spec_entry> parse_dir(const std::string & text, int32_t n_embd = 4) {
    return server_lab_parse_direction_entries(json::parse(text), n_embd);
}

} // namespace

int main() {
    // 1. Round-trip interventions JSON parsing & serialization
    const json req = json::parse(R"({
        "neurons": [
            {"layer": 3, "site": "residual_post_ffn", "op": "clamp", "indices": [1, 5], "value": 0.0, "values": [0.25, -0.5]},
            {"layer": 4, "site": "ffn_hidden",        "op": "zero",  "indices": [10]},
            {"layer": 0, "site": "attn_out",          "op": "add",   "indices": [], "value": 1.25}
        ],
        "heads": [
            {"layer": 2, "heads": [0, 3], "op": "scale", "scale": 0.5},
            {"layer": 6, "heads": [1],    "op": "zero"}
        ],
        "experts": [
            {"layer": 5, "experts": [7, 12], "op": "disable"},
            {"layer": 5, "experts": [1],     "op": "force"},
            {"layer": 5, "experts": [2],     "op": "bias", "value": -2.5}
        ]
    })");

    const auto parsed = server_lab_parse_interventions(req);
    CHECK(parsed.neurons.size() == 3);
    CHECK(parsed.neurons[0].layer == 3);
    CHECK(parsed.neurons[0].site == LLAMA_LAB_SITE_RESIDUAL_POST_FFN);
    CHECK(parsed.neurons[0].op == LLAMA_LAB_OP_CLAMP);
    CHECK(parsed.neurons[0].values.size() == 2);
    CHECK(parsed.neurons[2].indices.empty());
    CHECK(parsed.neurons[2].value == 1.25f);
    CHECK(parsed.heads.size() == 2);
    CHECK(parsed.heads[0].scale == 0.5f);
    CHECK(parsed.heads[1].scale == 0.0f);
    CHECK(parsed.experts.size() == 3);
    CHECK(parsed.experts[0].op == LLAMA_LAB_MOE_DISABLE);
    CHECK(parsed.experts[1].op == LLAMA_LAB_MOE_FORCE);
    CHECK(parsed.experts[2].op == LLAMA_LAB_MOE_BIAS);
    CHECK(parsed.experts[2].value == -2.5f);

    const json roundtrip = server_lab_interventions_to_json(parsed);
    CHECK(roundtrip["neurons"].size() == 3);
    CHECK(roundtrip["heads"].size() == 2);
    CHECK(roundtrip["experts"].size() == 3);

    const auto reparsed = server_lab_parse_interventions(roundtrip);
    CHECK(server_lab_interventions_to_json(reparsed) == roundtrip);
    CHECK(server_lab_parse_interventions(json::object()).empty());
    CHECK(throws_invalid_arg([] { server_lab_parse_interventions(json::array()); }));
    CHECK(throws_invalid_arg([] { server_lab_parse_interventions(42); }));

    // 2. Direction entries parsing (both single vector and rank-k basis)
    const auto dirs = server_lab_parse_direction_entries(json::parse(R"([
        {"layer": 1, "sublayer": "attn", "strength": 0.8,  "vectors": [1.0, 0.0, 0.0, 0.0]},
        {"layer": 2, "sublayer": "both", "strength": 1.0,  "vectors": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]},
        {"layer": 0, "sublayer": "ffn",  "strength": -1.5, "orthonormalize": false, "vectors": [[1,0,0,0],[0,1,0,0],[0,0,1,0]]}
    ])"), 4);
    CHECK(dirs.size() == 3);
    CHECK(dirs[0].rank == 1 && dirs[0].sublayer == 0 && dirs[0].strength == 0.8f);
    CHECK(dirs[1].rank == 2 && dirs[1].sublayer == 2);
    CHECK(dirs[2].rank == 3 && dirs[2].sublayer == 1 && dirs[2].strength == -1.5f && !dirs[2].orthonormalize);
    CHECK(dirs[2].basis_row_major.size() == 12);
    CHECK(server_lab_parse_direction_entries(json::array(), 4).empty());

    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();

    // Interventions validation failures
    CHECK(throws_invalid_arg([] { parse_iv(R"({"neurons":[{"layer":-1}]})"); }));
    CHECK(throws_invalid_arg([] { parse_iv(R"({"heads":[{"layer":-1}]})"); }));
    CHECK(throws_invalid_arg([] { parse_iv(R"({"experts":[{"layer":-2}]})"); }));
    CHECK(throws_invalid_arg([] { parse_iv(R"({"neurons":[{"layer":0,"indices":[0,-1]}]})"); }));
    CHECK(throws_invalid_arg([] { parse_iv(R"({"heads":[{"layer":0,"heads":[-3]}]})"); }));
    CHECK(throws_invalid_arg([] { parse_iv(R"({"experts":[{"layer":0,"experts":[-1]}]})"); }));
    CHECK(throws_invalid_arg([] { parse_iv(R"({"neurons":[{"layer":0,"indices":[0,1],"values":[0.5]}]})"); }));
    CHECK(throws_invalid_arg([] { parse_iv(R"({"neurons":[{"layer":0,"site":"bogus"}]})"); }));
    CHECK(throws_invalid_arg([] { parse_iv(R"({"neurons":[{"layer":0,"op":"explode"}]})"); }));
    CHECK(throws_invalid_arg([] { parse_iv(R"({"experts":[{"layer":0,"op":"bogus"}]})"); }));
    CHECK(throws_any([] { parse_iv(R"({"neurons":[{"site":"attn_out"}]})"); })); // missing layer (nlohmann out_of_range -> HTTP 400)
    CHECK(throws_any([] { parse_iv(R"({"neurons":[123]})"); }));
    CHECK(throws_any([] { parse_iv(R"({"heads":[{"layer":"zero"}]})"); }));

    {
        json j = json::parse(R"({"neurons":[{"layer":0,"value":0}]})");
        j["neurons"][0]["value"] = nan_f;
        CHECK(throws_invalid_arg([&] { server_lab_parse_interventions(j); }));
        j = json::parse(R"({"neurons":[{"layer":0,"indices":[0,1],"values":[1.0,0]}]})");
        j["neurons"][0]["values"][1] = inf_f;
        CHECK(throws_invalid_arg([&] { server_lab_parse_interventions(j); }));
        j = json::parse(R"({"heads":[{"layer":0,"op":"scale","scale":1.0}]})");
        j["heads"][0]["scale"] = nan_f;
        CHECK(throws_invalid_arg([&] { server_lab_parse_interventions(j); }));
        j = json::parse(R"({"experts":[{"layer":0,"op":"bias","value":0.0}]})");
        j["experts"][0]["value"] = inf_f;
        CHECK(throws_invalid_arg([&] { server_lab_parse_interventions(j); }));
    }

    // Cap boundaries: exactly 4096 rules accepted, 4097 rejected across mixed arrays
    {
        json many = {{"experts", json::array()}};
        for (int i = 0; i < 4096; ++i) {
            many["experts"].push_back({{"layer", 0}, {"op", "disable"}});
        }
        CHECK(server_lab_parse_interventions(many).experts.size() == 4096);
        many["experts"].push_back({{"layer", 0}, {"op", "disable"}});
        CHECK(throws_invalid_arg([&] { server_lab_parse_interventions(many); }));

        json mixed = {{"neurons", json::array({json{{"layer", 0}}})},
                      {"heads",   json::array()},
                      {"experts", json::array()}};
        for (int i = 0; i < 4093; ++i) mixed["heads"].push_back(json{{"layer", 0}});
        mixed["experts"].push_back(json{{"layer", 0}});
        mixed["experts"].push_back(json{{"layer", 1}}); // 1 + 4093 + 2 = 4096
        CHECK(server_lab_parse_interventions(mixed).heads.size() == 4093);
        mixed["heads"].push_back(json{{"layer", 0}}); // 4097
        CHECK(throws_invalid_arg([&] { server_lab_parse_interventions(mixed); }));
    }
    {
        json idx_rule = json::parse(R"({"neurons":[{"layer":0,"indices":[]}]})");
        for (int i = 0; i < 65536; ++i) {
            idx_rule["neurons"][0]["indices"].push_back(i);
        }
        CHECK(server_lab_parse_interventions(idx_rule).neurons[0].indices.size() == 65536);
        idx_rule["neurons"][0]["indices"].push_back(65536);
        CHECK(throws_invalid_arg([&] { server_lab_parse_interventions(idx_rule); }));
    }

    // Direction entry validation failures
    CHECK(throws_invalid_arg([] { parse_dir("{}"); }));
    CHECK(throws_invalid_arg([] { parse_dir(R"([{"layer":0,"vectors":[1.0]}])", 0); }));
    CHECK(throws_invalid_arg([] { parse_dir(R"([{"layer":-1,"vectors":[1,2,3,4]}])"); }));
    CHECK(throws_invalid_arg([] { parse_dir(R"([{"layer":0,"sublayer":"mlp","vectors":[1,2,3,4]}])"); }));
    CHECK(throws_invalid_arg([] { parse_dir(R"([{"layer":0,"vectors":[]}])"); }));
    CHECK(throws_invalid_arg([] { parse_dir(R"([{"layer":0}])"); }));
    CHECK(throws_invalid_arg([] { parse_dir(R"([{"layer":0,"vectors":[1,2,3]}])"); }));
    CHECK(throws_invalid_arg([] { parse_dir(R"([{"layer":0,"vectors":[[1,2,3,4],[1,2]]}])"); }));
    CHECK(throws_invalid_arg([] { parse_dir(R"([{"layer":0,"vectors":[[1,2,3,4],7]}])"); }));
    CHECK(throws_invalid_arg([] { parse_dir(R"([{"layer":0,"vectors":[[]]}])"); }));
    CHECK(throws_invalid_arg([] { parse_dir(R"([{"layer":0,"vectors":[[]]}])", 0); }));
    CHECK(throws_invalid_arg([nan_f] {
        json j = json::parse(R"([{"layer":0,"vectors":[1,2,3,4]}])");
        j[0]["strength"] = nan_f;
        server_lab_parse_direction_entries(j, 4);
    }));
    CHECK(throws_invalid_arg([inf_f] {
        json j = json::parse(R"([{"layer":0,"vectors":[1,2,3,4]}])");
        j[0]["vectors"][2] = inf_f;
        server_lab_parse_direction_entries(j, 4);
    }));
    {
        json big_rank = json::array();
        json entry = json::parse(R"({"layer":0,"vectors":[]})");
        for (int i = 0; i < 1025; ++i) {
            entry["vectors"].push_back({0.0f, 1.0f});
        }
        big_rank.push_back(entry);
        CHECK(throws_invalid_arg([&] { server_lab_parse_direction_entries(big_rank, 2); }));
        big_rank[0]["vectors"].erase(static_cast<size_t>(1024));
        CHECK(server_lab_parse_direction_entries(big_rank, 2)[0].rank == 1024);

        json big_entries = json::array();
        for (int i = 0; i < 1025; ++i) big_entries.push_back(json::parse(R"({"layer":0,"vectors":[1.0]})"));
        CHECK(throws_invalid_arg([&] { server_lab_parse_direction_entries(big_entries, 1); }));
    }

    // Probe config validation & clamping
    {
        const auto def_cfg = server_lab_parse_probe_config(json::object());
        CHECK(def_cfg.enabled && def_cfg.top_k_neurons == 16 && def_cfg.raw_dim_limit == 0);
        const auto clamped = server_lab_parse_probe_config(json::parse(
            R"({"top_k_neurons":9999,"logit_lens_top_k":-5,"raw_dim_limit":100000000,"layers":[0,3,31]})"));
        CHECK(clamped.top_k_neurons == 256 && clamped.logit_lens_top_k == 0);
        CHECK(clamped.raw_dim_limit == 65536 && clamped.layers.size() == 3);
        const auto neg_clamped = server_lab_parse_probe_config(json::parse(R"({"raw_dim_limit":-10,"top_k_neurons":-1})"));
        CHECK(neg_clamped.raw_dim_limit == 0 && neg_clamped.top_k_neurons == 0);
        CHECK(throws_invalid_arg([] { server_lab_parse_probe_config(json::parse(R"({"layers":[0,-1]})")); }));
        json many_layers = json::parse(R"({"layers":[]})");
        for (int i = 0; i < 4097; ++i) many_layers["layers"].push_back(i);
        CHECK(throws_invalid_arg([&] { server_lab_parse_probe_config(many_layers); }));
    }

    // 3. Degeneracy loop watchdog (including boundary/small inputs and extreme thresholds)
    CHECK(!server_lab_detect_degeneracy_loop({}));
    CHECK(!server_lab_detect_degeneracy_loop({ 42 }));
    CHECK(!server_lab_detect_degeneracy_loop({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }));
    CHECK( server_lab_detect_degeneracy_loop({ 1, 2, 99, 99, 99, 99, 99, 99, 99, 99 }));
    CHECK( server_lab_detect_degeneracy_loop({ 5, 10, 20, 30, 10, 20, 30, 10, 20, 30, 10, 20, 30, 10, 20, 30 }));
    CHECK(!server_lab_detect_degeneracy_loop({ 10, 20, 30, 10, 20, 30, 10, 20, 31 }));
    CHECK( server_lab_detect_degeneracy_loop({ 7, 7 }, 2, 5));
    CHECK(!server_lab_detect_degeneracy_loop({ 7, 7, 7 }, 4, 5));
    CHECK( server_lab_detect_degeneracy_loop({ 7, 7, 7, 7 }, 4, 5));
    CHECK(!server_lab_detect_degeneracy_loop({ 7, 7, 7 }, 0, 0));
    CHECK(!server_lab_detect_degeneracy_loop({ 7, 7, 7 }, -3, -1));
    CHECK(!server_lab_detect_degeneracy_loop({ 1, 2, 1, 2, 1, 2 }, 1, 2147483647));
    CHECK( server_lab_detect_degeneracy_loop({ 1, 2, 1, 2, 1, 2, 1, 2 }, 1, 4));

    server_lab_op op_out = SERVER_LAB_OP_INFO;
    CHECK(server_lab_op_from_name("sweep", op_out) && op_out == SERVER_LAB_OP_SWEEP);
    CHECK(server_lab_op_from_name("reset", op_out) && op_out == SERVER_LAB_OP_RESET);
    CHECK(!server_lab_op_from_name("bogus", op_out));

    std::printf("test-server-lab: ALL PASSED\n");
    return 0;
}
