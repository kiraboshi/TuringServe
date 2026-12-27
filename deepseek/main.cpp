#include "decode.hpp"
int main(int argc, char ** argv) try {
    if (argc >= 3 && std::string(argv[2]) == "--generate") {
#ifdef DS_CPU_DOT
        ggml_cpu_init();
#endif
        ds::Model model(argv[1]);
        model.validate_text();
        return ds::generate(model, argc, argv);
    }
    ds::require(argc == 2 || (argc == 3 && std::string(argv[2]) == "--smoke"),
                "Usage: turingserve-deepseek MODEL_DIRECTORY [--smoke | --generate COUNT ID ...]");
    ds::Model model(argv[1]);
    model.validate_text();
    std::cout << "deepseek41 tensors=" << model.tensors.size() << " routed_projections=120\n";
    if (argc == 3) {
        auto       ids = model.rows({ 44, 123 });
        ds::floats features;
        std::cout << "rows";
        for (auto id : ids) {
            auto v = model.tensors.at("per_layer_token_embd.weight").row(id);
            ds::norm(v);
            features.insert(features.end(), v.begin(), v.end());
            std::cout << " " << id;
        }
        std::cout << "\nengram_l2=" << ds::norm(features) << "\n";
        auto x = model.tensors.at("token_embd.weight").row(123);
        for (int layer : { 0, 20 }) {
            auto y = model.expert(layer, 0, x);
            std::cout << "layer=" << layer << " expert=0 output_l2=" << ds::norm(y) << "\n";
        }
    }
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << "\n";
    return 1;
}
