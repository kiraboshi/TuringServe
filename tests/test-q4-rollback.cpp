// Model-backed rollback check. Run manually with the Qwen4 GGUF and
// LLAMA_QWEN4_RS set. See Qwen4-rollback.md for the CUDA placement.
#include "llama.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using tokens = std::vector<llama_token>;
using logits = std::vector<float>;

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "Usage: %s <gguf> <logit file>\n", argv[0]);
        return 2;
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    llama_model_tensor_buft_override placement[] = {
        { R"(token_embd\.weight)", ggml_backend_cpu_buffer_type() },
        { R"(^blk\.[0-9]+\.ffn_(up|down|gate|gate_up)_exps\.weight$)", ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr }
    };
    mp.tensor_buft_overrides = placement;
    mp.n_gpu_layers = 999;
    mp.use_extra_bufts = false;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { return 2; }
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = 6;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx || !llama_n_rs_seq(ctx) || llama_n_rs_seq(ctx) > 7) { return 2; }
    auto mem = llama_get_memory(ctx);
    const auto * vocab = llama_model_get_vocab(model);
    const int n = llama_vocab_n_tokens(vocab);
    const int width = int(llama_n_rs_seq(ctx)) + 1;
    const char text[] = "We watched the ship leave the bay at sunset. Before long, a cloud of mist rose above the water.";
    tokens prompt(128);
    const int size = llama_tokenize(vocab, text, sizeof(text)-1, prompt.data(), 128, true, false);
    if (size < width + 10) { return 2; }
    prompt.resize(size);
    auto decode = [&](int pos, int count) {
        llama_batch b = llama_batch_get_one(prompt.data() + pos, count);
        std::vector<int8_t> flags(count, 1);
        b.logits = flags.data();
        if (llama_decode(ctx, b) != 0) { std::abort(); }
    };
    auto read = [&]() {
        auto * p = llama_get_logits_ith(ctx, -1);
        return logits(p, p + n);
    };
    FILE * f = std::fopen(argv[2], "wb");
    if (!f) { return 2; }
    int fails = 0;
    for (int reject = 0; reject < width; ++reject) {
        const int start = size - width - 2;
        const int retained = width - reject;
        auto replay = [&](bool rollback) {
            llama_memory_clear(mem, true);
            decode(0, start);
            if (rollback) {
                decode(start, width);
                if (reject && !llama_memory_seq_rm(mem, 0, start + retained, -1)) { std::abort(); }
            } else {
                for (int i = 0; i < retained; ++i) { decode(start + i, 1); }
            }
            std::vector<logits> result;
            for (int i = 0; i < 2; ++i) {
                decode(size - 2 + i, 1);
                result.push_back(read());
            }
            return result;
        };
        auto actual = replay(true);
        // Changing only rejected inputs must not affect subsequent logits.
        // Use the same graph width to isolate suffix contamination from
        // the numerical differences between serial and batched kernels.
        if (reject > 0) {
            auto original = prompt;
            for (int i = 0; i < reject; ++i) {
                prompt[start + retained + i] = prompt[i];
            }
            auto alternate = replay(true);
            prompt = original;
            std::printf("width=%d reject=%d independent=%d\n", width, reject, int(actual == alternate));
            fails += actual != alternate;
        }
        auto ref = replay(false);
        for (int i = 0; i < 2; ++i) {
            auto & a = actual[i];
            auto & b = ref[i];
            double sum = 0, peak = 0;
            for (int j = 0; j < n; ++j) {
                double d = std::abs(double(a[j]) - b[j]);
                if (!std::isfinite(d)) { return 1; }
                sum += d*d;
                peak = std::max(d, peak);
            }
            auto best = [](const logits & v) { return std::max_element(v.begin(), v.end()) - v.begin(); };
            std::printf("width=%d reject=%d step=%d top=%td serial=%td rms=%.8g max=%.8g\n",
                width, reject, i, best(a), best(b), std::sqrt(sum/n), peak);
            fails += best(a) != best(b);
            if (std::fwrite(a.data(), sizeof(float), n, f) != size_t(n)) { return 2; }
        }
    }
    std::fclose(f);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return fails != 0;
}
