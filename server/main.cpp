// TuringServe desktop entry point. Uses the llama.cpp HTTP routes from MobiInfer.
#include "arg.h"
#include "common.h"
#include "server-context.h"
#include "server-http.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <thread>

namespace {
std::atomic<bool> stopping{false};
static_assert(std::atomic<bool>::is_always_lock_free);
void request_stop(int) { stopping.store(true, std::memory_order_relaxed); }

int serve(common_params & params) {
    server_context context;
    if (!context.load_model(params)) {
        std::fputs("Could not load the model. Check the GGUF path and available VRAM.\n", stderr);
        return 1;
    }

    server_routes routes(params, context);
    routes.update_meta(context);
    server_http_context http;
    if (!http.init(params, /*loopback_only=*/true)) {
        return 1;
    }
    http.get("/health", routes.get_health);
    http.get("/v1/models", routes.get_models);
    http.post("/v1/chat/completions", routes.post_chat_completions);
    http.post("/v1/completions", routes.post_completions_oai);
    http.post("/v1/responses", routes.post_responses_oai);
    http.post("/tokenize", routes.post_tokenize);
    http.post("/detokenize", routes.post_detokenize);
    if (params.endpoint_metrics) {
        http.get("/metrics", routes.get_metrics);
    }

    std::signal(SIGINT, request_stop);
    std::signal(SIGTERM, request_stop);
    http.is_ready.store(true);
    if (!http.start()) {
        return 1;
    }
    std::fprintf(stderr, "TuringServe listening at %s\n", http.listening_address.c_str());
    std::thread inference([&context] { context.start_loop(); });
    while (!stopping.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    http.stop();
    context.terminate();
    inference.join();
    http.thread.join();
    return 0;
}
}

int main(int argc, char ** argv) {
    common_init();
    common_params params;
    params.port = 1235;
    params.n_ctx = 4096;
    params.n_parallel = 1;
    params.n_gpu_layers = -2; // common_params' "all" sentinel before argument parsing
    params.fit_params = false;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.use_jinja = true;
    params.n_threads_http = 4;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }
    if (params.hostname != "127.0.0.1" && params.hostname != "localhost") {
        std::fputs("TuringServe only accepts loopback addresses.\n", stderr);
        return 1;
    }
    if (params.model.path.empty()) {
        std::fputs("Usage: turing-serve -m model.gguf [--port 1235] [-c 4096]\n", stderr);
        return 1;
    }
    params.ui = false;
    if (params.n_parallel < 1) {
        params.n_parallel = 1;
    }
    llama_backend_init();
    llama_numa_init(params.numa);
    const int status = serve(params);
    llama_backend_free();
    return status;
}
