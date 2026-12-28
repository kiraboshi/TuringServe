// TuringServe desktop entry point. Uses the llama.cpp HTTP routes from MobiInfer.
#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "server-context.h"
#include "server-http.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__linux__)
#include <fstream>
#endif

namespace {
std::atomic<bool> stopping{false};
static_assert(std::atomic<bool>::is_always_lock_free);
void request_stop(int) { stopping.store(true, std::memory_order_relaxed); }

std::string find_webui_dir(const char * argv0) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::vector<fs::path> candidates;
    if (argv0 && argv0[0] != '\0') {
        fs::path exe_dir = fs::weakly_canonical(fs::path(argv0), ec).parent_path();
        if (!exe_dir.empty()) {
            candidates.push_back(exe_dir / "webui");
        }
    }
    candidates.push_back(fs::current_path(ec) / "webui");
    if (argv0 && argv0[0] != '\0') {
        fs::path exe_dir = fs::weakly_canonical(fs::path(argv0), ec).parent_path();
        if (!exe_dir.empty()) {
            candidates.push_back(exe_dir / ".." / ".." / "webui");
        }
    }
    for (const auto & dir : candidates) {
        if (fs::is_regular_file(dir / "index.html", ec)) {
            return fs::weakly_canonical(dir, ec).string();
        }
    }
    return {};
}

nlohmann::json query_system_telemetry(const common_params & params, bool enable_lab) {
    using json = nlohmann::json;

    json gpu = {
        {"available", false},
        {"name", ""},
        {"description", ""},
        {"free_bytes", 0},
        {"total_bytes", 0},
        {"used_bytes", 0},
    };
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (dev != nullptr) {
        size_t free_b = 0;
        size_t total_b = 0;
        ggml_backend_dev_memory(dev, &free_b, &total_b);
        gpu["available"]   = true;
        gpu["name"]        = ggml_backend_dev_name(dev) ? ggml_backend_dev_name(dev) : "";
        gpu["description"] = ggml_backend_dev_description(dev) ? ggml_backend_dev_description(dev) : "";
        gpu["free_bytes"]  = free_b;
        gpu["total_bytes"] = total_b;
        gpu["used_bytes"]  = total_b >= free_b ? (total_b - free_b) : 0;
    }

    json ram = {
        {"available", false},
        {"avail_bytes", 0},
        {"total_bytes", 0},
        {"used_bytes", 0},
        {"load_pct", 0},
    };
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        ram["available"]   = true;
        ram["avail_bytes"] = static_cast<uint64_t>(ms.ullAvailPhys);
        ram["total_bytes"] = static_cast<uint64_t>(ms.ullTotalPhys);
        ram["used_bytes"]  = static_cast<uint64_t>(ms.ullTotalPhys >= ms.ullAvailPhys ? ms.ullTotalPhys - ms.ullAvailPhys : 0);
        ram["load_pct"]    = static_cast<uint32_t>(ms.dwMemoryLoad);
    }
#elif defined(__linux__)
    // MemAvailable includes reclaimable page cache, important for mmap'd GGUFs.
    std::ifstream meminfo("/proc/meminfo");
    std::string key, unit;
    uint64_t kib, total = 0, available = 0;
    bool have_available = false;
    while (meminfo >> key >> kib >> unit && unit == "kB") {
        if (key == "MemTotal:") {
            total = kib * 1024;
        } else if (key == "MemAvailable:") {
            available = kib * 1024;
            have_available = true;
        }
        if (total && have_available) {
            break;
        }
    }
    if (total && have_available && available <= total) {
        ram["available"]   = true;
        ram["avail_bytes"] = available;
        ram["total_bytes"] = total;
        ram["used_bytes"]  = total - available;
        ram["load_pct"]    = (total - available) * 100 / total;
    }
#endif

    namespace fs = std::filesystem;
    std::string model_file = fs::path(params.model.path).filename().string();
    std::string alias = params.model_alias.empty() ? model_file : *params.model_alias.begin();
    bool spec_enabled = false;
    for (const auto t : params.speculative.types) {
        if (t != COMMON_SPECULATIVE_TYPE_NONE) {
            spec_enabled = true;
            break;
        }
    }

    return json {
        {"gpu", gpu},
        {"ram", ram},
        {"config", {
            {"alias", alias},
            {"model_file", model_file},
            {"n_ctx", params.n_ctx},
            {"n_batch", params.n_batch},
            {"n_ubatch", params.n_ubatch},
            {"n_threads", params.cpuparams.n_threads},
            {"n_threads_batch", params.cpuparams_batch.n_threads},
            {"n_parallel", params.n_parallel},
            {"flash_attn", params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED},
            {"op_offload", !params.no_op_offload},
            {"spec_enabled", spec_enabled},
            {"ui_enabled", params.ui && !params.public_path.empty()},
            {"lab_enabled", enable_lab},
        }},
    };
}

int serve(common_params & params, bool enable_lab) {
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
    http.get("/props", routes.get_props);
    http.get("/slots", routes.get_slots);
    http.get("/v1/models", routes.get_models);
    http.post("/v1/chat/completions", routes.post_chat_completions);
    http.post("/v1/completions", routes.post_completions_oai);
    http.post("/v1/responses", routes.post_responses_oai);
#ifdef TURING_TEST_TEMPLATE_ROUTE
    http.post("/apply-template", routes.post_apply_template);
#endif
    http.post("/tokenize", routes.post_tokenize);
    http.post("/detokenize", routes.post_detokenize);

    // Neuron Laboratory & live ablation research API
    if (enable_lab) {
        http.get ("/v1/lab/info",          routes.get_lab_info);
        http.get ("/v1/lab/state",         routes.get_lab_state);
        http.post("/v1/lab/interventions", routes.post_lab_interventions);
        http.post("/v1/lab/directions",    routes.post_lab_directions);
        http.post("/v1/lab/probe",         routes.post_lab_probe);
        http.post("/v1/lab/compare",       routes.post_lab_compare);
        http.post("/v1/lab/sweep",         routes.post_lab_sweep);
        http.post("/v1/lab/reset",         routes.post_lab_reset);
    }

    if (params.endpoint_metrics) {
        http.get("/metrics", routes.get_metrics);
    }
    http.get("/api/system", [&params, enable_lab](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        res->data = query_system_telemetry(params, enable_lab).dump();
        return res;
    });

    std::signal(SIGINT, request_stop);
    std::signal(SIGTERM, request_stop);
    http.is_ready.store(true);
    if (!http.start()) {
        return 1;
    }
    std::fprintf(stderr, "TuringServe listening at %s (lab API %s, authentication %s)\n",
                 http.listening_address.c_str(),
                 enable_lab ? "enabled" : "disabled",
                 params.api_keys.empty() ? "disabled" : "enabled");
    if (params.ui && !params.public_path.empty()) {
        std::fprintf(stderr, "TuringServe Web UI at %s/ (serving %s)\n",
                     http.listening_address.c_str(), params.public_path.c_str());
    }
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
    params.ui = true;

    bool enable_lab = true;
    std::vector<char *> argv_filtered;
    argv_filtered.reserve((size_t) argc + 1);
    for (int i = 0; i < argc; ++i) {
        if (i > 0 && std::strcmp(argv[i], "--no-lab") == 0) {
            enable_lab = false;
            continue;
        }
        argv_filtered.push_back(argv[i]);
    }
    const int argc_filtered = static_cast<int>(argv_filtered.size());
    argv_filtered.push_back(nullptr);

    if (!common_params_parse(argc_filtered, argv_filtered.data(), params, LLAMA_EXAMPLE_SERVER)) {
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
    if (params.ui && params.public_path.empty()) {
        params.public_path = find_webui_dir(argc > 0 ? argv[0] : nullptr);
        if (params.public_path.empty()) {
            params.ui = false;
        }
    }
    if (params.n_parallel < 1) {
        params.n_parallel = 1;
    }
    llama_backend_init();
    llama_numa_init(params.numa);
    const int status = serve(params, enable_lab);
    llama_backend_free();
    return status;
}
