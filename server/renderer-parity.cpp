// Test-only in-process adapter. Only model metadata and vocabulary are loaded.
#include "server-context.h"
#include "llama-cpp.h"
#include "chat.h"
#include <iostream>
#include <stdexcept>

static llama_model_ptr model;

void renderer_test_setup(const llama_vocab * & vocab, server_chat_params & chat, const common_params & p) {
    vocab = llama_model_get_vocab(model.get());
    auto templates = common_chat_templates_init(model.get(), p.chat_template);
    const bool thinking = p.enable_reasoning != 0 && p.use_jinja &&
                          common_chat_templates_support_enable_thinking(templates.get());
    chat = {p.use_jinja, p.prefill_assistant, p.reasoning_format, p.default_template_kwargs,
            std::move(templates), false, false, thinking, p.sampling.reasoning_budget_tokens,
            p.sampling.reasoning_budget_message, p.media_path, p.force_pure_content_parser};
    std::cout << json{{"template", common_chat_templates_source(chat.tmpls.get())},
                      {"thinking", thinking}, {"jinja", p.use_jinja},
                      {"kwargs", p.default_template_kwargs}}.dump() << std::endl;
}

static json call(const server_http_context::handler_t & handler, const std::string & body) {
    server_http_req req{};
    req.should_stop = [] { return false; };
    req.body = body;
    auto res = handler(req);
    if (res->status != 200) {
        throw std::runtime_error(res->data);
    }
    return json::parse(res->data);
}

static bool rejects_string(const server_http_context::handler_t & handler, const std::string & body) {
    try {
        call(handler, body);
    } catch (const std::invalid_argument & e) {
        return std::string(e.what()).find("enable_thinking") != std::string::npos;
    }
    return false;
}

int main(int argc, char ** argv) try {
    if (argc != 2) {
        throw std::invalid_argument("expected local GGUF path");
    }
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    model.reset(llama_model_load_from_file(argv[1], mp));
    if (!model) {
        throw std::runtime_error("vocabulary load failed");
    }
    common_params params;
    params.use_jinja = true;
    params.enable_reasoning = 0;
    params.sleep_idle_seconds = -1;
    server_context ctx;
    server_routes routes(params, ctx);
    for (std::string line; std::getline(std::cin, line);) {
        const auto input = json::parse(line);
        const auto body = input.at("body").dump();
        if (input.value("reject", false)) {
            const bool a = rejects_string(routes.post_apply_template, body);
            const bool b = rejects_string(routes.post_chat_completions, body);
            std::cout << json{{"both_rejected", a && b}}.dump() << std::endl;
            continue;
        }
        const auto rendered = call(routes.post_apply_template, body).at("prompt").get<std::string>();
        const auto chat = call(routes.post_chat_completions, body);
        const auto tokens = call(routes.post_tokenize, json{
            {"content", rendered}, {"add_special", true}, {"parse_special", true}
        }.dump()).at("tokens");
        if (chat.at("prompt").get<std::string>() != rendered || chat.at("ids") != tokens) {
            throw std::runtime_error("rendered bytes or ordered tokens differ");
        }
        std::cout << chat.dump() << std::endl;
    }
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
