#pragma once
#include "server-agentic-core.h"
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>

inline std::string agentic_generation_prompt_format(const agentic_rag::json & body) {
    const std::string format = body.value("generation_prompt_format", std::string("qwen3_chatml"));
    if (format != "qwen3_chatml" && format != "legacy_plain") {
        throw std::invalid_argument("Unknown Agentic generation_prompt_format");
    }
    return format;
}

// This selects messages, not a second copy of Qwen's Jinja template. The actual
// Generator instance expands its own GGUF template via the existing API.
inline agentic_rag::json prepare_agentic_generation_prompt(
        const std::function<agentic_rag::json(const std::string &, const std::string &,
                                             const agentic_rag::json &)> & call,
        const std::string & model, const std::string & format, const std::string & plain,
        const std::string & query, const std::vector<std::string> & chunks) {
    using json = agentic_rag::json;
    if (format != "qwen3_chatml" && format != "legacy_plain") {
        throw std::invalid_argument("Unknown Agentic generation_prompt_format");
    }
    std::string prompt = plain;
    json messages = nullptr;
    if (format == "qwen3_chatml") {
        const std::string system = "You are a concise and faithful QA assistant. Use only the provided context.";
        std::string user = "Question: " + query + "\nContext:\n";
        for (const auto & chunk : chunks) user += "- " + chunk + "\n";
        messages = json::array({{{"role", "system"}, {"content", system}},
                                {{"role", "user"}, {"content", user}}});
        const json formatted = call(model, "/apply-template", {
            {"messages", messages}, {"add_generation_prompt", true},
            {"chat_template_kwargs", {{"enable_thinking", false}}}
        });
        if (!formatted.contains("prompt") || !formatted.at("prompt").is_string()) {
            throw std::runtime_error("Generator template returned no string prompt");
        }
        prompt = formatted.at("prompt").get<std::string>();
        const std::string marker = "<|im_start|>assistant\n";
        const std::string suffix = marker + "<think>\n\n</think>\n\n";
        const auto first = prompt.find(marker);
        if (prompt.find("<|im_start|>system\n") != 0 || first == std::string::npos ||
            prompt.find(marker, first + marker.size()) != std::string::npos ||
            prompt.size() < suffix.size() || prompt.compare(prompt.size()-suffix.size(), suffix.size(), suffix) != 0) {
            throw std::runtime_error("Generator did not expand one non-thinking Qwen3 assistant prefix");
        }
    }
    const json response = call(model, "/tokenize", {
        {"content", prompt}, {"add_special", true}, {"parse_special", true}
    });
    if (!response.contains("tokens") || !response.at("tokens").is_array() || response.at("tokens").empty()) {
        throw std::runtime_error("Generator tokenizer returned no token IDs");
    }
    uint64_t prompt_hash = 14695981039346656037ULL, token_hash = prompt_hash;
    for (const unsigned char byte : prompt) { prompt_hash ^= byte; prompt_hash *= 1099511628211ULL; }
    for (const auto & token : response.at("tokens")) {
        if (!token.is_number_integer()) throw std::runtime_error("Non-integer Generator token ID");
        const auto id = token.get<int64_t>();
        if (id < 0 || id > std::numeric_limits<int32_t>::max()) throw std::runtime_error("Invalid Generator token ID");
        for (unsigned shift = 0; shift < 32; shift += 8) {
            token_hash ^= static_cast<uint8_t>(static_cast<uint32_t>(id) >> shift);
            token_hash *= 1099511628211ULL;
        }
    }
    return {{"format", format}, {"template_source", format == "qwen3_chatml" ? "generator_GGUF_via_apply-template" : "legacy_plain"},
            {"enable_thinking", format == "qwen3_chatml" ? json(false) : json(nullptr)},
            {"template_calls", format == "qwen3_chatml" ? 1 : 0}, {"messages", messages},
            {"prompt", prompt}, {"prompt_fnv1a64", prompt_hash},
            {"token_ids_fnv1a64_le_i32", token_hash}, {"token_ids", response.at("tokens")},
            {"input_tokens", response.at("tokens").size()}};
}
