#pragma once
#include <stdexcept>
#include <string>
#include <vector>
inline bool d1_flag(const char * v) {
    if (!v || std::string(v) == "0") return false;
    if (std::string(v) == "1") return true;
    throw std::invalid_argument("D1 flags must be 0 or 1");
}
inline void d1_route(std::vector<std::string> & env, const std::string & name,
        const std::string & groups, const std::string & dev, const std::string & cpu,
        bool conf, bool tree, bool ring) {
    if (!(conf || tree || ring) || name != "qwen3-4b") return;
    if (groups != "9" || dev != "HTP0" || (cpu != "1" && cpu != "true"))
        throw std::invalid_argument("D1 requires nine-group HTP0 CPU Handoff");
    if (conf) env.emplace_back("LLAMA_D1_CHILD_CONF=1");
    if (tree) {
        env.emplace_back("LLAMA_D1_CHILD_TREE=1");
        env.emplace_back("LLAMA_NGRAM_DIAG_TREE=1");
        env.emplace_back("LLAMA_RAG_CPU_VERIFY_THREADS=2");
        env.emplace_back("LLAMA_NGRAM_NATIVE_FRAMEWORK=native");
        env.emplace_back("LLAMA_NGRAM_PREFIX_LENGTH=2");
        env.emplace_back("LLAMA_NGRAM_SIZE=8");
        env.emplace_back("LLAMA_NGRAM_TREE_MAX_BRANCHES=2");
        env.emplace_back("LLAMA_NGRAM_TREE_MAX_DRAFT=2");
        env.emplace_back("LLAMA_NGRAM_TREE_MIN_PREFIX_LENGTH=1");
        if (!conf) env.emplace_back("LLAMA_DIAG_TREE_NO_CONFLAYER=1");
    }
    if (ring) {
        env.emplace_back("LLAMA_D1_CHILD_RING=1");
        env.emplace_back("LLAMA_STREAM_CHUNK=4");
        env.emplace_back("LLAMA_STREAM_SLOTS=2");
        env.emplace_back("LLAMA_STREAM_PREFETCH=1");
        env.emplace_back("LLAMA_STREAM_LAYER_IO=1");
    }
}
