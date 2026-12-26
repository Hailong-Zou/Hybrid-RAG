#pragma once
#include <string>
#include <vector>
#include <stdexcept>
inline bool agentic_prepack_child_env(std::vector<std::string> & out,
        const std::string & name, const std::string & chunks,
        const std::string & device, const std::string & decode_cpu,
        const char * load, const char * dump) {
    const bool has_load = load && *load, has_dump = dump && *dump;
    if (!has_load && !has_dump) return false;
    if (has_load && has_dump) throw std::runtime_error("Prepack load/dump must be separate");
    if (name != "qwen3-4b") return false;
    if (chunks != "9" || device != "HTP0" || (decode_cpu != "true" && decode_cpu != "1"))
        throw std::runtime_error("Generation-only prepack requires accepted HTP0 nine-group CPU-handoff preset");
    const std::string path = has_load ? load : dump;
    if (path.empty() || path[0] != '/' || path.find("..") != std::string::npos)
        throw std::runtime_error("Invalid isolated prepack artifact path");
    out.push_back(std::string(has_load ? "LLAMA_REPACK_PREPACK_LOAD_DIR=" : "LLAMA_REPACK_PREPACK_DUMP_DIR=") + path);
    return true;
}
