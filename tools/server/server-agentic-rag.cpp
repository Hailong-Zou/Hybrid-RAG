#include "server-agentic-rag.h"
#include "server-agentic-workflow.h"
#include "server-agentic-generation-prompt.h"
#include "server-models.h"
#include "server-agentic-residency.h"
#include <fstream>
#include <sstream>
#include "server-rag-executors.h"

#include <cstdlib>
#include <cstdio>
#include <mutex>
#include <stdexcept>

namespace {
std::string env(const char * key) {
    const char * p = std::getenv(key);
    return p ? p : "";
}
bool enabled(const char * key) { return env(key) == "1" || env(key) == "true"; }

std::string option(const server_model_meta & model, const char * key) {
    std::string value;
    model.preset.get_option(key, value);
    return value;
}

agentic_residency::memory residency_memory() {
    std::ifstream f("/proc/meminfo");
    agentic_residency::memory m;
    std::string line;
    bool available = false, swap = false;
    while (std::getline(f, line)) {
        std::istringstream in(line);
        std::string key, unit;
        uint64_t value;
        if (!(in >> key >> value >> unit) || unit != "kB") continue;
        if (key == "MemAvailable:") { m.available = value * 1024; available = true; }
        if (key == "SwapFree:") { m.swap_free = value * 1024; swap = true; }
        if (key == "MemFree:") m.free = value * 1024;
        if (key == "Cached:") m.cached = value * 1024;
        if (key == "AnonPages:") m.anon = value * 1024;
    }
    if (!available || !swap) throw std::runtime_error("residency meminfo read failed");
    return m;
}

} // namespace

agentic_rag::json run_agentic_server(server_models & models, const agentic_rag::json & body,
                                    const std::function<bool()> & should_stop) {
    // Model residency is shared by requests handled by this router.
    static std::mutex owner;
    std::unique_lock<std::mutex> guard(owner, std::try_to_lock);
    if (!guard.owns_lock()) throw std::runtime_error("Another agentic workflow is using model residency");
    const std::string mode = body.at("memory_mode").get<std::string>();
    if (mode != "unrestricted" && mode != "constrained" && mode != "layer_paging") throw std::invalid_argument("Invalid memory_mode");
    const bool paging_only = mode == "layer_paging";
    const bool diagnostic = body.value("memory_diagnostic", false);
    if (diagnostic != enabled("LLAMA_AGENTIC_MEMORY_DIAGNOSTIC") || (diagnostic && !paging_only))
        throw std::invalid_argument("Memory diagnostic requires matching isolated request and environment opt-in");
    uint64_t diagnostic_hard_cap = 0;
    if (diagnostic) {
        const auto raw = env("LLAMA_AGENTIC_DIAGNOSTIC_HARD_DROP_B");
        std::size_t consumed = 0;
        diagnostic_hard_cap = std::stoull(raw, &consumed);
        if (consumed != raw.size() || diagnostic_hard_cap <= 2500000000ULL || diagnostic_hard_cap > 4000000000ULL)
            throw std::invalid_argument("Invalid diagnostic hard limit");
        std::fprintf(stderr, "AGENTIC_MEMORY_DIAGNOSTIC warning_B=2500000000 hard_B=%llu NOT_FORMAL_BUDGET_ACCEPTANCE\n",
                (unsigned long long) diagnostic_hard_cap);
    }
    const bool constrained = mode == "constrained";
    const std::string prompt_format = agentic_generation_prompt_format(body);
    if (!paging_only && (enabled("LLAMA_RAG_STAGE_MODEL_RESIDENCY") != constrained ||
        enabled("LLAMA_ARG_CONFLAYER") != constrained || enabled("LLAMA_ARG_CONFLAYER_NGRAM_SPEC") != constrained)) {
        throw std::invalid_argument("Agentic mode conflicts with residency/ConFLayer/SD environment");
    }
    if (paging_only && (!enabled("LLAMA_AGENTIC_PAGING_ONLY") ||
            !enabled("LLAMA_RAG_STAGE_MODEL_RESIDENCY") || enabled("LLAMA_ARG_CONFLAYER") ||
            enabled("LLAMA_ARG_CONFLAYER_NGRAM_SPEC") || !env("LLAMA_STREAM_ENGINE").empty() ||
            std::getenv("LLAMA_STREAM_PREFETCH") || enabled("LLAMA_OFFLINE_PREPACK") ||
            !env("LLAMA_REPACK_PREPACK_LOAD_DIR").empty() || enabled("LLAMA_REPACK_SINGLE_SLOT") ||
            !env("LLAMA_NGRAM_NATIVE_FRAMEWORK").empty())) {
        throw std::invalid_argument("Paging-only mode conflicts with unrelated optimizations");
    }
    if (constrained) {
        if (env("LLAMA_STREAM_ENGINE") != "ring" || env("LLAMA_STREAM_SLOTS") != "2" ||
            env("LLAMA_STREAM_CHUNK") != "4" || env("LLAMA_NGRAM_NATIVE_FRAMEWORK") != "native" ||
            !enabled("LLAMA_OFFLINE_PREPACK") || !enabled("LLAMA_REPACK_SINGLE_SLOT")) {
            throw std::invalid_argument("Constrained mode requires the original Ring/Prepack/native Tree configuration");
        }
    } else if (!env("LLAMA_STREAM_ENGINE").empty() || std::getenv("LLAMA_STREAM_PREFETCH") ||
               enabled("LLAMA_OFFLINE_PREPACK") || enabled("LLAMA_DIAG_TREE_NO_CONFLAYER")) {
        throw std::invalid_argument("Unrestricted mode must unset Ring/Paging/SD-only environment");
    }
    const auto generation = models.get_meta(body.at("generation_model").get<std::string>());
    const auto planner = models.get_meta(body.at("planner_model").get<std::string>());
    if (!generation || !planner || !models.has_model(body.at("embedding_model").get<std::string>()) ||
        !models.has_model(body.at("rerank_model").get<std::string>())) {
        throw std::invalid_argument("An agentic model is absent from the isolated preset");
    }
    if (option(*generation, "LLAMA_ARG_LAYER_CHUNKS") != (paging_only ? "9" : (constrained ? "4" : "0"))) {
        throw std::invalid_argument("Generation layer-chunks does not match the memory mode");
    }
    const std::string decode_cpu = option(*generation, "LLAMA_ARG_GENERATION_DECODE_CPU");
    if (decode_cpu != "true" && decode_cpu != "1") throw std::invalid_argument("Dedicated CPU Handoff Decode is required");
    const auto planner_path = option(*planner, "LLAMA_ARG_MODEL");
    if (planner_path.find("Qwen3-1.7B-Q4_0.gguf") == std::string::npos) {
        throw std::invalid_argument("Planner preset is not the required Qwen3-1.7B-Q4_0 artifact");
    }
    const auto planner_chunks = option(*planner, "LLAMA_ARG_LAYER_CHUNKS");
    if (!paging_only && !planner_chunks.empty() && planner_chunks != "0") {
        throw std::invalid_argument("Planner must not use Generation's layer-chunk/Prepack layout");
    }

    const std::string embedding_name = body.at("embedding_model").get<std::string>();
    const std::string planner_name = body.at("planner_model").get<std::string>();
    const std::string rerank_name = body.at("rerank_model").get<std::string>();
    const std::string generation_name = body.at("generation_model").get<std::string>();
    std::unique_ptr<agentic_residency::manager> residency;
    if (paging_only) {
        const auto path = env("LLAMA_AGENTIC_RESIDENCY_PROFILE");
        std::ifstream file(path);
        if (path.empty() || !file) throw std::invalid_argument("Missing opt-in residency profile");
        agentic_rag::json profile_json;
        file >> profile_json;
        if (profile_json.at("metric") != "request_relative_MemAvailable_drop_B" ||
                profile_json.at("budget_B") != 2500000000ULL) {
            throw std::invalid_argument("Residency profile metric or budget mismatch");
        }
        if (diagnostic && (!profile_json.value("diagnostic", false) ||
                profile_json.value("diagnostic_hard_cap_B", uint64_t(0)) != diagnostic_hard_cap))
            throw std::invalid_argument("Diagnostic profile hard limit mismatch");
        if (!diagnostic && profile_json.value("diagnostic", false))
            throw std::invalid_argument("Diagnostic profile forbidden in strict mode");
        if (profile_json.at("request") != body)
            throw std::invalid_argument("Residency profile does not match the actual request");
        const auto swap_tol = profile_json.value("swap_free_drop_tolerance_bytes", uint64_t(0));
        const auto request_swap_baseline = profile_json.value("request_swap_free_baseline_B", uint64_t(0));
        if (swap_tol > 268435456ULL) throw std::invalid_argument("swap tolerance exceeds experiment authorization");
        const auto margin = profile_json.at("safety_margin_B").get<uint64_t>();
        if (margin < 200000000ULL) throw std::invalid_argument("Residency margin below 200MB");
        std::map<std::string, agentic_residency::profile> profiles;
        for (const auto & name : {embedding_name, planner_name, rerank_name, generation_name}) {
            const auto meta = models.get_meta(name);
            if (!meta || meta->is_running()) throw std::runtime_error("Paging-only experiment requires unloaded isolated models");
            const bool generation = name == generation_name;
            if (!agentic_residency::paging_scope_matches(generation, option(*meta, "LLAMA_ARG_LAYER_CHUNKS")))
                throw std::invalid_argument("Only Generation may use Layer Paging; auxiliary models require layer-chunks=0");
            const auto & p = profile_json.at("models").at(name);
            if (!p.at("calibrated").is_boolean()) throw std::invalid_argument("Invalid calibration flag");
            agentic_residency::profile bound;
            bound.qualified = p.at("calibrated").get<bool>();
            bound.complete_workload = p.value("calibration_scope", std::string()) == "complete_workload" &&
                p.value("workload_sha256", std::string()) == profile_json.value("workload_sha256", std::string()) &&
                !profile_json.value("workload_sha256", std::string()).empty() &&
                p.value("all_retries_covered", false) &&
                (name != rerank_name || p.value("simultaneous_requests_measured", 0) >= 2);
            if (bound.qualified) {
                if (!p.at("retained_drop_B").is_number_unsigned() || !p.at("load_peak_drop_B").is_number_unsigned() ||
                        p.at("source").get<std::string>().empty() || p.at("layer_chunks") != agentic_residency::expected_layer_chunks(generation) ||
                        p.at("parallel_requests").get<int>() < (name == rerank_name ? 2 : 1) ||
                        p.at("model_path") != option(*meta, "LLAMA_ARG_MODEL")) {
                    throw std::invalid_argument("Residency bound metadata mismatch");
                }
                bound.resident = p.at("retained_drop_B").get<uint64_t>();
                bound.load_peak = p.at("load_peak_drop_B").get<uint64_t>();
            }
            profiles.emplace(name, bound);
        }
        residency.reset(new agentic_residency::manager(2500000000ULL, margin, profiles,
            {planner_name, rerank_name, embedding_name, generation_name}, residency_memory,
            [&](const std::string & name) { models.ensure_model_ready(name); },
            [&](const std::string & name) {
                if (!models.unload_and_wait(name)) throw std::runtime_error("Model unload unconfirmed: " + name);
            }, [](const agentic_rag::json & e) {
                std::fprintf(stderr, "AGENTIC_RESIDENCY %s\n", e.dump().c_str());
            }, diagnostic_hard_cap, swap_tol, request_swap_baseline));
    }

    const bool exclusive_retrieval = paging_only && enabled("LLAMA_AGENTIC_RETRIEVAL_EXCLUSIVE");
    auto ensure_for_stage = [&](const std::string & model) {
        if (residency) agentic_residency::ensure_retrieval(*residency, model,
                embedding_name, rerank_name, exclusive_retrieval);
    };
    std::fprintf(stderr, "AGENTIC_RETRIEVAL_RESIDENCY_POLICY exclusive=%d device_budget_verified=0\n", exclusive_retrieval);
    agentic_model_services services;
    services.budget_residency = paging_only;
    services.rerank_parallel_safe = true;
    services.rerank_parallel_reason = "preloaded single child; private HTTP clients and locked task queue; compute remains owner-thread serialized or batched";
    services.prepare_rerank = [&](const std::string & m) { if (residency) ensure_for_stage(m); else models.ensure_model_ready(m); };
    services.call = [&](const std::string & m, const std::string & path, const agentic_rag::json & b) {
        ensure_for_stage(m);
        auto reply = models.request_model_json(m, path, b);
        if (residency && m == planner_name && path == "/completion") residency->release(m, "planner_complete");
        return reply;
    };
    services.embeddings = [&](const std::string & m, const std::vector<std::string> & text) {
        ensure_for_stage(m);
        return models.request_model_embeddings(m, text);
    };
    services.rerank = [&](const std::string & m, const std::string & q, const std::vector<std::string> & docs, std::size_t n) {
        ensure_for_stage(m);
        return models.request_model_rerank(m, q, docs, n);
    };
    services.unload = [&](const std::string & m) { if (residency) residency->release(m, "workflow_cleanup"); else models.unload_and_wait(m); };
    agentic_rag::json generation_prompt_record;
    services.legacy = [&](const RagTaskContext & ctx) {
        if (residency && ctx.type == RagTaskType::DocumentEmbedding) residency->ensure(embedding_name);
        if (residency && ctx.type == RagTaskType::GenerationPrefill) {
            residency->release_all("retrieval_complete_before_generation");
            residency->ensure(generation_name);
        }
        RagServerExecutor::prompt_formatter formatter;
        if (ctx.type == RagTaskType::GenerationPrefill) {
            formatter = [&](const std::string & plain, const std::string & query,
                            const std::vector<std::string> & chunks) {
                generation_prompt_record = prepare_agentic_generation_prompt(
                        services.call, body.at("generation_model").get<std::string>(),
                        prompt_format, plain, query, chunks);
                std::fprintf(stderr, "AGENTIC_GENERATION_PROMPT %s\n", generation_prompt_record.dump().c_str());
                return generation_prompt_record.at("prompt").get<std::string>();
            };
        }
        auto result = RagServerExecutor(&models, ctx.type, std::move(formatter)).execute(ctx);
        if (residency && ctx.type == RagTaskType::GenerationDecode) residency->release(generation_name, "generation_complete");
        return result;
    };
    services.cancelled = should_stop;
    agentic_rag::json result;
    try { result = run_agentic_workflow(body, services); }
    catch (...) {
        if (residency) residency->release_all("exception_cleanup");
        throw;
    }
    if (residency) {
        residency->release_all("request_complete");
        result["residency_events"] = residency->history();
        result["memory_diagnostic"] = diagnostic;
        if (diagnostic) result["diagnostic_policy"] = {
            {"warning_B", 2500000000ULL}, {"hard_stop_B", diagnostic_hard_cap},
            {"formal_budget_compliance_claim", false}};
        result["dram"]["physical_resident_accounting"] = "not used; request-relative system MemAvailable drop only";
    }
    result["generation_prompt"] = generation_prompt_record;
    result["generation"]["prompt_format"] = prompt_format;
    result["optimization_configuration"] = {
        {"stage_residency", constrained || paging_only}, {"layer_chunks", paging_only ? 9 : (constrained ? 4 : 0)},
        {"auxiliary_layer_chunks", 0}, {"layer_group_layers", paging_only ? 4 : 0},
        {"ring", constrained}, {"conflayer", constrained}, {"native_tree", constrained},
        {"verify_threads_configured", env("LLAMA_RAG_CPU_VERIFY_THREADS")},
        {"physical_execution_verification", "not implied by configuration; inspect child logs"}
    };
    return result;
}
