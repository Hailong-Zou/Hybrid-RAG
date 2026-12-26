#pragma once

#include "server-agentic-core.h"
#include "server-rag.h"
#include "rag-scheduler.h"
#include <functional>

struct agentic_model_services {
    using json = agentic_rag::json;
    std::function<json(const std::string &, const std::string &, const json &)> call;
    std::function<std::vector<std::vector<float>>(const std::string &, const std::vector<std::string> &)> embeddings;
    std::function<json(const std::string &, const std::string &, const std::vector<std::string> &, std::size_t)> rerank;
    std::function<void(const std::string &)> unload;
    std::function<RagTaskResult(const RagTaskContext &)> legacy;
    std::function<bool()> cancelled;
    bool budget_residency = false;
    bool rerank_parallel_safe = false;
    std::string rerank_parallel_reason = "provider has not verified concurrent rerank safety";
    std::function<void(const std::string &)> prepare_rerank;
};

agentic_rag::json run_agentic_workflow(const agentic_rag::json & body,
                                      const agentic_model_services & services);
