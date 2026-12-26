#pragma once

#include "rag-scheduler.h"
#include "server-rag.h"
#include <functional>

struct server_models;

class RagServerExecutor : public RagTaskExecutor {
public:
    using prompt_formatter = std::function<std::string(const std::string &, const std::string &,
                                                       const std::vector<std::string> &)>;
    RagServerExecutor(server_models * models, RagTaskType type, prompt_formatter formatter = {});
    RagTaskResult execute(const RagTaskContext & ctx) override;

private:
    server_models * models_;
    RagTaskType type_;
    prompt_formatter formatter_;
};

using DocumentEmbeddingExecutor = RagServerExecutor;
using QueryExpansionExecutor = RagServerExecutor;
using QueryEmbeddingExecutor = RagServerExecutor;
using VectorSearchExecutor = RagServerExecutor;
using RetrievalMergeExecutor = RagServerExecutor;
using RerankingExecutor = RagServerExecutor;
using GenerationExecutor = RagServerExecutor;
using FinalizeExecutor = RagServerExecutor;
