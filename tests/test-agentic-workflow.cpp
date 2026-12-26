#include "server-agentic-workflow.h"
#include <iostream>
#include <map>
#include <stdexcept>

using json = agentic_rag::json;
static int checks = 0;
static void check(bool condition) { ++checks; if (!condition) throw std::runtime_error("workflow test failed"); }
template<class F> static void rejects(F f) {
    ++checks;try { f(); } catch (const std::exception &) { return; }
    throw std::runtime_error("workflow unexpectedly passed");
}

struct fixture {
    agentic_model_services services;
    int planner_calls = 0;
    int prefill_calls = 0;
    int decode_calls = 0;
    bool weak_first = false;
    bool weak_always = false;
    bool invalid_plan = false;
    bool empty_rerank = false;
    bool fail_prefill = false;
    bool cancelled = false;
    bool cancel_in_planner = false;
    std::map<int, int> reranks;
    std::vector<std::string> observed_queries;
    std::vector<std::string> unloaded;
    std::size_t budget_seen = 0;
    fixture() {
        services.call = [&](const std::string & m, const std::string & path, const json & b) -> json {
            check(m == "qwen3-planner-1.7b");
            if (path == "/apply-template") return {{"prompt", "formatted planner prompt"}};
            check(path == "/completion" && b.contains("json_schema"));
            ++planner_calls;if (cancel_in_planner) cancelled = true;
            return {{"content", invalid_plan ? "{}" : R"({"sub_queries":[{"query":"OpenAI safety choices","alternative_query":"OpenAI alignment priorities"},{"query":"OpenAI business choices","alternative_query":"OpenAI commercial strategy"}]})"}, {"stop_type", "eos"}};
        };
        services.embeddings = [&](const std::string & m, const std::vector<std::string> & q) {
            check(m == "embedding" && q.size() == 1);observed_queries.push_back(q[0]);
            return std::vector<std::vector<float>>{{1.0F, 0.5F}};
        };
        services.rerank = [&](const std::string & m, const std::string & q, const std::vector<std::string> & docs, std::size_t n) -> json {
            check(m == "reranker" && !docs.empty() && n == 2);
            const int branch = q.find("safety") != std::string::npos || q.find("alignment") != std::string::npos ? 0 : 1;
            ++reranks[branch];
            const bool weak = branch == 1 && (weak_always || (weak_first && reranks[1] == 1));
            if (empty_rerank) return json::array();
            return json::array({{{"index", 0}, {"relevance_score", weak ? 0.1 : 0.9}}});
        };
        services.unload = [&](const std::string & model) { unloaded.push_back(model); };
        services.cancelled = [&] { return cancelled; };
        services.legacy = [&](const RagTaskContext & ctx) {
            auto & r = *static_cast<RagRequestRuntime *>(ctx.runtime);
            RagTaskResult out;out.task_id = ctx.task_id;out.success = true;
            if (ctx.type == RagTaskType::DocumentEmbedding) {
                r.chunks = rag_split_document(r.request.doc);
                for (std::size_t i = 0; i < r.chunks.size(); ++i) r.document_embeddings.push_back({1.0F, 0.5F});
                if (r.request.stage_model_residency) services.unload(r.request.embedding_model);
            } else {
                check(ctx.candidate_index == 0 && r.generation_candidates.size() == 1);
                check(!r.query_expansion_used);
                auto & c = r.generation_candidates[0];
                if (ctx.type == RagTaskType::GenerationPrefill) {
                    ++prefill_calls;budget_seen = r.request.generation_decode_steps;
                    c.prefill_success = !fail_prefill;c.generation_handoff_handle = 7;
                    if (fail_prefill) c.error = "injected prefill failure";
                } else {
                    check(ctx.type == RagTaskType::GenerationDecode && c.prefill_success && c.generation_handoff_handle == 7);
                    ++decode_calls;c.success = true;c.content = "An answer based on the evidence.";
                    c.generated_tokens = r.request.generation_decode_steps;c.stop_reason = "limit";
                }
            }
            return out;
        };
    }
};

static json request(std::size_t tokens, const char * mode) {
    return {{"workflow", "planner_agentic"}, {"memory_mode", mode},
        {"doc", "Safety evidence. Business evidence. A shared source."}, {"query", "What tradeoffs did OpenAI make?"},
        {"generation_model", "generation"}, {"embedding_model", "embedding"}, {"rerank_model", "reranker"},
        {"planner_model", "qwen3-planner-1.7b"}, {"max_tokens", tokens}, {"top_k", 2}, {"top_n", 2},
        {"sufficiency_threshold", 0.5}, {"seed", 1234},
        {"sufficiency_metric", "branch_max_legacy"}, {"max_retrieval_retries", 1}};
}

int main() {
    {
        fixture base, paged;
        auto q = request(32, "unrestricted");
        q["sufficiency_metric"] = "selected_min";
        q["sufficiency_threshold"] = 1.0001;
        q["max_retrieval_retries"] = 3;
        const auto expected = run_agentic_workflow(q, base.services);
        q["memory_mode"] = "layer_paging";
        rejects([&] { run_agentic_workflow(q, paged.services); });
        paged.services.budget_residency = true;
        const auto actual = run_agentic_workflow(q, paged.services);
        check(actual["answer"] == expected["answer"]);
        check(actual["sub_queries"] == expected["sub_queries"]);
        check(actual["evidence"] == expected["evidence"]);
        check(actual["re_retrieval_count"] == 3 && actual["nodes"].size() == 28);
        check(actual["retry_limit_reached"] == true);
        check(actual["dram"]["budget_B"] == 2500000000ULL);
    }

    for (const char * mode : {"unrestricted", "constrained"}) for (std::size_t n : {16, 32, 64}) {
        fixture f;const auto r = run_agentic_workflow(request(n, mode), f.services);
        check(f.planner_calls == 1 && f.prefill_calls == 1 && f.decode_calls == 1 && f.budget_seen == n);
        check(r["generation"]["candidate_count"] == 1 && r["generation"]["generated_tokens"] == n);
        check(!r["low_confidence"].get<bool>() && r["re_retrieval_count"] == 0);
        check(f.reranks[0] == 1 && f.reranks[1] == 1);
        check(r["evidence"][0]["sources"].size() == 2);
        check(!r["nodes"].empty() && r["nodes"].size() == 13);
        for (const auto & node : r["nodes"]) check(node["state"] == "completed" && node["end_monotonic_ns"].get<int64_t>() >= node["start_monotonic_ns"].get<int64_t>());
        if (std::string(mode) == "constrained") check(!f.unloaded.empty());
        else check(f.unloaded.empty());
    }
    {
        fixture f;f.weak_first = true;auto r = run_agentic_workflow(request(32, "constrained"), f.services);
        check(f.planner_calls == 1 && f.reranks[0] == 1 && f.reranks[1] == 2);
        check(r["re_retrieval_count"] == 1 && !r["low_confidence"].get<bool>());
        check(f.observed_queries.size() == 3 && f.observed_queries.back() == "OpenAI commercial strategy");
        check(r["sufficiency"].size() == 2 && r["nodes"].size() == 18);
    }
    {
        fixture f;f.weak_always = true;auto r = run_agentic_workflow(request(16, "unrestricted"), f.services);
        check(f.planner_calls == 1 && f.reranks[1] == 2 && f.decode_calls == 1);
        check(r["low_confidence"].get<bool>() && r["re_retrieval_count"] == 1);
        check(!r["low_confidence_reason"].get<std::string>().empty());
    }
    {
        fixture f;f.empty_rerank = true;auto r = run_agentic_workflow(request(64, "unrestricted"), f.services);
        check(r["low_confidence"].get<bool>() && r["re_retrieval_count"] == 1);
        check(r["evidence"].empty() && f.decode_calls == 1);
    }
    {
        fixture f;f.invalid_plan = true;rejects([&] { run_agentic_workflow(request(32, "constrained"), f.services); });
        check(f.decode_calls == 0 && f.planner_calls == 1 && !f.unloaded.empty());
    }
    {
        fixture f;f.fail_prefill = true;rejects([&] { run_agentic_workflow(request(32, "constrained"), f.services); });
        check(f.decode_calls == 0 && !f.unloaded.empty());
    }
    {
        fixture f;f.cancel_in_planner = true;rejects([&] { run_agentic_workflow(request(32, "constrained"), f.services); });
        check(f.planner_calls == 1 && f.decode_calls == 0 && f.observed_queries.empty());
    }
    {
        fixture f;auto b = request(32, "unrestricted");b["max_tokens"] = 0;
        rejects([&] { run_agentic_workflow(b, f.services); });check(f.planner_calls == 0);
    }
    std::cout << "agentic-workflow: " << checks << " checks passed (model-free fixture)\n";
}
