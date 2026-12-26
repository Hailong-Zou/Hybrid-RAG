#include "server-agentic-workflow.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <future>
#include <mutex>

namespace {
using json = agentic_rag::json;

int64_t monotonic_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}

const char * name(RagTaskType t) {
    switch (t) {
        case RagTaskType::DocumentEmbedding: return "document_embedding";
        case RagTaskType::Planner: return "planner";
        case RagTaskType::QueryEmbedding: return "query_embedding";
        case RagTaskType::VectorSearch: return "retrieval";
        case RagTaskType::Reranking: return "reranking";
        case RagTaskType::EvidenceAggregation: return "evidence_aggregation";
        case RagTaskType::EvidenceSufficiency: return "evidence_sufficiency";
        case RagTaskType::GenerationPrefill: return "generation_prefill";
        case RagTaskType::GenerationDecode: return "generation_decode";
        case RagTaskType::Finalize: return "final_output";
        default: return "unknown";
    }
}

struct runtime {
    RagRequestRuntime legacy;
    std::string planner_model;
    std::size_t planner_tokens = 192;
    double threshold = 0;
    std::array<agentic_rag::query, 2> plan;
    std::array<std::string, 2> current_queries;
    std::array<std::vector<agentic_rag::hit>, 2> hits;
    std::array<std::vector<std::size_t>, 2> indices;
    std::array<std::vector<float>, 2> embeddings;
    std::vector<agentic_rag::evidence> evidence;
    std::vector<agentic_rag::sufficiency> decisions;
    std::size_t retry_top_k = 0;
    std::size_t attempt = 0;
    std::size_t retries = 0;
    std::size_t max_retries = 3;
    std::array<std::size_t, 2> branch_retries{};
    bool legacy_metric = false;
    bool concurrent_reranks = false;
    std::mutex nodes_mutex;
    json retry_history = json::array();
    json rerank_timing = json::object();
    json nodes = json::array();
};

class executor : public RagTaskExecutor {
    runtime & r;
    const agentic_model_services & s;

    void check_cancel() {
        if (r.legacy.cancelled.load() || (!r.concurrent_reranks && s.cancelled && s.cancelled())) {
            r.legacy.cancelled.store(true);
            throw std::runtime_error("Agentic workflow cancelled");
        }
    }

public:
    executor(runtime & r, const agentic_model_services & s) : r(r), s(s) {}

    RagTaskResult execute(const RagTaskContext & ctx) override {
        RagTaskResult result;
        result.task_id = ctx.task_id;
        const int64_t begin = monotonic_ns();
        const auto branch = ctx.query_index;
        const std::size_t attempt = r.attempt;
        std::string model;
        switch (ctx.type) {
            case RagTaskType::DocumentEmbedding:
            case RagTaskType::QueryEmbedding: model = r.legacy.request.embedding_model; break;
            case RagTaskType::Planner: model = r.planner_model; break;
            case RagTaskType::Reranking: model = r.legacy.request.rerank_model; break;
            case RagTaskType::GenerationPrefill:
            case RagTaskType::GenerationDecode:
            case RagTaskType::Finalize: model = r.legacy.request.generation_model; break;
            default: break;
        }
        std::fprintf(stderr, "AGENTIC_STAGE_BEGIN task=%d stage=%s branch=%zu attempt=%zu ts_mono_ns=%lld model=%s\n",
                ctx.task_id, name(ctx.type), branch, attempt, (long long) begin, model.c_str());
        try {
            check_cancel();
            if (ctx.type == RagTaskType::DocumentEmbedding ||
                ctx.type == RagTaskType::GenerationPrefill || ctx.type == RagTaskType::GenerationDecode) {
                result = s.legacy(ctx);
                if (!result.success) throw std::runtime_error(result.error_message);
                if (ctx.type == RagTaskType::GenerationPrefill && !r.legacy.generation_candidates[0].prefill_success) {
                    throw std::runtime_error(r.legacy.generation_candidates[0].error);
                }
                if (ctx.type == RagTaskType::GenerationDecode && !r.legacy.generation_candidates[0].success) {
                    throw std::runtime_error(r.legacy.generation_candidates[0].error);
                }
            } else if (ctx.type == RagTaskType::Planner) {
                const std::string prompt = "Split the information needed to answer the question into two complementary, "
                    "non-overlapping aspects. Write one independently searchable question for each aspect. "
                    "Each question must be narrower than the original; do not return two paraphrases of the whole question. "
                    "Together the two aspects must preserve the original intent. For each aspect, also give one "
                    "different fallback search question about that same aspect. "
                    "Return only JSON with sub_queries:[{query,alternative_query},{query,alternative_query}]. "
                    "Keep each question short. Do not answer the question.\nQuestion: " + r.legacy.request.query;
                const json formatted = s.call(model, "/apply-template", {
                    {"messages", json::array({{{"role", "user"}, {"content", prompt}}})},
                    {"chat_template_kwargs", {{"enable_thinking", false}}}
                });
                if (!formatted.contains("prompt") || !formatted["prompt"].is_string()) {
                    throw std::runtime_error("Planner template returned no prompt");
                }
                const json response = s.call(model, "/completion", {
                    {"prompt", formatted["prompt"]}, {"n_predict", r.planner_tokens},
                    {"json_schema", agentic_rag::planner_schema()}, {"temperature", 0.0},
                    {"seed", r.legacy.request.seed}, {"stream", false}, {"cache_prompt", false}
                });
                if (!response.contains("content") || !response["content"].is_string() ||
                    response.value("stop_type", std::string()) == "limit") {
                    throw std::runtime_error("Planner output is missing or truncated");
                }
                r.plan = agentic_rag::parse_plan(response["content"].get<std::string>());
                for (std::size_t i = 0; i < 2; ++i) r.current_queries[i] = r.plan[i].primary;
                std::fprintf(stderr, "AGENTIC_PLANNER_OUTPUT %s\n", json({
                    {"task_id", ctx.task_id}, {"raw_content", response["content"]},
                    {"primary_queries", r.current_queries}
                }).dump().c_str());
            } else if (ctx.type == RagTaskType::QueryEmbedding) {
                auto values = s.embeddings(model, {r.current_queries.at(branch)});
                if (values.size() != 1 || values[0].empty()) throw std::runtime_error("Empty branch embedding");
                r.embeddings.at(branch) = std::move(values[0]);
            } else if (ctx.type == RagTaskType::VectorSearch) {
                std::vector<std::size_t> ids(r.legacy.chunks.size());
                std::iota(ids.begin(), ids.end(), 0);
                r.indices.at(branch) = rag_search_inner_product(r.legacy.document_embeddings, ids,
                        r.embeddings.at(branch), attempt ? r.retry_top_k : r.legacy.request.top_k);
                std::fprintf(stderr, "AGENTIC_RETRIEVAL %s\n", json({
                    {"task_id", ctx.task_id}, {"branch", branch}, {"attempt", attempt},
                    {"query", r.current_queries.at(branch)}, {"document_ids", r.indices.at(branch)}
                }).dump().c_str());
            } else if (ctx.type == RagTaskType::Reranking) {
                std::vector<agentic_rag::hit> next_hits;
                std::vector<std::string> documents;
                for (auto id : r.indices.at(branch)) documents.push_back(r.legacy.chunks.at(id));
                if (!documents.empty()) {
                    const json ranked = s.rerank(model, r.current_queries.at(branch), documents, r.legacy.request.top_n);
                    if (!ranked.is_array()) throw std::runtime_error("Reranker must return an array");
                    std::vector<bool> seen(documents.size());
                    std::size_t rank = 0;
                    for (const auto & item : ranked) {
                        if (!item.is_object() || !item.contains("index") || !item["index"].is_number_integer() ||
                            !item.contains("relevance_score") || !item["relevance_score"].is_number()) {
                            throw std::runtime_error("Reranker score/index is invalid");
                        }
                        const auto id_signed = item["index"].get<int64_t>();
                        if (id_signed < 0 || static_cast<std::size_t>(id_signed) >= documents.size()) {
                            throw std::runtime_error("Reranker index is outside branch results");
                        }
                        const auto id = static_cast<std::size_t>(id_signed);
                        const auto score = item["relevance_score"].get<double>();
                        if (seen[id] || !std::isfinite(score) || score < 0 || score > 1) throw std::runtime_error("Duplicate rerank index or invalid probability score");
                        seen[id] = true;
                        next_hits.push_back({branch, attempt, r.indices.at(branch).at(id), rank++, score,
                                r.current_queries.at(branch), documents[id]});
                        // Log only after the existing index/finite-score validation;
                        // bind the original document ID, never infer from task order.
                        std::fprintf(stderr, "AGENTIC_RERANKED_HIT %s\n", json({
                            {"task_id", ctx.task_id}, {"branch", branch}, {"attempt", attempt},
                            {"query", r.current_queries.at(branch)}, {"retrieval_index", id},
                            {"document_id", r.indices.at(branch).at(id)}, {"rank", rank-1},
                            {"score", score}, {"text", documents[id]}
                        }).dump().c_str());
                    }
                }
                r.hits.at(branch) = std::move(next_hits);
            } else if (ctx.type == RagTaskType::EvidenceAggregation) {
                r.evidence = agentic_rag::aggregate(r.hits, r.legacy.request.top_n);
                r.legacy.reranked_chunks.clear();
                for (const auto & e : r.evidence) if (e.selected) r.legacy.reranked_chunks.push_back(e.text);
                std::fprintf(stderr, "AGENTIC_EVIDENCE %s\n", json({
                    {"task_id", ctx.task_id}, {"attempt", attempt},
                    {"evidence", agentic_rag::describe(r.evidence)}
                }).dump().c_str());
            } else if (ctx.type == RagTaskType::EvidenceSufficiency) {
                r.decisions.push_back(r.legacy_metric ? agentic_rag::assess(r.hits, r.threshold) :
                        agentic_rag::assess_selected(r.evidence, r.threshold));
                std::fprintf(stderr, "AGENTIC_SUFFICIENCY %s\n", json({{"attempt", attempt},
                    {"decision", agentic_rag::describe(r.decisions.back())}}).dump().c_str());
            } else if (ctx.type == RagTaskType::Finalize) {
                const auto & c = r.legacy.generation_candidates.at(0);
                if (!c.success || c.generated_tokens == 0 || c.generated_tokens > r.legacy.request.generation_decode_steps) {
                    throw std::runtime_error("Single generation failed or exceeded its token budget");
                }
                r.legacy.final_answer = c.content;
            } else {
                throw std::runtime_error("Unexpected agentic node type");
            }
            check_cancel();
            result.success = true;
        } catch (const std::exception & e) {
            result.success = false;
            result.error_message = e.what();
        }
        if (r.legacy.request.stage_model_residency && !model.empty() &&
            ctx.type != RagTaskType::DocumentEmbedding &&
            ctx.type != RagTaskType::GenerationPrefill && ctx.type != RagTaskType::GenerationDecode &&
            !(ctx.type == RagTaskType::Reranking && r.concurrent_reranks)) {
            try { s.unload(model); } catch (const std::exception & e) { result.success = false; result.error_message = e.what(); }
        }
        const int64_t end = monotonic_ns();
        result.execution_ms = (end - begin) / 1000000;
        {
        std::lock_guard<std::mutex> lock(r.nodes_mutex);
        r.nodes.push_back({{"id", ctx.task_id}, {"stage", name(ctx.type)},
                {"branch", branch == RAG_INVALID_INDEX ? json(nullptr) : json(branch)}, {"attempt", attempt},
                {"model", model.empty() ? json(nullptr) : json(model)}, {"host_backend", "cpu"},
                {"physical_backend", "requires child runtime log verification"},
                {"start_monotonic_ns", begin}, {"end_monotonic_ns", end}, {"execution_ms", result.execution_ms},
                {"state", result.success ? "completed" : "failed"}, {"error", result.error_message}});
        }
        std::fprintf(stderr, "AGENTIC_STAGE_END task=%d stage=%s ts_mono_ns=%lld success=%d\n",
                ctx.task_id, name(ctx.type), (long long) end, result.success);
        return result;
    }
};
} // namespace

agentic_rag::json run_agentic_workflow(const json & body, const agentic_model_services & services) {
    runtime r;
    const int64_t start = monotonic_ns();
    auto & req = r.legacy.request;
    req.doc = body.value("doc", std::string());
    req.query = body.value("query", std::string());
    req.generation_model = body.at("generation_model").get<std::string>();
    req.embedding_model = body.at("embedding_model").get<std::string>();
    req.rerank_model = body.at("rerank_model").get<std::string>();
    r.planner_model = body.at("planner_model").get<std::string>();
    const std::string mode = body.at("memory_mode").get<std::string>();
    if (mode != "unrestricted" && mode != "constrained" && mode != "layer_paging") throw std::invalid_argument("Unknown agentic memory mode");
    if (mode == "layer_paging" && !services.budget_residency) throw std::invalid_argument("Layer Paging requires budget-managed model services");
    req.stage_model_residency = mode == "constrained";
    if (req.doc.empty() || req.query.empty() || req.generation_model.empty() || req.embedding_model.empty() ||
        req.rerank_model.empty() || r.planner_model.empty()) throw std::invalid_argument("Missing agentic input or model");
    req.top_k = body.value("top_k", std::size_t(20));
    req.top_n = body.value("top_n", std::size_t(5));
    req.generation_decode_steps = body.at("max_tokens").get<std::size_t>();
    if ((req.generation_decode_steps != 16 && req.generation_decode_steps != 32 && req.generation_decode_steps != 64) ||
        req.top_k == 0 || req.top_n < 2 || req.top_k > 4096 || req.top_n > 256) {
        throw std::invalid_argument("Invalid short generation or retrieval bounds");
    }
    req.generation_subquery_decode_steps = req.generation_decode_steps;
    req.generation_candidate_repeats = 1;
    req.generation_prefill_backend = "npu";
    req.generation_decode_backend = "cpu";
    req.temperature = body.value("temperature", 0.1F);
    req.seed = body.value("seed", std::uint32_t(1234));
    r.threshold = body.at("sufficiency_threshold").get<double>();
    if (!std::isfinite(r.threshold)) throw std::invalid_argument("Sufficiency threshold must be finite");
    const std::string metric = body.value("sufficiency_metric", std::string("selected_min"));
    if (metric != "selected_min" && metric != "branch_max_legacy") throw std::invalid_argument("Unknown sufficiency metric");
    r.legacy_metric = metric == "branch_max_legacy";
    if (body.contains("max_retrieval_retries") && !body["max_retrieval_retries"].is_number_integer()) {
        throw std::invalid_argument("max_retrieval_retries must be an integer");
    }
    const auto max_retries = body.value("max_retrieval_retries", int64_t(3));
    if (max_retries < 0 || max_retries > 16) throw std::invalid_argument("max_retrieval_retries outside 0..16");
    r.max_retries = static_cast<std::size_t>(max_retries);
    const bool parallel_requested = body.value("reranking_parallel", false);
    const bool parallel_enabled = parallel_requested && services.rerank_parallel_safe;
    const json parallel_config = {{"requested", parallel_requested}, {"enabled", parallel_enabled},
        {"reason", !parallel_requested ? "not requested" : services.rerank_parallel_reason},
        {"physical_overlap_verified", false}};
    std::fprintf(stderr, "AGENTIC_RERANK_PARALLEL %s\n", parallel_config.dump().c_str());
    r.planner_tokens = body.value("planner_max_tokens", std::size_t(192));
    if (r.planner_tokens < 32 || r.planner_tokens > 256) throw std::invalid_argument("Planner budget outside32..256");
    if (!services.call || !services.embeddings || !services.rerank || !services.unload || !services.legacy) {
        throw std::invalid_argument("Incomplete agentic model services");
    }
    r.legacy.request_id = static_cast<std::uint64_t>(start / 1000);
    r.legacy.generation_candidates.resize(1);
    r.legacy.profile_candidate_prompt_bytes.assign(1, 0);
    r.legacy.profile_candidate_state_bytes.assign(1, 0);
    executor exec(r, services);
    RagScheduler scheduler;
    scheduler.set_worker_counts(1, 0);
    const RagTaskType types[] = {RagTaskType::DocumentEmbedding, RagTaskType::Planner, RagTaskType::QueryEmbedding,
        RagTaskType::VectorSearch, RagTaskType::Reranking, RagTaskType::EvidenceAggregation,
        RagTaskType::EvidenceSufficiency, RagTaskType::GenerationPrefill, RagTaskType::GenerationDecode, RagTaskType::Finalize};
    for (auto t : types) scheduler.register_executor(t, RagBackend::CPU, &exec);
    json dag = json::array();
    auto run = [&](RagExecutionPlan & plan, const std::vector<int> & external) {
        plan.runtime = &r.legacy;
        plan.request_id = static_cast<int>(r.legacy.request_id & 0x7fffffffU);
        plan.policy = RagSchedulePolicy::Sequential;
        for (const auto & n : plan.nodes) dag.push_back({{"id", n.id}, {"stage", name(n.type)},
                {"dependencies", n.predecessors}, {"phase_dependencies", external}});
        if (!scheduler.run(plan)) {
            std::string error = "Agentic DAG stage failed";
            for (const auto & m : plan.metrics) if (!m.second.error_message.empty()) error += ": " + m.second.error_message;
            throw std::runtime_error(error);
        }
    };
    auto add = [](RagExecutionPlan & p, int id, RagTaskType t, std::size_t branch = RAG_INVALID_INDEX) {
        if (!p.add_node(id, t, RagBackend::CPU)) throw std::runtime_error("Duplicate agentic DAG ID");
        auto * n = p.find_node(id);n->query_index = branch;n->candidate_index = 0;
        n->allowed_backends = {RagBackend::CPU};n->stealable = false;
    };
    try {
        RagExecutionPlan initial;
        add(initial, 0, RagTaskType::DocumentEmbedding);
        add(initial, 1, RagTaskType::Planner);
        initial.add_dependency(0, 1);
        run(initial, {});
        RagExecutionPlan branches;
        for (std::size_t b = 0; b < 2; ++b) {
            int id = 10 + static_cast<int>(b) * 10;
            add(branches, id, RagTaskType::QueryEmbedding, b);
            add(branches, id + 1, RagTaskType::VectorSearch, b);
            if (!parallel_enabled) add(branches, id + 2, RagTaskType::Reranking, b);
            branches.add_dependency(id, id + 1);
            if (!parallel_enabled) branches.add_dependency(id + 1, id + 2);
        }
        if (!parallel_enabled) {
            add(branches, 30, RagTaskType::EvidenceAggregation);
            add(branches, 31, RagTaskType::EvidenceSufficiency);
            branches.add_dependency(12, 30);branches.add_dependency(22, 30);branches.add_dependency(30, 31);
        }
        run(branches, {0, 1});
        if (parallel_enabled) {
            if (services.cancelled && services.cancelled()) throw std::runtime_error("Agentic workflow cancelled");
            r.rerank_timing["prepare_start_ns"] = monotonic_ns();
            if (services.prepare_rerank) services.prepare_rerank(req.rerank_model);
            r.rerank_timing["prepare_end_ns"] = monotonic_ns();
            r.concurrent_reranks = true;
            std::future<RagTaskResult> workers[2];
            try {
                for (std::size_t b = 0; b < 2; ++b) {
                    const int id = b == 0 ? 12 : 22;
                    dag.push_back({{"id", id}, {"stage", "reranking"}, {"dependencies", json::array({id-1})}});
                    workers[b] = std::async(std::launch::async, [&, b, id] {
                        RagTaskContext ctx{}; ctx.task_id = id; ctx.type = RagTaskType::Reranking;
                        ctx.backend = RagBackend::CPU; ctx.query_index = b; ctx.candidate_index = 0; ctx.runtime = &r.legacy;
                        return exec.execute(ctx);
                    });
                }
                const auto a = workers[0].get();
                const auto b = workers[1].get();
                r.concurrent_reranks = false;
                if (services.cancelled && services.cancelled()) throw std::runtime_error("Agentic workflow cancelled");
                if (req.stage_model_residency) services.unload(req.rerank_model);
                if (!a.success || !b.success) throw std::runtime_error("Parallel reranking failed: " + a.error_message + b.error_message);
            } catch (...) {
                for (auto & w : workers) if (w.valid()) w.wait();
                r.concurrent_reranks = false;
                throw;
            }
            RagExecutionPlan aggregate;
            add(aggregate, 30, RagTaskType::EvidenceAggregation);add(aggregate, 31, RagTaskType::EvidenceSufficiency);
            aggregate.add_dependency(30, 31);run(aggregate, {12,22});
        }
        {
            int64_t starts[2] = {}, ends[2] = {};
            for (const auto & n : r.nodes) {
                if (n["id"] == 12 || n["id"] == 22) {
                    const int b = n["id"] == 12 ? 0 : 1;
                    starts[b] = n["start_monotonic_ns"].get<int64_t>();
                    ends[b] = n["end_monotonic_ns"].get<int64_t>();
                }
            }
            r.rerank_timing["branch_start_ns"] = starts;
            r.rerank_timing["branch_end_ns"] = ends;
            r.rerank_timing["software_overlap_ns"] = std::max<int64_t>(0, std::min(ends[0], ends[1]) - std::max(starts[0], starts[1]));
            const int64_t begin = r.rerank_timing.value("prepare_start_ns", std::min(starts[0], starts[1]));
            r.rerank_timing["total_wall_including_prepare_ns"] = std::max(ends[0], ends[1]) - begin;
            r.rerank_timing["physical_compute_overlap"] = "not established by HTTP/stage intervals; single owner-context graph execution";
            std::fprintf(stderr, "AGENTIC_RERANK_TIMELINE %s\n", r.rerank_timing.dump().c_str());
        }
        int generation_dependency = 31;
        while (!r.decisions.back().sufficient && r.retries < r.max_retries && !r.legacy.chunks.empty()) {
            const auto branch = r.decisions.back().weakest_branch;
            const auto retry = agentic_rag::plan_retry_round(r.plan, r.decisions.back(), req.top_k,
                    r.legacy.chunks.size(), r.current_queries.at(branch), ++r.branch_retries.at(branch));
            ++r.retries; r.attempt = r.retries;
            r.retry_history.push_back({{"attempt", r.attempt}, {"branch", branch},
                {"previous_query", r.current_queries[branch]}, {"query", retry.query_text}, {"top_k", retry.top_k},
                {"decision_before", agentic_rag::describe(r.decisions.back())},
                {"selected_before", agentic_rag::describe(r.evidence)}});
            std::fprintf(stderr, "AGENTIC_RETRY_BEGIN %s\n", r.retry_history.back().dump().c_str());
            r.retry_top_k = retry.top_k;r.current_queries[retry.branch] = retry.query_text;
            const int base = static_cast<int>(r.attempt * 100);
            RagExecutionPlan again;
            add(again, base, RagTaskType::QueryEmbedding, retry.branch);
            add(again, base+1, RagTaskType::VectorSearch, retry.branch);
            add(again, base+2, RagTaskType::Reranking, retry.branch);
            add(again, base+30, RagTaskType::EvidenceAggregation);
            add(again, base+31, RagTaskType::EvidenceSufficiency);
            again.add_dependency(base, base+1);again.add_dependency(base+1, base+2);
            again.add_dependency(base+2, base+30);again.add_dependency(base+30, base+31);
            run(again, {generation_dependency});generation_dependency = base+31;
            r.retry_history.back()["decision_after"] = agentic_rag::describe(r.decisions.back());
            r.retry_history.back()["selected_after"] = agentic_rag::describe(r.evidence);
            std::fprintf(stderr, "AGENTIC_RETRY_END %s\n", r.retry_history.back().dump().c_str());
        }
        RagExecutionPlan generation;
        add(generation, 10000, RagTaskType::GenerationPrefill);
        add(generation, 10001, RagTaskType::GenerationDecode);
        add(generation, 10002, RagTaskType::Finalize);
        generation.add_dependency(10000, 10001);generation.add_dependency(10001, 10002);
        run(generation, {generation_dependency});
    } catch (...) {
        for (const auto & model : {r.planner_model, req.embedding_model, req.rerank_model, req.generation_model}) {
            try { services.unload(model); } catch (...) { }
        }
        throw;
    }
    json queries = json::array();
    for (const auto & q : r.plan) queries.push_back({{"query", q.primary}, {"alternative_query", q.alternative}});
    json decisions = json::array();
    for (const auto & d : r.decisions) decisions.push_back(agentic_rag::describe(d));
    const auto & c = r.legacy.generation_candidates[0];
    const int64_t finish = monotonic_ns();
    return {{"workflow", "planner_agentic"}, {"memory_mode", mode}, {"answer", r.legacy.final_answer},
        {"sub_queries", queries}, {"evidence", agentic_rag::describe(r.evidence)}, {"sufficiency", decisions},
        {"re_retrieval_count", r.retries}, {"max_retrieval_retries", r.max_retries},
        {"retry_history", r.retry_history}, {"reranking_parallel", parallel_config},
        {"reranking_timeline", r.rerank_timing},
        {"retry_limit_reached", !r.decisions.back().sufficient && r.retries >= r.max_retries},
        {"retrieval_exit_reason", r.decisions.back().sufficient ? "threshold_met" :
            (r.retries >= r.max_retries ? "retry_limit_reached" : "no_documents")},
        {"low_confidence", !r.decisions.back().sufficient},
        {"low_confidence_reason", r.decisions.back().sufficient ? "" : r.decisions.back().reason},
        {"sufficiency_calibration", body.value("sufficiency_calibration", std::string("UNVALIDATED"))},
        {"generation", {{"candidate_count", 1}, {"max_tokens", req.generation_decode_steps},
            {"generated_tokens", c.generated_tokens}, {"stop_reason", c.stop_reason}, {"seed", req.seed},
            {"prefill_backend_requested", "npu"}, {"decode_backend_requested", "cpu"}}},
        {"dag", dag}, {"nodes", r.nodes}, {"workflow_start_monotonic_ns", start},
        {"workflow_end_monotonic_ns", finish}, {"total_ms", (finish - start) / 1000000},
        {"dram", {{"metric", "initial MemAvailable minus workflow minimum"}, {"budget_B", (mode == "constrained" || mode == "layer_paging") ? json(2500000000ULL) : json(nullptr)},
            {"resident_or_RSS_substitution", false}, {"measurement_source", "external original system.csv monitor; join node monotonic intervals"}}}};
}
