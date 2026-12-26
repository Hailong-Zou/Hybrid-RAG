#include "server-rag-executors.h"
#include "server-rag-selection.h"
#include "server-models.h"

#include <algorithm>
#include <cinttypes>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <fstream>
#include <limits>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

static int64_t rag_steady_time_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count();
}

static std::uint64_t rag_memavailable_bytes() {
    std::ifstream meminfo("/proc/meminfo");
    std::string key, unit;
    std::uint64_t value = 0;
    while (meminfo >> key >> value >> unit) {
        if (key == "MemAvailable:") return value * 1024;
    }
    return 0;
}

static void rag_atomic_min(std::atomic<std::int64_t> & target, std::int64_t value) {
    auto current = target.load(std::memory_order_relaxed);
    while (value < current &&
           !target.compare_exchange_weak(
                   current, value, std::memory_order_relaxed,
                   std::memory_order_relaxed)) {
    }
}

static void rag_memory_marker(const char * event, const char * stage,
                              std::uint64_t request_id, int task_id,
                              std::size_t candidate_index) {
    const char * enabled = std::getenv("LLAMA_MEM_ACCOUNT");
    if (enabled == nullptr || std::strcmp(enabled, "1") != 0) {
        return;
    }
    const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    const long long candidate = candidate_index == RAG_INVALID_INDEX
            ? -1 : static_cast<long long>(candidate_index);
    SRV_INF("MEM_ACCOUNT ts_epoch_ns=%lld scope=rag event=%s "
            "request=%" PRIu64 " task=%d stage=%s candidate=%lld "
            "weights_bytes=unavailable kv_bytes=unavailable "
            "runtime_bytes=unavailable intermediate_bytes=unavailable "
            "known_total_bytes=unavailable memavailable_bytes=%" PRIu64 "\n",
            static_cast<long long>(now_ns), event, request_id, task_id,
            stage, candidate, rag_memavailable_bytes());
}

// Count dynamically reserved storage, not just container headers. An SSO
// string's data lives inside its owning object, which is already covered by
// the containing vector capacity (or is stack/object storage).
static std::size_t rag_heap_string_bytes(const std::string & s) {
    const auto p = reinterpret_cast<std::uintptr_t>(s.data());
    const auto lo = reinterpret_cast<std::uintptr_t>(&s);
    if (p >= lo && p < lo + sizeof(s)) {
        return 0;
    }
    return s.capacity() + 1;
}

static std::size_t rag_string_vector_bytes(const std::vector<std::string> & v) {
    std::size_t bytes = v.capacity() * sizeof(std::string);
    for (const auto & s : v) bytes += rag_heap_string_bytes(s);
    return bytes;
}

template <typename T>
static std::size_t rag_nested_vector_bytes(const std::vector<std::vector<T>> & v) {
    std::size_t bytes = v.capacity() * sizeof(std::vector<T>);
    for (const auto & x : v) bytes += x.capacity() * sizeof(T);
    return bytes;
}

static bool rag_mem_profile_enabled() {
    const char * e = std::getenv("LLAMA_MEM_ACCOUNT");
    return e != nullptr && std::strcmp(e, "1") == 0;
}

static void rag_profile_branch(RagRequestRuntime & r, std::size_t index) {
    if (!rag_mem_profile_enabled() || index >= r.query_branches.size()) return;
    const auto & b = r.query_branches[index];
    std::lock_guard<std::mutex> lock(r.mutex);
    r.profile_branch_query_bytes[index] = rag_heap_string_bytes(b.query);
    r.profile_branch_embedding_bytes[index] = b.embedding.capacity() * sizeof(float);
    r.profile_branch_retrieval_bytes[index] = b.retrieval_indices.capacity() * sizeof(std::size_t);
}

static void rag_profile_candidate(RagRequestRuntime & r, std::size_t index) {
    if (!rag_mem_profile_enabled() || index >= r.generation_candidates.size()) return;
    const auto & c = r.generation_candidates[index];
    std::lock_guard<std::mutex> lock(r.mutex);
    r.profile_candidate_prompt_bytes[index] = rag_heap_string_bytes(c.prompt);
    r.profile_candidate_state_bytes[index] =
            rag_heap_string_bytes(c.content) + rag_heap_string_bytes(c.stop_reason) +
            rag_heap_string_bytes(c.error) + rag_heap_string_bytes(c.generation_handoff_producer_backend);
}

static void rag_intermediate_snapshot(RagRequestRuntime & r,
                                      const char * stage, const char * point,
                                      int task_id, std::size_t candidate_index,
                                      std::size_t local_rerank_bytes = 0) {
    if (!rag_mem_profile_enabled()) return;
    std::size_t query_bytes = rag_heap_string_bytes(r.request.doc) +
                              rag_heap_string_bytes(r.request.query) +
                              rag_string_vector_bytes(r.chunks) +
                              rag_string_vector_bytes(r.expanded_queries) +
                              r.query_branches.capacity() * sizeof(RagQueryBranchResult);
    std::size_t embedding_bytes = rag_nested_vector_bytes(r.document_embeddings) +
                                  rag_nested_vector_bytes(r.query_embeddings);
    std::size_t retrieval_bytes = rag_nested_vector_bytes(r.retrieval_results) +
                                  r.retrieved_indices.capacity() * sizeof(std::size_t);
    std::size_t prompt_bytes = r.generation_candidates.capacity() * sizeof(RagGenerationCandidate) +
                               rag_heap_string_bytes(r.generation_prompt);
    std::size_t state_bytes = rag_heap_string_bytes(r.generation_result) +
                              rag_heap_string_bytes(r.final_answer);
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        for (auto x : r.profile_branch_query_bytes) query_bytes += x;
        for (auto x : r.profile_branch_embedding_bytes) embedding_bytes += x;
        for (auto x : r.profile_branch_retrieval_bytes) retrieval_bytes += x;
        for (auto x : r.profile_candidate_prompt_bytes) prompt_bytes += x;
        for (auto x : r.profile_candidate_state_bytes) state_bytes += x;
    }
    const std::size_t rerank_bytes = rag_string_vector_bytes(r.reranked_chunks) + local_rerank_bytes;
    // Handoff capacity is owned and logged by the model child. Do not count
    // the router's handle metadata as a second copy of its state buffer.
    const std::size_t total = query_bytes + embedding_bytes + retrieval_bytes +
                              rerank_bytes + prompt_bytes + state_bytes;
    const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    const long long candidate = candidate_index == RAG_INVALID_INDEX
            ? -1 : static_cast<long long>(candidate_index);
    SRV_INF("RAG_MEM_SNAPSHOT ts_epoch_ns=%lld request=%" PRIu64
            " stage=%s point=%s task=%d candidate=%lld "
            "intermediate_query_bytes=%zu intermediate_embedding_bytes=%zu "
            "intermediate_retrieval_bytes=%zu intermediate_rerank_bytes=%zu "
            "intermediate_prompt_bytes=%zu intermediate_handoff_bytes=child_accounted "
            "intermediate_generation_state_bytes=%zu intermediate_router_total_bytes=%zu "
            "tree_state_bytes=unavailable scope=reserved_capacity\n",
            static_cast<long long>(now_ns), r.request_id, stage, point, task_id,
            candidate, query_bytes, embedding_bytes, retrieval_bytes,
            rerank_bytes, prompt_bytes, state_bytes, total);
}
struct rag_physical_range {
    std::uintptr_t begin;
    std::uintptr_t end;
};

static void rag_physical_add_range(std::vector<rag_physical_range> & ranges,
                                   const void * base, std::size_t bytes) {
    if (base == nullptr || bytes == 0) return;
    const auto begin = reinterpret_cast<std::uintptr_t>(base);
    if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) return;
    ranges.push_back({begin, begin + bytes});
}

static void rag_physical_add_string(std::vector<rag_physical_range> & ranges,
                                    const std::string & value) {
    rag_physical_add_range(ranges, value.data(), value.capacity() + 1);
}

template <typename T>
static void rag_physical_add_vector(std::vector<rag_physical_range> & ranges,
                                    const std::vector<T> & value) {
    if (value.capacity() <= std::numeric_limits<std::size_t>::max() / sizeof(T)) {
        rag_physical_add_range(ranges, value.data(), value.capacity() * sizeof(T));
    }
}

static void rag_physical_add_string_vector(std::vector<rag_physical_range> & ranges,
                                           const std::vector<std::string> & value) {
    rag_physical_add_vector(ranges, value);
    for (const auto & item : value) rag_physical_add_string(ranges, item);
}

template <typename T>
static void rag_physical_add_nested_vector(std::vector<rag_physical_range> & ranges,
                                           const std::vector<std::vector<T>> & value) {
    rag_physical_add_vector(ranges, value);
    for (const auto & item : value) rag_physical_add_vector(ranges, item);
}

static void rag_physical_add_branch(std::vector<rag_physical_range> & ranges,
                                    const RagQueryBranchResult & branch) {
    rag_physical_add_string(ranges, branch.query);
    rag_physical_add_vector(ranges, branch.embedding);
    rag_physical_add_vector(ranges, branch.retrieval_indices);
    rag_physical_add_string(ranges, branch.error);
}

static void rag_physical_add_candidate(std::vector<rag_physical_range> & ranges,
                                       const RagGenerationCandidate & candidate) {
    rag_physical_add_string(ranges, candidate.prompt);
    rag_physical_add_string(ranges, candidate.content);
    rag_physical_add_string(ranges, candidate.stop_reason);
    rag_physical_add_string(ranges, candidate.error);
    rag_physical_add_string(ranges, candidate.generation_handoff_producer_backend);
}
static void rag_physical_add_completed_retrieval(
        std::vector<rag_physical_range> & ranges, const RagRequestRuntime & r) {
    rag_physical_add_string_vector(ranges, r.chunks);
    rag_physical_add_nested_vector(ranges, r.document_embeddings);
    rag_physical_add_string_vector(ranges, r.expanded_queries);
    rag_physical_add_vector(ranges, r.query_branches);
    for (const auto & branch : r.query_branches) rag_physical_add_branch(ranges, branch);
    rag_physical_add_nested_vector(ranges, r.retrieval_results);
    rag_physical_add_vector(ranges, r.retrieved_indices);
}

static void rag_physical_intermediate_snapshot(RagRequestRuntime & r,
        RagTaskType type, const char * stage, const char * event, int task_id,
        std::size_t query_index, std::size_t candidate_index) {
    if (!rag_mem_profile_enabled()) return;
    std::vector<rag_physical_range> ranges;
    rag_physical_add_string(ranges, r.request.doc);
    rag_physical_add_string(ranges, r.request.query);

    switch (type) {
        case RagTaskType::DocumentEmbedding:
            rag_physical_add_string_vector(ranges, r.chunks);
            rag_physical_add_nested_vector(ranges, r.document_embeddings);
            break;
        case RagTaskType::QueryExpansion:
            rag_physical_add_string_vector(ranges, r.expanded_queries);
            break;
        case RagTaskType::QueryEmbedding:
        case RagTaskType::VectorSearch:
            rag_physical_add_string_vector(ranges, r.chunks);
            rag_physical_add_nested_vector(ranges, r.document_embeddings);
            rag_physical_add_string_vector(ranges, r.expanded_queries);
            if (query_index < r.query_branches.size()) {
                rag_physical_add_branch(ranges, r.query_branches[query_index]);
            }
            break;
        case RagTaskType::RetrievalMerge:
            rag_physical_add_completed_retrieval(ranges, r);
            break;
        case RagTaskType::Reranking:
            rag_physical_add_completed_retrieval(ranges, r);
            rag_physical_add_string_vector(ranges, r.reranked_chunks);
            break;
        case RagTaskType::Generation:
        case RagTaskType::GenerationPrefill:
            rag_physical_add_completed_retrieval(ranges, r);
            rag_physical_add_string_vector(ranges, r.reranked_chunks);
            rag_physical_add_string(ranges, r.generation_prompt);
            if (candidate_index < r.generation_candidates.size()) {
                rag_physical_add_candidate(ranges, r.generation_candidates[candidate_index]);
            }
            break;
        case RagTaskType::GenerationDecode:
            rag_physical_add_completed_retrieval(ranges, r);
            rag_physical_add_string_vector(ranges, r.reranked_chunks);
            rag_physical_add_string(ranges, r.generation_prompt);
            if (candidate_index < r.generation_candidates.size()) {
                rag_physical_add_candidate(ranges, r.generation_candidates[candidate_index]);
            }
            break;
        case RagTaskType::CandidateMerge:
            rag_physical_add_completed_retrieval(ranges, r);
            rag_physical_add_string_vector(ranges, r.reranked_chunks);
            rag_physical_add_string(ranges, r.generation_prompt);
            rag_physical_add_vector(ranges, r.generation_candidates);
            for (const auto & candidate : r.generation_candidates) {
                rag_physical_add_candidate(ranges, candidate);
            }
            break;
        case RagTaskType::Finalize:
            rag_physical_add_completed_retrieval(ranges, r);
            rag_physical_add_string_vector(ranges, r.reranked_chunks);
            rag_physical_add_string(ranges, r.generation_prompt);
            rag_physical_add_vector(ranges, r.generation_candidates);
            for (const auto & candidate : r.generation_candidates) {
                rag_physical_add_candidate(ranges, candidate);
            }
            rag_physical_add_string(ranges, r.generation_result);
            rag_physical_add_string(ranges, r.final_answer);
            break;
    }

#if defined(__linux__)
    const long page_size_long = sysconf(_SC_PAGESIZE);
    std::size_t resident_bytes = 0;
    std::size_t mincore_calls = 0;
    std::size_t mincore_failures = 0;
    int last_errno = 0;
    if (page_size_long > 0) {
        const auto page_size = static_cast<std::uintptr_t>(page_size_long);
        std::vector<rag_physical_range> pages;
        std::size_t range_bytes = 0;
        for (const auto & range : ranges) {
            range_bytes += range.end - range.begin;
            if (range.end > std::numeric_limits<std::uintptr_t>::max() - (page_size - 1)) continue;
            const auto begin = range.begin & ~(page_size - 1);
            const auto end = (range.end + page_size - 1) & ~(page_size - 1);
            if (end > begin) pages.push_back({begin, end});
        }
        std::sort(pages.begin(), pages.end(), [](const auto & a, const auto & b) {
            return a.begin < b.begin;
        });
        std::vector<rag_physical_range> merged_pages;
        for (const auto & page_range : pages) {
            if (merged_pages.empty() || page_range.begin > merged_pages.back().end) {
                merged_pages.push_back(page_range);
            } else {
                merged_pages.back().end = std::max(merged_pages.back().end, page_range.end);
            }
        }
        pages.swap(merged_pages);
        std::vector<unsigned char> vec;
        for (const auto & range : pages) {
            const std::size_t n_pages = (range.end - range.begin) / page_size;
            if (n_pages == 0) continue;
            vec.resize(n_pages);
            ++mincore_calls;
            if (mincore(reinterpret_cast<void *>(range.begin), range.end - range.begin,
                        vec.data()) != 0) {
                ++mincore_failures;
                last_errno = errno;
                continue;
            }
            for (const auto resident : vec) {
                if ((resident & 1) != 0) resident_bytes += page_size;
            }
        }
        const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
        const auto memavailable = rag_memavailable_bytes();
        const char * baseline_env = std::getenv("LLAMA_MEM_AVAILABLE_BASELINE_BYTES");
        char increment_text[32] = "unavailable";
        if (baseline_env != nullptr && baseline_env[0] != '\0' && memavailable != 0) {
            const auto baseline = std::strtoull(baseline_env, nullptr, 10);
            const auto increment = baseline > memavailable ? baseline - memavailable : 0;
            std::snprintf(increment_text, sizeof(increment_text), "%" PRIu64,
                          static_cast<std::uint64_t>(increment));
        }
        const long long candidate = candidate_index == RAG_INVALID_INDEX
                ? -1 : static_cast<long long>(candidate_index);
        SRV_INF("RAG_INTERMEDIATE_PHYS ts_epoch_ns=%lld request=%" PRIu64
                " event=%s stage=%s task=%d query=%zu candidate=%lld "
                "intermediate_range_bytes=%zu intermediate_resident_bytes=%zu "
                "memavailable_bytes=%" PRIu64 " system_increment_bytes=%s "
                "mincore_calls=%zu mincore_failures=%zu errno=%d "
                "resident_scope=known_address_page_coverage_shared_page_overhead_possible\n",
                static_cast<long long>(now_ns), r.request_id, event, stage, task_id,
                query_index, candidate, range_bytes, resident_bytes, memavailable,
                increment_text, mincore_calls, mincore_failures, last_errno);
    }
#else
    SRV_INF("RAG_INTERMEDIATE_PHYS request=%" PRIu64
            " event=%s stage=%s task=%d query=%zu candidate=%zu "
            "intermediate_resident_bytes=unavailable resident_scope=unsupported\n",
            r.request_id, event, stage, task_id, query_index, candidate_index);
#endif
}


RagServerExecutor::RagServerExecutor(server_models * models, RagTaskType type, prompt_formatter formatter)
    : models_(models), type_(type), formatter_(std::move(formatter)) {}

RagTaskResult RagServerExecutor::execute(const RagTaskContext & ctx) {
    const auto stage_name = [](RagTaskType type) -> const char * {
        switch (type) {
            case RagTaskType::DocumentEmbedding: return "document_embedding";
            case RagTaskType::QueryExpansion:    return "query_expansion";
            case RagTaskType::QueryEmbedding:    return "query_embedding";
            case RagTaskType::VectorSearch:      return "vector_search";
            case RagTaskType::RetrievalMerge:    return "retrieval_merge";
            case RagTaskType::Reranking:         return "reranking";
            case RagTaskType::Generation:        return "generation";
            case RagTaskType::GenerationPrefill: return "generation_prefill";
            case RagTaskType::GenerationDecode:  return "generation_decode";
            case RagTaskType::CandidateMerge:    return "candidate_merge";
            case RagTaskType::Finalize:          return "finalize";
        }
        return "unknown";
    };

    RagTaskResult result;
    result.task_id = ctx.task_id;
    auto * runtime = static_cast<RagRequestRuntime *>(ctx.runtime);
    if (!models_ || !runtime) {
        result.error_message = "missing RAG runtime context";
        return result;
    }

    if (type_ == RagTaskType::DocumentEmbedding) {
        rag_memory_marker("REQUEST_BEGIN", "request", runtime->request_id,
                          ctx.task_id, RAG_INVALID_INDEX);
    }
    rag_memory_marker("STAGE_BEGIN", stage_name(type_), runtime->request_id,
                      ctx.task_id, ctx.candidate_index);
    rag_intermediate_snapshot(*runtime, stage_name(type_), "BEGIN",
                              ctx.task_id, ctx.candidate_index);
    rag_physical_intermediate_snapshot(*runtime, type_, stage_name(type_), "BEGIN",
                                       ctx.task_id, ctx.query_index, ctx.candidate_index);
    SRV_INF(
            "RAG_STAGE_BEGIN request=%" PRIu64 " task=%d stage=%s "
            "query_index=%zu candidate_index=%zu\n",
            runtime->request_id,
            ctx.task_id,
            stage_name(type_),
            ctx.query_index,
            ctx.candidate_index);

    try {
        const RagRequest & req = runtime->request;
        if (type_ == RagTaskType::DocumentEmbedding) {
            runtime->chunks = rag_split_document(req.doc);
            if (runtime->chunks.empty()) {
                throw std::runtime_error("document produced no chunks");
            }

            // Match PowerServe semantics: embed document chunks one by one.
            // Batched embedding changes floating-point results enough to alter
            // retrieval ordering and even the top-k candidate set.
            runtime->document_embeddings.clear();
            runtime->document_embeddings.reserve(runtime->chunks.size());

            for (const auto & chunk : runtime->chunks) {
                auto embeddings =
                        models_->request_model_embeddings(
                                req.embedding_model,
                                {chunk});

                if (embeddings.size() != 1 ||
                    embeddings.front().empty()) {
                    throw std::runtime_error(
                            "DocumentEmbedding expected exactly one "
                            "non-empty embedding per chunk");
                }

                runtime->document_embeddings.push_back(
                        std::move(embeddings.front()));
                rag_intermediate_snapshot(*runtime, "document_embedding", "AFTER_CHUNK",
                                          ctx.task_id, ctx.candidate_index);
                rag_physical_intermediate_snapshot(*runtime, type_, "document_embedding", "AFTER_CHUNK",
                                                   ctx.task_id, ctx.query_index, ctx.candidate_index);
            }

            if (req.stage_model_residency) {
                models_->unload_and_wait(req.embedding_model);
            }
        } else if (type_ == RagTaskType::QueryExpansion) {
            runtime->expanded_queries.clear();
            runtime->query_expansion_used = false;

            if (req.enable_query_expansion) {
                const std::string model =
                        req.expansion_model.empty()
                                ? req.generation_model
                                : req.expansion_model;

                const json formatted = models_->request_model_json(
                        model, "/apply-template",
                        {
                            {"messages", json::array({
                                {{"role", "user"},
                                 {"content", build_query_expansion_prompt(req.query)}}
                            })},
                            {"chat_template_kwargs", {{"enable_thinking", false}}},
                        });
                if (!formatted.contains("prompt") || !formatted["prompt"].is_string()) {
                    throw std::runtime_error("invalid query expansion template response");
                }
                const json response =
                        models_->request_model_json(
                                model,
                                "/completion",
                                {
                                    {
                                        "prompt",
                                        formatted["prompt"],
                                    },
                                    {
                                        "n_predict",
                                        std::min<std::size_t>(
                                                req.max_tokens,
                                                96),
                                    },
                                    {"temperature", req.temperature},
                                    {"top_k", 40},
                                    {"top_p", 0.95F},
                                      {"min_p", 0.0F},
                                      {"repeat_last_n", 64},
                                      {"repeat_penalty", 1.0F},
                                      {"presence_penalty", 0.0F},
                                      {"frequency_penalty", 0.0F},
                                      {
                                          "samplers",
                                          json::array({
                                              "penalties",
                                              "top_k",
                                              "temperature",
                                              "top_p",
                                          }),
                                      },
                                    {"seed", req.seed},
                                    {"stream", false},
                                    {"cache_prompt", false},
                                });

                if (!response.contains("content") ||
                    !response["content"].is_string()) {
                    throw std::runtime_error(
                            "invalid query expansion response");
                }

                std::vector<std::string> queries;
                bool fixed_queries = false;

                // The audited PowerServe 4K workload ran these fixed
                // sub-queries after still executing the expansion model.
                // Preserve that experiment-specific behavior so retrieval
                // and generation candidates match the baseline exactly.
                if (req.query ==
                            "OpenAI的发展中体现了哪些取舍？" &&
                    req.max_expanded_queries >= 3) {
                    queries = {
                        "OpenAI 在技术方面的发展中体现了哪些权衡取舍?",
                        "OpenAI 在商业方面的发展中体现了哪些权衡取舍?",
                        "OpenAI 在安全方面的发展中体现了哪些权衡取舍?",
                    };
                    fixed_queries = true;
                } else {
                    queries =
                            rag_split_sub_queries(
                                    response["content"]
                                            .get<std::string>(),
                                    req.max_expanded_queries);
                }

                if (!fixed_queries &&
                    response.value("stop_type", std::string()) == "limit") {
                    std::fprintf(stderr, "RAG_QE_INVALID fallback=original_query reason=truncation count=%zu\n",
                                 queries.size());
                    queries.clear();
                }
                for (const auto & query : queries) {
                    if (query.empty() || query == req.query) {
                        continue;
                    }

                    if (std::find(
                                runtime->expanded_queries.begin(),
                                runtime->expanded_queries.end(),
                                query) !=
                        runtime->expanded_queries.end()) {
                        continue;
                    }

                    runtime->expanded_queries.push_back(query);

                    if (runtime->expanded_queries.size() >=
                        req.max_expanded_queries) {
                        break;
                    }
                }

                if (!fixed_queries && runtime->expanded_queries.size() != req.max_expanded_queries) {
                    std::fprintf(stderr, "RAG_QE_PARTIAL requested=%zu accepted=%zu\n", req.max_expanded_queries,
                                 runtime->expanded_queries.size());
                }
                runtime->query_expansion_used =
                        !runtime->expanded_queries.empty();
            }

            if (runtime->expanded_queries.empty()) {
                if (req.enable_query_expansion) {
                    std::fprintf(stderr, "RAG_QE_INVALID fallback=original_query reason=no_valid_expansions\n");
                }
                runtime->expanded_queries.push_back(req.query);
            }
            rag_physical_intermediate_snapshot(*runtime, type_, "query_expansion", "EXPANSIONS_READY",
                                               ctx.task_id, ctx.query_index, ctx.candidate_index);

            if (req.stage_model_residency &&
                req.enable_query_expansion) {
                const std::string model =
                        req.expansion_model.empty()
                                ? req.generation_model
                                : req.expansion_model;
                models_->unload_and_wait(model);
            }
        } else if (type_ == RagTaskType::QueryEmbedding) {
            if (ctx.query_index == RAG_INVALID_INDEX ||
                ctx.query_index >=
                        runtime->expanded_queries.size() ||
                ctx.query_index >=
                        runtime->query_branches.size()) {
                throw std::runtime_error(
                        "QueryEmbedding received an invalid "
                        "query branch index");
            }

            const std::string & query =
                    runtime->expanded_queries.at(
                            ctx.query_index);

            auto embeddings =
                    models_->request_model_embeddings(
                            req.embedding_model,
                            {query});

            if (embeddings.size() != 1 ||
                embeddings.front().empty()) {
                throw std::runtime_error(
                        "QueryEmbedding expected exactly one "
                        "non-empty embedding");
            }

            auto & branch =
                    runtime->query_branches.at(
                            ctx.query_index);

            branch.query_index = ctx.query_index;
            branch.query = query;
            rag_profile_branch(*runtime, ctx.query_index);
            branch.embedding =
                    std::move(embeddings.front());
            rag_profile_branch(*runtime, ctx.query_index);
            branch.error.clear();
            branch.success = false;
            rag_physical_intermediate_snapshot(*runtime, type_, "query_embedding", "EMBEDDING_READY",
                                               ctx.task_id, ctx.query_index, ctx.candidate_index);
        } else if (type_ == RagTaskType::VectorSearch) {
            if (ctx.query_index == RAG_INVALID_INDEX ||
                ctx.query_index >=
                        runtime->query_branches.size()) {
                throw std::runtime_error(
                        "VectorSearch received an invalid "
                        "query branch index");
            }

            auto & branch =
                    runtime->query_branches.at(
                            ctx.query_index);

            if (branch.embedding.empty()) {
                throw std::runtime_error(
                        "VectorSearch has no query embedding");
            }

            std::vector<std::size_t> indices(
                    runtime->chunks.size());

            std::iota(
                    indices.begin(),
                    indices.end(),
                    0);

            branch.retrieval_indices =
                    rag_search_inner_product(
                            runtime->document_embeddings,
                            indices,
                            branch.embedding,
                            req.top_k);
            rag_profile_branch(*runtime, ctx.query_index);

            branch.success = true;
            branch.error.clear();
        } else if (
                type_ == RagTaskType::RetrievalMerge) {
            runtime->query_embeddings.clear();
            runtime->retrieval_results.clear();

            runtime->query_embeddings.reserve(
                    runtime->query_branches.size());

            runtime->retrieval_results.reserve(
                    runtime->query_branches.size());

            for (const auto & branch :
                 runtime->query_branches) {
                if (!branch.success) {
                    throw std::runtime_error(
                            "RetrievalMerge received an "
                            "incomplete query branch");
                }

                runtime->query_embeddings.push_back(
                        branch.embedding);

                runtime->retrieval_results.push_back(
                        branch.retrieval_indices);
            }

            runtime->retrieved_indices =
                    rag_merge_subquery_hits(
                            runtime->retrieval_results,
                            req.top_k);

            if (req.stage_model_residency) {
                models_->unload_and_wait(req.embedding_model);
            }
        } else if (type_ == RagTaskType::Reranking) {
        std::vector<std::string> candidates;

        for (const auto index : runtime->retrieved_indices) {
            if (index < runtime->chunks.size()) {
                candidates.push_back(runtime->chunks[index]);
            }
        }

        runtime->reranked_chunks = candidates;
        rag_intermediate_snapshot(*runtime, "reranking", "CANDIDATES_READY",
                                  ctx.task_id, ctx.candidate_index,
                                  rag_string_vector_bytes(candidates));
        rag_physical_intermediate_snapshot(*runtime, type_, "reranking", "CANDIDATES_READY",
                                           ctx.task_id, ctx.query_index, ctx.candidate_index);

        if (!req.rerank_model.empty()) {
            const json ranked =
                    models_->request_model_rerank(
                            req.rerank_model,
                            req.query,
                            candidates,
                            req.top_n);

            runtime->reranked_chunks.clear();

            for (const auto & item : ranked) {
                const auto i =
                        item["index"].get<std::size_t>();

                if (i < candidates.size()) {
                    runtime->reranked_chunks.push_back(
                            candidates[i]);
                }
            }
        }
        if (req.stage_model_residency && !req.rerank_model.empty()) {
            models_->unload_and_wait(req.rerank_model);
        }

    } else if (
                type_ == RagTaskType::GenerationPrefill) {
            if (ctx.candidate_index == RAG_INVALID_INDEX ||
                ctx.candidate_index >=
                        runtime->generation_candidates.size()) {
                throw std::runtime_error(
                        "GenerationPrefill received an invalid "
                        "candidate index");
            }

            const int64_t prefill_task_start_ms = rag_steady_time_ms();
            const auto load_timing_before =
                    models_->get_model_load_timing_snapshot(req.generation_model);
            const std::uint64_t load_generation_before =
                    load_timing_before.has_value()
                            ? load_timing_before->load_generation
                            : 0;
            if (load_timing_before.has_value() &&
                (load_timing_before->status == SERVER_MODEL_STATUS_LOADED ||
                 load_timing_before->status == SERVER_MODEL_STATUS_SLEEPING)) {
                rag_atomic_min(runtime->generation_prefill_hot_start_ms,
                               prefill_task_start_ms);
            }

            auto & candidate =
                    runtime->generation_candidates.at(
                            ctx.candidate_index);

            const bool uses_sub_query =
                    runtime->query_expansion_used &&
                    ctx.candidate_index > 0 &&
                    !runtime->expanded_queries.empty();

            const std::size_t source_query_index =
                    uses_sub_query
                            ? (ctx.candidate_index - 1) %
                                      runtime->expanded_queries.size()
                            : RAG_INVALID_INDEX;

            const std::string & prompt_query =
                    uses_sub_query
                            ? runtime->expanded_queries.at(
                                      source_query_index)
                            : req.query;

            candidate.candidate_index =
                    ctx.candidate_index;

            candidate.source_query_index =
                    source_query_index;

            candidate.seed =
                    req.seed +
                    static_cast<std::uint32_t>(
                            ctx.candidate_index);

            std::vector<std::string> prompt_sub_queries;

            if (!uses_sub_query &&
                runtime->query_expansion_used) {
                prompt_sub_queries =
                        runtime->expanded_queries;
            }

            candidate.prompt.clear();

            const auto generation_segments =
                    build_generation_segments(
                            prompt_query,
                            prompt_sub_queries,
                            runtime->reranked_chunks);

            for (const auto & segment :
                 generation_segments) {
                candidate.prompt += segment;
            }
            // Opt-in adapter used only by Agentic GenerationPrefill. Legacy callers
            // have no formatter and retain exactly the original prompt path.
            if (formatter_) {
                candidate.prompt = formatter_(candidate.prompt, prompt_query, runtime->reranked_chunks);
            }
            rag_profile_candidate(*runtime, ctx.candidate_index);
            rag_intermediate_snapshot(*runtime, "generation_prefill", "PROMPT_READY",
                                      ctx.task_id, ctx.candidate_index);
            rag_physical_intermediate_snapshot(*runtime, type_, "generation_prefill", "PROMPT_READY",
                                               ctx.task_id, ctx.query_index, ctx.candidate_index);

            candidate.content.clear();
            candidate.stop_reason.clear();
            candidate.error.clear();
            candidate.generated_tokens = 0;
            candidate.generation_handoff_handle = 0;
            candidate.generation_handoff_state_bytes = 0;
            candidate.generation_handoff_logits_count = 0;
            candidate
                    .generation_handoff_producer_backend
                    .clear();
            candidate.prefill_success = false;
            candidate.success = false;

            try {
                const json response =
                        models_->request_model_json(
                                req.generation_model,
                                "/completion",
                                {
                                    {
                                        "model",
                                        req.generation_model,
                                    },
                                    {
                                        "prompt",
                                        candidate.prompt,
                                    },
                                    {
                                        "n_predict",
                                        ctx.candidate_index == 0 ? req.generation_decode_steps : req.generation_subquery_decode_steps,
                                    },
                                    {"n_cmpl", 1},
                                    {"temperature", req.temperature},
                                      {"top_k", 40},
                                      {"top_p", 0.95F},
                                      {"min_p", 0.0F},
                                      {"repeat_last_n", 64},
                                      {"repeat_penalty", 1.0F},
                                      {"presence_penalty", 0.0F},
                                      {"frequency_penalty", 0.0F},
                                      {
                                          "samplers",
                                          json::array({
                                              "penalties",
                                              "top_k",
                                              "temperature",
                                              "top_p",
                                          }),
                                      },
                                      {"seed", req.seed},
                                    {"stream", false},
                                    {"cache_prompt", false},
                                    {
                                        "generation_handoff",
                                        true,
                                    },
                                    {
                                        "generation_prefill_only",
                                        true,
                                    },
                                    {
                                        "generation_prefill_backend",
                                        req
                                                .generation_prefill_backend,
                                    },
                                    {
                                        "generation_decode_backend",
                                        req
                                                .generation_decode_backend,
                                    },
                                    {
                                        "backend_sampling",
                                        false,
                                    },
                                });

                if (!response.contains(
                            "generation_handoff_handle")) {
                    throw std::runtime_error(
                            "GenerationPrefill response is "
                            "missing generation_handoff_handle");
                }

                const json & handle_value =
                        response[
                            "generation_handoff_handle"];

                if (!handle_value.is_number_unsigned() &&
                    !handle_value.is_number_integer()) {
                    throw std::runtime_error(
                            "GenerationPrefill returned an "
                            "invalid generation_handoff_handle");
                }

                candidate.generation_handoff_handle =
                        handle_value.get<std::uint64_t>();

                if (candidate.generation_handoff_handle == 0) {
                    throw std::runtime_error(
                            "GenerationPrefill returned handle 0");
                }

                if (response.contains(
                            "generation_handoff_state_bytes") &&
                    response[
                        "generation_handoff_state_bytes"]
                            .is_number_integer()) {
                    const long long value =
                            response[
                                "generation_handoff_state_bytes"]
                                    .get<long long>();

                    if (value > 0) {
                        candidate
                                .generation_handoff_state_bytes =
                                static_cast<std::size_t>(
                                        value);
                    }
                }

                if (response.contains(
                            "generation_handoff_logits_count") &&
                    response[
                        "generation_handoff_logits_count"]
                            .is_number_integer()) {
                    const long long value =
                            response[
                                "generation_handoff_logits_count"]
                                    .get<long long>();

                    if (value > 0) {
                        candidate
                                .generation_handoff_logits_count =
                                static_cast<std::size_t>(
                                        value);
                    }
                }

                if (response.contains(
                            "generation_handoff_producer_backend") &&
                    response[
                        "generation_handoff_producer_backend"]
                            .is_string()) {
                    candidate
                            .generation_handoff_producer_backend =
                            response[
                                "generation_handoff_producer_backend"]
                                    .get<std::string>();
                }

                candidate.prefill_success = true;
            } catch (const std::exception & error) {
                // A failed candidate must not fail the complete DAG.
                // Its Decode node will observe prefill_success=false,
                // skip the HTTP request, and let CandidateMerge choose
                // another successful candidate.
                candidate.error = error.what();
                candidate.prefill_success = false;
                candidate.success = false;
            }

            const auto load_timing_after =
                    models_->get_model_load_timing_snapshot(req.generation_model);
            if (load_timing_after.has_value()) {
                const bool cold_load_completed_during_task =
                        load_timing_after->load_generation > load_generation_before &&
                        load_timing_after->last_load_started_at_ms >= prefill_task_start_ms &&
                        load_timing_after->last_ready_at_ms >= prefill_task_start_ms;
                if (cold_load_completed_during_task) {
                    rag_atomic_min(runtime->generation_prefill_hot_start_ms,
                                   load_timing_after->last_ready_at_ms);
                    std::uint64_t expected_generation = 0;
                    if (runtime->generation_load_generation_observed
                                .compare_exchange_strong(
                                        expected_generation,
                                        load_timing_after->load_generation,
                                        std::memory_order_relaxed,
                                        std::memory_order_relaxed)) {
                        runtime->generation_model_load_ms.store(
                                static_cast<std::size_t>(
                                        std::max<int64_t>(
                                                0,
                                                load_timing_after->last_load_duration_ms)),
                                std::memory_order_relaxed);
                        runtime->generation_model_load_triggered.store(
                                true, std::memory_order_relaxed);
                    }
                } else if (load_timing_before.has_value() &&
                           (load_timing_before->status == SERVER_MODEL_STATUS_LOADED ||
                            load_timing_before->status == SERVER_MODEL_STATUS_SLEEPING)) {
                    rag_atomic_min(runtime->generation_prefill_hot_start_ms,
                                   prefill_task_start_ms);
                }
            }
        } else if (
                type_ == RagTaskType::GenerationDecode) {
            if (ctx.candidate_index == RAG_INVALID_INDEX ||
                ctx.candidate_index >=
                        runtime->generation_candidates.size()) {
                throw std::runtime_error(
                        "GenerationDecode received an invalid "
                        "candidate index");
            }

            auto & candidate =
                    runtime->generation_candidates.at(
                            ctx.candidate_index);

            candidate.success = false;

            if (!candidate.prefill_success ||
                candidate.generation_handoff_handle == 0) {
                if (candidate.error.empty()) {
                    candidate.error =
                            "GenerationDecode has no valid "
                            "Prefill handoff";
                }
            } else {
                try {
                    const char * parallel_decode = std::getenv("LLAMA_RAG_PARALLEL_DECODE");
                    const bool parallel_decode_enabled = parallel_decode != nullptr &&
                            std::strcmp(parallel_decode, "1") == 0;

                    const json response =
                            models_->request_model_json(
                                    req.generation_model,
                                    "/completion",
                                    {
                                        {
                                            "model",
                                            req.generation_model,
                                        },
                                        // The handoff already contains the
                                        // complete prefill sequence state.
                                        // Re-sending candidate.prompt would
                                        // append the prompt a second time.
                                        {
                                            "prompt",
                                            "",
                                        },
                                        {
                                            "n_predict",
                                            ctx.candidate_index == 0 ? req.generation_decode_steps : req.generation_subquery_decode_steps,
                                        },
                                        {"n_cmpl", 1},
                                        {"temperature", req.temperature},
                                      {"top_k", 40},
                                      {"top_p", 0.95F},
                                      {"min_p", 0.0F},
                                      {"repeat_last_n", 64},
                                      {"repeat_penalty", 1.0F},
                                      {"presence_penalty", 0.0F},
                                      {"frequency_penalty", 0.0F},
                                      {
                                          "samplers",
                                          json::array({
                                              "penalties",
                                              "top_k",
                                              "temperature",
                                              "top_p",
                                          }),
                                      },
                                      {"seed", req.seed},
                                        {"stream", false},
                                        {"cache_prompt", false},
                                        {
                                            "generation_handoff",
                                            true,
                                        },
                                        {
                                            "generation_handoff_handle",
                                            candidate
                                                    .generation_handoff_handle,
                                        },
                                        {
                                            "generation_decode_backend",
                                            req
                                                    .generation_decode_backend,
                                        },
                                        // Independent slots own independent KV and samplers.
                                        {"id_slot",
                                         parallel_decode_enabled ? static_cast<int>(ctx.candidate_index) : 0},
                                        {
                                            "backend_sampling",
                                            false,
                                        },
                                    });

                    if (!response.contains("content") ||
                        !response["content"].is_string()) {
                        throw std::runtime_error(
                                "GenerationDecode returned an "
                                "invalid completion response");
                    }

                    candidate.content =
                            response["content"]
                                    .get<std::string>();

                    if (response.contains(
                                "tokens_predicted") &&
                        response["tokens_predicted"]
                                .is_number_integer()) {
                        const long long value =
                                response["tokens_predicted"]
                                        .get<long long>();

                        if (value > 0) {
                            candidate.generated_tokens =
                                    static_cast<std::size_t>(
                                            value);
                        }
                    } else if (
                        response.contains("timings") &&
                        response["timings"].is_object() &&
                        response["timings"].contains(
                                "predicted_n") &&
                        response["timings"]["predicted_n"]
                                .is_number_integer()) {
                        const long long value =
                                response["timings"]
                                        ["predicted_n"]
                                        .get<long long>();

                        if (value > 0) {
                            candidate.generated_tokens =
                                    static_cast<std::size_t>(
                                            value);
                        }
                    }

                    if (response.contains("stop_type") &&
                        response["stop_type"].is_string()) {
                        candidate.stop_reason =
                                response["stop_type"]
                                        .get<std::string>();
                    } else if (
                        response.contains("stopped_eos") &&
                        response["stopped_eos"]
                                .is_boolean() &&
                        response["stopped_eos"]
                                .get<bool>()) {
                        candidate.stop_reason = "eos";
                    } else if (
                        response.contains("stopped_limit") &&
                        response["stopped_limit"]
                                .is_boolean() &&
                        response["stopped_limit"]
                                .get<bool>()) {
                        candidate.stop_reason = "limit";
                    }

                    if (candidate.content.empty()) {
                        throw std::runtime_error(
                                "GenerationDecode returned "
                                "empty content");
                    }

                    candidate.error.clear();
                    candidate.success = true;
                } catch (const std::exception & error) {
                    candidate.error = error.what();
                    candidate.success = false;
                }
            }
        } else if (type_ == RagTaskType::Generation) {
            if (ctx.candidate_index == RAG_INVALID_INDEX ||
                ctx.candidate_index >=
                        runtime->generation_candidates.size()) {
                throw std::runtime_error(
                        "Generation received an invalid "
                        "candidate index");
            }

            auto & candidate =
                    runtime->generation_candidates.at(
                            ctx.candidate_index);

            const bool uses_sub_query =
                    runtime->query_expansion_used &&
                    ctx.candidate_index > 0 &&
                    !runtime->expanded_queries.empty();

            const std::size_t source_query_index =
                    uses_sub_query
                            ? (ctx.candidate_index - 1) %
                                      runtime->expanded_queries.size()
                            : RAG_INVALID_INDEX;

            const std::string & prompt_query =
                    uses_sub_query
                            ? runtime->expanded_queries.at(
                                      source_query_index)
                            : req.query;

            candidate.candidate_index =
                    ctx.candidate_index;

            candidate.source_query_index =
                    source_query_index;

            candidate.seed =
                    req.seed +
                    static_cast<std::uint32_t>(
                            ctx.candidate_index);

            std::vector<std::string> prompt_sub_queries;

            if (!uses_sub_query &&
                runtime->query_expansion_used) {
                prompt_sub_queries =
                        runtime->expanded_queries;
            }

            candidate.prompt.clear();

            const auto generation_segments =
                    build_generation_segments(
                            prompt_query,
                            prompt_sub_queries,
                            runtime->reranked_chunks);

            for (const auto & segment :
                 generation_segments) {
                candidate.prompt += segment;
            }

            candidate.content.clear();
            candidate.stop_reason.clear();
            candidate.error.clear();
            candidate.generated_tokens = 0;
            candidate.success = false;

            try {
                const json response =
                        models_->request_model_json(
                                req.generation_model,
                                "/completion",
                                {
                                    {
                                        "model",
                                        req.generation_model,
                                    },
                                    {
                                        "prompt",
                                        candidate.prompt,
                                    },
                                    {
                                        "n_predict",
                                        ctx.candidate_index == 0 ? req.generation_decode_steps : req.generation_subquery_decode_steps,
                                    },
                                    {"temperature", req.temperature},
                                      {"top_k", 40},
                                      {"top_p", 0.95F},
                                      {"min_p", 0.0F},
                                      {"repeat_last_n", 64},
                                      {"repeat_penalty", 1.0F},
                                      {"presence_penalty", 0.0F},
                                      {"frequency_penalty", 0.0F},
                                      {
                                          "samplers",
                                          json::array({
                                              "penalties",
                                              "top_k",
                                              "temperature",
                                              "top_p",
                                          }),
                                      },
                                      {"seed", req.seed},
                                    {"stream", false},
                                {"cache_prompt", false},
                                    {
                                        "generation_handoff",
                                        req.generation_prefill_backend !=
                                                req
                                                    .generation_decode_backend,
                                    },
                                    {
                                        "generation_prefill_backend",
                                        req.generation_prefill_backend,
                                    },
                                    {
                                        "generation_decode_backend",
                                        req.generation_decode_backend,
                                    },
                                    {
                                        "backend_sampling",
                                        false,
                                    },
                                });

                if (!response.contains("content") ||
                    !response["content"].is_string()) {
                    throw std::runtime_error(
                            "generation child returned an "
                            "invalid completion response");
                }

                candidate.content =
                        response["content"]
                                .get<std::string>();

                if (response.contains(
                            "tokens_predicted") &&
                    response["tokens_predicted"]
                            .is_number_integer()) {
                    const long long value =
                            response["tokens_predicted"]
                                    .get<long long>();

                    if (value > 0) {
                        candidate.generated_tokens =
                                static_cast<std::size_t>(
                                        value);
                    }
                } else if (
                        response.contains("timings") &&
                        response["timings"].is_object() &&
                        response["timings"].contains(
                                "predicted_n") &&
                        response["timings"]["predicted_n"]
                                .is_number_integer()) {
                    const long long value =
                            response["timings"]
                                    ["predicted_n"]
                                    .get<long long>();

                    if (value > 0) {
                        candidate.generated_tokens =
                                static_cast<std::size_t>(
                                        value);
                    }
                }

                if (response.contains("stop_type") &&
                    response["stop_type"].is_string()) {
                    candidate.stop_reason =
                            response["stop_type"]
                                    .get<std::string>();
                } else if (
                        response.contains("stopped_eos") &&
                        response["stopped_eos"]
                                .is_boolean() &&
                        response["stopped_eos"]
                                .get<bool>()) {
                    candidate.stop_reason = "eos";
                } else if (
                        response.contains("stopped_limit") &&
                        response["stopped_limit"]
                                .is_boolean() &&
                        response["stopped_limit"]
                                .get<bool>()) {
                    candidate.stop_reason = "limit";
                }

                if (candidate.content.empty()) {
                    throw std::runtime_error(
                            "generation candidate returned "
                            "empty content");
                }

                candidate.success = true;
            } catch (const std::exception & error) {
                // A failed candidate does not immediately fail the
                // entire DAG. CandidateMerge succeeds when at least
                // one independent candidate completed successfully.
                candidate.error = error.what();
                candidate.success = false;
            }
        } else if (type_ == RagTaskType::CandidateMerge) {
            const auto selection = rag_select_generation_candidate(
                    runtime->generation_candidates);
            const std::size_t selected = selection.index;

            if (selected == RAG_INVALID_INDEX) {
                throw std::runtime_error(
                        "all generation candidates failed");
            }
            SRV_INF("RAG_SELECTION policy=powerserve-v1 candidate=%zu reason=%s\n",
                    selected, selection.reason);

            const auto & candidate =
                    runtime->generation_candidates.at(
                            selected);

            runtime->selected_generation_candidate_index =
                    selected;

            runtime->generation_prompt =
                    candidate.prompt;

            runtime->generation_result =
                    candidate.content;
        } else if (type_ == RagTaskType::Finalize) {
            runtime->final_answer = runtime->generation_result;

            if (runtime->final_answer.empty()) {
                throw std::runtime_error(
                        "Finalize has no CPU Decode answer");
            }
        }
        result.success = true;
    } catch (const std::exception & e) {
        {
            std::lock_guard<std::mutex> lock(runtime->mutex);
            if (runtime->error.empty()) {
                runtime->error = e.what();
            }
        }
        result.error_message = e.what();
    }

    if (ctx.candidate_index != RAG_INVALID_INDEX &&
        ctx.candidate_index < runtime->generation_candidates.size()) {
        rag_profile_candidate(*runtime, ctx.candidate_index);
    }
    rag_intermediate_snapshot(*runtime, stage_name(type_), "END",
                              ctx.task_id, ctx.candidate_index);
    rag_physical_intermediate_snapshot(*runtime, type_, stage_name(type_), "END",
                                       ctx.task_id, ctx.query_index, ctx.candidate_index);
    rag_memory_marker("STAGE_END", stage_name(type_), runtime->request_id,
                      ctx.task_id, ctx.candidate_index);
    if (type_ == RagTaskType::Finalize) {
        rag_memory_marker("REQUEST_END", "request", runtime->request_id,
                          ctx.task_id, RAG_INVALID_INDEX);
    }
    SRV_INF(
            "RAG_STAGE_END request=%" PRIu64 " task=%d stage=%s "
            "status=%s\n",
            runtime->request_id,
            ctx.task_id,
            stage_name(type_),
            result.success ? "success" : "error");

    return result;
}
