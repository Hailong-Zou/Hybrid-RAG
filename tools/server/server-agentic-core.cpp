#include "server-agentic-core.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace agentic_rag {
namespace {
std::string normalized(const std::string & s) {
    std::string result;
    for (unsigned char ch : s) {
        if (ch >= 128 || std::isalnum(ch)) {
            result.push_back(static_cast<char>(std::tolower(ch)));
        }
    }
    return result;
}

std::string valid_query(const json & value) {
    if (!value.is_string()) throw std::invalid_argument("Planner query must be a string");
    std::string s = value.get<std::string>();
    const auto begin = s.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) throw std::invalid_argument("Planner query is empty");
    s = s.substr(begin, s.find_last_not_of(" \t\r\n") - begin + 1);
    if (s.size() < 3 || s.size() > 256) throw std::invalid_argument("Planner query length is invalid");
    bool word = false;
    for (unsigned char ch : s) {
        if (ch < 32 || ch == 127) throw std::invalid_argument("Planner query contains control data");
        word = word || ch >= 128 || std::isalpha(ch);
    }
    const std::string key = normalized(s);
    const std::set<std::string> placeholders = {
        "querya", "queryb", "subquerya", "subqueryb", "query1", "query2", "todo", "none", "null"
    };
    if (!word || key.empty() || placeholders.count(key) || s.find("<think>") != std::string::npos) {
        throw std::invalid_argument("Planner query is not independently retrievable");
    }
    return s;
}

void validate_hit(const hit & h, std::size_t branch) {
    if (h.branch != branch || h.attempt > 16 || !std::isfinite(h.score) || h.text.empty()) {
        throw std::invalid_argument("Invalid evidence identity, score or text");
    }
}
} // namespace

json planner_schema() {
    const json item = {
        {"type", "object"}, {"additionalProperties", false},
        {"required", {"query", "alternative_query"}},
        {"properties", {
            {"query", {{"type", "string"}, {"minLength", 3}, {"maxLength", 256}}},
            {"alternative_query", {{"type", "string"}, {"minLength", 3}, {"maxLength", 256}}}
        }}
    };
    return {{"type", "object"}, {"additionalProperties", false},
            {"required", {"sub_queries"}}, {"properties", {
                {"sub_queries", {{"type", "array"}, {"minItems", 2}, {"maxItems", 2}, {"items", item}}}
            }}};
}

std::array<query, 2> parse_plan(const std::string & content) {
    const json parsed = json::parse(content);
    if (!parsed.is_object() || parsed.size() != 1 || !parsed.contains("sub_queries") ||
        !parsed["sub_queries"].is_array() || parsed["sub_queries"].size() != 2) {
        throw std::invalid_argument("Planner must return exactly two structured sub_queries");
    }
    std::array<query, 2> plan;
    std::set<std::string> seen;
    for (std::size_t i = 0; i < 2; ++i) {
        const json & q = parsed["sub_queries"][i];
        if (!q.is_object() || q.size() != 2 || !q.contains("query") || !q.contains("alternative_query")) {
            throw std::invalid_argument("Planner query/alternative fields are required");
        }
        plan[i] = {valid_query(q["query"]), valid_query(q["alternative_query"])};
        for (const auto & text : {plan[i].primary, plan[i].alternative}) {
            if (!seen.insert(normalized(text)).second) throw std::invalid_argument("Duplicate Planner queries");
        }
    }
    return plan;
}

std::vector<evidence> aggregate(const std::array<std::vector<hit>, 2> & branches,
                                std::size_t selection_limit) {
    if (selection_limit < 2) throw std::invalid_argument("Select at least two evidence items");
    std::vector<evidence> items;
    for (std::size_t b = 0; b < 2; ++b) {
        for (const auto & h : branches[b]) {
            validate_hit(h, b);
            auto it = std::find_if(items.begin(), items.end(), [&](const evidence & e) { return e.text == h.text; });
            if (it == items.end()) {
                items.push_back({h.text, {h}, h.score, false});
            } else {
                it->sources.push_back(h);
                it->selection_score = std::max(it->selection_score, h.score);
            }
        }
    }
    std::stable_sort(items.begin(), items.end(), [](const evidence & a, const evidence & b) {
        return a.selection_score > b.selection_score;
    });
    std::size_t selected = 0;
    for (std::size_t b = 0; b < 2; ++b) {
        evidence * best = nullptr;
        double best_score = -std::numeric_limits<double>::infinity();
        for (auto & e : items) for (const auto & h : e.sources) {
            if (h.branch == b && h.score > best_score) { best = &e; best_score = h.score; }
        }
        if (best && !best->selected) { best->selected = true; ++selected; }
    }
    for (auto & e : items) if (!e.selected && selected < selection_limit) { e.selected = true; ++selected; }
    return items;
}

sufficiency assess(const std::array<std::vector<hit>, 2> & branches, double threshold) {
    if (!std::isfinite(threshold)) throw std::invalid_argument("Sufficiency threshold must be finite");
    sufficiency r;
    r.threshold = threshold;
    for (std::size_t b = 0; b < 2; ++b) for (const auto & h : branches[b]) {
        validate_hit(h, b);
        if (!r.branch_scores[b] || h.score > *r.branch_scores[b]) r.branch_scores[b] = h.score;
    }
    if (!r.branch_scores[0] || !r.branch_scores[1]) {
        r.weakest_branch = r.branch_scores[0] ? 1 : 0;
        r.reason = "at least one branch has no scored evidence";
        return r;
    }
    r.weakest_branch = *r.branch_scores[0] <= *r.branch_scores[1] ? 0 : 1;
    r.metric = std::min(*r.branch_scores[0], *r.branch_scores[1]);
    r.sufficient = *r.metric >= threshold;
    r.reason = r.sufficient ? "both branch maxima meet configured threshold" : "minimum branch maximum is below threshold";
    return r;
}

sufficiency assess_selected(const std::vector<evidence> & items, double threshold) {
    if (!std::isfinite(threshold)) throw std::invalid_argument("Sufficiency threshold must be finite");
    sufficiency r;
    r.threshold = threshold;
    r.metric_definition = "min_selected_evidence_selection_score";
    r.branch_selection_reason = "minimum selected evidence; lowest source score then branch ID; evidence ties keep aggregation order";
    for (std::size_t i = 0; i < items.size(); ++i) {
        const auto & e = items[i];
        if (!e.selected) continue;
        if (e.text.empty() || e.sources.empty() || !std::isfinite(e.selection_score) ||
            e.selection_score < 0 || e.selection_score > 1) {
            r.metric.reset(); r.minimum_evidence_index.reset(); r.weakest_branch = 0;
            r.reason = "invalid or missing selected evidence score, text or provenance";
            r.branch_selection_reason = "invalid selected evidence; deterministic fallback branch 0";
            return r;
        }
        double source_max = -std::numeric_limits<double>::infinity();
        const hit * owner = nullptr;
        for (const auto & h : e.sources) {
            if (h.branch > 1 || h.text != e.text || !std::isfinite(h.score) || h.score < 0 || h.score > 1) {
                r.metric.reset(); r.reason = "invalid selected evidence source"; r.weakest_branch = 0;
                return r;
            }
            source_max = std::max(source_max, h.score);
            if (!r.branch_scores[h.branch] || h.score > *r.branch_scores[h.branch]) r.branch_scores[h.branch] = h.score;
            if (!owner || h.score < owner->score || (h.score == owner->score && h.branch < owner->branch)) owner = &h;
        }
        if (source_max != e.selection_score) {
            r.metric.reset(); r.reason = "selected score disagrees with aggregation provenance"; r.weakest_branch = 0;
            return r;
        }
        if (!r.metric || e.selection_score < *r.metric) {
            r.metric = e.selection_score; r.minimum_evidence_index = i; r.weakest_branch = owner->branch;
        }
    }
    if (!r.metric) {
        r.reason = "no selected evidence";
        r.branch_selection_reason = "empty selection; deterministic fallback branch 0";
        return r;
    }
    r.sufficient = *r.metric >= threshold;
    r.reason = r.sufficient ? "all selected scores meet threshold" : "minimum selected score is below threshold";
    return r;
}

retry plan_retry_round(const std::array<query, 2> & plan, const sufficiency & result,
                       std::size_t initial_top_k, std::size_t document_count,
                       const std::string & current_query, std::size_t branch_retry_number) {
    if (branch_retry_number == 0 || branch_retry_number > 16) throw std::invalid_argument("Invalid retry number");
    auto r = plan_retry(plan, result, initial_top_k, document_count);
    if (normalized(r.query_text) == normalized(current_query)) r.query_text = plan[r.branch].primary;
    if (normalized(r.query_text) == normalized(current_query)) throw std::invalid_argument("Retry must change query");
    for (std::size_t i = 1; i < branch_retry_number; ++i) {
        r.top_k = r.top_k > document_count / 2 ? document_count : std::min(document_count, r.top_k * 2);
    }
    return r;
}

retry plan_retry(const std::array<query, 2> & plan, const sufficiency & result,
                 std::size_t initial_top_k, std::size_t document_count) {
    if (result.sufficient || result.weakest_branch > 1 || initial_top_k == 0 || document_count == 0) {
        throw std::invalid_argument("Invalid re-retrieval state");
    }
    const auto & q = plan[result.weakest_branch];
    if (normalized(q.primary) == normalized(q.alternative) || q.alternative.empty()) {
        throw std::invalid_argument("Re-retrieval must change the initial query");
    }
    const auto doubled = initial_top_k > document_count / 2 ? document_count : initial_top_k * 2;
    return {result.weakest_branch, q.alternative, std::min(document_count, doubled)};
}

json describe(const sufficiency & r) {
    json scores = json::array();
    for (const auto & s : r.branch_scores) scores.push_back(s ? json(*s) : json(nullptr));
    return {{"branch_scores", scores}, {"metric", r.metric ? json(*r.metric) : json(nullptr)},
            {"threshold", r.threshold}, {"sufficient", r.sufficient}, {"weakest_branch", r.weakest_branch},
            {"reason", r.reason}, {"metric_definition", r.metric_definition},
            {"minimum_evidence_index", r.minimum_evidence_index ? json(*r.minimum_evidence_index) : json(nullptr)},
            {"branch_selection_reason", r.branch_selection_reason},
            {"score_semantics", "backend relevance score; not a calibrated probability"}};
}

json describe(const std::vector<evidence> & items) {
    json result = json::array();
    for (const auto & e : items) {
        json sources = json::array();
        for (const auto & h : e.sources) sources.push_back({{"branch", h.branch}, {"attempt", h.attempt},
                {"document_index", h.document_index}, {"rank", h.rank}, {"score", h.score}, {"query", h.query_text}});
        result.push_back({{"text", e.text}, {"selection_score", e.selection_score},
                {"selected", e.selected}, {"sources", sources}});
    }
    return result;
}
} // namespace agentic_rag
