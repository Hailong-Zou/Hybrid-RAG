#pragma once

#include <nlohmann/json.hpp>
#include <array>
#include <cstddef>
#include <optional>
#include <limits>
#include <string>
#include <vector>

namespace agentic_rag {
using json = nlohmann::ordered_json;

struct query {
    std::string primary;
    std::string alternative;
};

struct hit {
    std::size_t branch = 0;
    std::size_t attempt = 0;
    std::size_t document_index = 0;
    std::size_t rank = 0;
    double score = 0;
    std::string query_text;
    std::string text;
};

struct evidence {
    std::string text;
    std::vector<hit> sources;
    double selection_score = std::numeric_limits<double>::quiet_NaN();
    bool selected = false;
};

struct sufficiency {
    std::array<std::optional<double>, 2> branch_scores;
    std::optional<double> metric;
    double threshold = 0;
    bool sufficient = false;
    std::size_t weakest_branch = 0;
    std::string reason;
    std::string metric_definition = "min_branch_maxima";
    std::optional<std::size_t> minimum_evidence_index;
    std::string branch_selection_reason;
};

struct retry {
    std::size_t branch = 0;
    std::string query_text;
    std::size_t top_k = 0;
};

json planner_schema();
std::array<query, 2> parse_plan(const std::string & content);
std::vector<evidence> aggregate(const std::array<std::vector<hit>, 2> & branches,
                                std::size_t selection_limit);
sufficiency assess(const std::array<std::vector<hit>, 2> & branches,
                   double threshold);
sufficiency assess_selected(const std::vector<evidence> & items, double threshold);
retry plan_retry_round(const std::array<query, 2> & plan, const sufficiency & result,
                       std::size_t initial_top_k, std::size_t document_count,
                       const std::string & current_query, std::size_t branch_retry_number);
retry plan_retry(const std::array<query, 2> & plan, const sufficiency & result,
                 std::size_t initial_top_k, std::size_t document_count);
json describe(const sufficiency & result);
json describe(const std::vector<evidence> & items);
} // namespace agentic_rag
