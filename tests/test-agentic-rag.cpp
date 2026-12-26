#include "server-agentic-core.h"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace agentic_rag;
static int tests = 0;
static void check(bool condition) { ++tests; if (!condition) throw std::runtime_error("test failed"); }
template<class F> static void rejects(F f) {
    ++tests; try { f(); } catch (const std::exception &) { return; }
    throw std::runtime_error("invalid input accepted");
}
int main() {
    const std::string text = R"({"sub_queries":[{"query":"OpenAI safety choices","alternative_query":"OpenAI alignment priorities"},{"query":"OpenAI commercial choices","alternative_query":"OpenAI business strategy"}]})";
    const auto plan = parse_plan(text);
    check(plan[0].primary == "OpenAI safety choices");
    check(plan[1].alternative == "OpenAI business strategy");
    check(planner_schema()["properties"]["sub_queries"]["maxItems"] == 2);
    rejects([] { parse_plan("not JSON"); });
    rejects([] { parse_plan("{}"); });
    rejects([] { parse_plan(R"({"sub_queries":[]})"); });
    rejects([] { parse_plan(R"({"sub_queries":[{"query":"   ","alternative_query":"valid search text"},{"query":"other search text","alternative_query":"another query"}]})"); });
    rejects([] { parse_plan(R"({"sub_queries":[{"query":"hello world","alternative_query":"HELLO-WORLD"},{"query":"other search text","alternative_query":"another query"}]})"); });
    rejects([] { parse_plan(R"({"sub_queries":[{"query":"query A","alternative_query":"valid search text"},{"query":"other search text","alternative_query":"another query"}]})"); });
    rejects([] { parse_plan(R"({"sub_queries":[{"query":"12345","alternative_query":"valid search text"},{"query":"other search text","alternative_query":"another query"}]})"); });
    rejects([] { parse_plan(R"({"sub_queries":[{"query":"line\nbreak","alternative_query":"valid search text"},{"query":"other search text","alternative_query":"another query"}]})"); });
    std::array<std::vector<hit>, 2> branches;
    branches[0] = {{0,0,0,0,0.8,"question a","shared evidence"}, {0,0,1,1,0.4,"question a","second evidence"}};
    branches[1] = {{1,0,2,0,0.7,"question b","shared evidence"}, {1,0,3,1,0.6,"question b","third evidence"}};
    auto items = aggregate(branches, 2);
    check(items.size() == 3);
    check(items[0].sources.size() == 2);
    check(items[0].sources[0].document_index == 0 && items[0].sources[1].document_index == 2);
    check(items[0].sources[0].score == 0.8 && items[0].sources[1].score == 0.7);
    check(items[0].selected);
    auto s = assess(branches, 0.65);
    check(s.sufficient && *s.metric == 0.7 && s.weakest_branch == 1);
    s = assess(branches, 0.75);
    check(!s.sufficient && s.weakest_branch == 1);
    const auto retry = plan_retry(plan, s, 20, 35);
    check(retry.branch == 1 && retry.query_text == plan[1].alternative && retry.top_k == 35);
    const auto full_retry = plan_retry(plan, s, 20, 10);
    check(full_retry.query_text != plan[1].primary && full_retry.top_k == 10);
    branches[1].push_back({1,1,4,0,0.9,retry.query_text,"new evidence"});
    check(assess(branches, 0.75).sufficient);
    check(!assess(branches, 0.95).sufficient);
    check(describe(aggregate(branches, 2))[0].contains("sources"));
    branches[0].clear();
    s = assess(branches, 0.5);
    check(!s.sufficient && !s.metric && s.weakest_branch == 0);
    rejects([&] { aggregate(branches, 1); });
    rejects([&] { assess(branches, std::numeric_limits<double>::quiet_NaN()); });
    branches[1][0].score = std::numeric_limits<double>::infinity();
    rejects([&] { aggregate(branches, 2); });
    rejects([&] { assess(branches, 0.5); });
    branches[1][0].score = 0.5;branches[1][0].branch = 0;
    rejects([&] { aggregate(branches, 2); });
    rejects([&] { plan_retry(plan, s, 0, 10); });
    std::cout << "agentic-core: " << tests << " checks passed\n";
}
