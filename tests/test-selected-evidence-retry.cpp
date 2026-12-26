#include "server-agentic-workflow.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
using namespace agentic_rag;
static int checks = 0;
static void check(bool b) { ++checks; if (!b) throw std::runtime_error("selected retry test failed: " + std::to_string(checks)); }
template<class F> static void rejects(F f) { ++checks;try { f(); } catch (const std::exception &) { return; } throw std::runtime_error("expected failure"); }
struct mock {
    agentic_model_services s;
    std::atomic<int> active{0}, peak{0}, reranker_unloads{0}, prepared{0};
    std::array<int,2> calls{};
    int drafts = 0, generated = 0;
    bool improve = false, invalid = false, missing = false, empty = false, fail = false, cancelled = false;
    bool synchronize = false;
    std::mutex mutex;
    mock() {
        s.call = [&](const std::string &, const std::string & path, const json &) -> json {
            if (path == "/apply-template") return {{"prompt","planner"}};
            ++drafts;
            return {{"stop_type","eos"},{"content",R"({"sub_queries":[{"query":"Alpha primary facts","alternative_query":"Alpha alternative facts"},{"query":"Beta primary facts","alternative_query":"Beta alternative facts"}]})"}};
        };
        s.embeddings = [](const std::string &, const std::vector<std::string> &) {return std::vector<std::vector<float>>{{1.F}};};
        s.cancelled = [&] {return cancelled;};
        s.prepare_rerank = [&](const std::string &) {++prepared;};
        s.unload = [&](const std::string & m) { if (m=="rank") {if (active.load()) throw std::runtime_error("unload while active"); ++reranker_unloads;} };
        s.rerank = [&](const std::string &, const std::string & q, const std::vector<std::string> &, std::size_t) -> json {
            const int b=q.find("Alpha")!=std::string::npos?0:1;
            const int now=++active; int old=peak.load();while(now>old && !peak.compare_exchange_weak(old,now)) {}
            int n;
            {std::lock_guard<std::mutex> lock(mutex);n=++calls[b];}
            if (synchronize && n==1) {
                const auto limit=std::chrono::steady_clock::now()+std::chrono::seconds(2);
                while(active.load()<2 && peak.load()<2 && std::chrono::steady_clock::now()<limit) std::this_thread::yield();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2)); --active;
            if (fail && b==0) throw std::runtime_error("injected rank failure");
            if (missing) return json::array({{{"index",0}}});
            if (empty) return json::array();
            return json::array({{{"index", b}, {"relevance_score", invalid ? 1.2 : (b==0 ? .9 : (improve && n>=3 ? .8 : .2))}}});
        };
        s.legacy = [&](const RagTaskContext & ctx) {
            auto & r=*static_cast<RagRequestRuntime*>(ctx.runtime);RagTaskResult z;z.success=true;
            if (ctx.type==RagTaskType::DocumentEmbedding) {r.chunks={"alpha evidence","beta evidence"};r.document_embeddings={{1.F},{1.F}};}
            if (ctx.type==RagTaskType::GenerationPrefill) {r.generation_candidates[0].prefill_success=true;}
            if (ctx.type==RagTaskType::GenerationDecode) {++generated;auto & c=r.generation_candidates[0];c.success=true;c.generated_tokens=1;c.content="answer";c.stop_reason="eos";}
            return z;
        };
    }
};
static json body() {return {{"doc","unaltered document"},{"query","Which facts?"},{"generation_model","gen"},{"embedding_model","emb"},{"rerank_model","rank"},{"planner_model","planner"},{"memory_mode","unrestricted"},{"max_tokens",32},{"top_k",2},{"top_n",2},{"sufficiency_threshold",.5}};}
int main() {
    std::array<std::vector<hit>,2> h;
    h[0]={{0,0,0,0,.9,"q","shared"},{0,0,1,1,.4,"q","tail"}};
    h[1]={{1,0,0,0,.8,"q","shared"}};
    auto e=aggregate(h,2);auto d=assess_selected(e,.5);
    check(!d.sufficient && *d.metric==.4 && d.weakest_branch==0);
    check(assess(h,.5).sufficient);
    e.back().selected=false;d=assess_selected(e,.9);check(d.sufficient && *d.metric==.9 && d.weakest_branch==1);
    e.front().sources[1].score=.9;check(assess_selected(e,.9).weakest_branch==0);
    e.front().selection_score=std::numeric_limits<double>::quiet_NaN();check(!assess_selected(e,-1).sufficient);
    e=aggregate(h,2);e.front().sources.clear();check(!assess_selected(e,-1).sufficient);
    check(!assess_selected({},-1).sufficient);
    e=aggregate(h,2);e.front().selection_score=1.5;check(!assess_selected(e,-1).sufficient);
    e=aggregate(h,2);e.front().selection_score=.89;check(!assess_selected(e,-1).sufficient);
    rejects([&] {assess_selected(e,std::numeric_limits<double>::infinity());});
    {
        mock f;auto r=run_agentic_workflow(body(),f.s);
        check(r["re_retrieval_count"]==3 && r["retry_limit_reached"]==true && r["sufficiency"].size()==4);
        check(f.calls[0]==1 && f.calls[1]==4 && f.drafts==1 && f.generated==1);
        check(r["retry_history"][0]["query"]=="Beta alternative facts" && r["retry_history"][1]["query"]=="Beta primary facts");
        check(r["retry_history"][2]["query"]=="Beta alternative facts");
        check(r["evidence"].size()==2 && r["evidence"][0]["sources"].size()==1 && r["evidence"][1]["sources"].size()==1);
        check(r["evidence"][0]["sources"][0]["attempt"]==0 && r["evidence"][1]["sources"][0]["attempt"]==3);
        std::set<int> ids;for(const auto & n:r["nodes"]) ids.insert(n["id"].get<int>());check(ids.size()==r["nodes"].size());
    }
    {mock f;f.improve=true;auto r=run_agentic_workflow(body(),f.s);check(r["re_retrieval_count"]==2 && !r["retry_limit_reached"].get<bool>() && !r["low_confidence"].get<bool>());}
    {mock f;auto b=body();b["max_retrieval_retries"]=0;auto r=run_agentic_workflow(b,f.s);check(r["re_retrieval_count"]==0 && r["retry_limit_reached"]==true);}
    {mock f;f.empty=true;auto r=run_agentic_workflow(body(),f.s);check(r["evidence"].empty() && r["re_retrieval_count"]==3 && r["low_confidence"]==true);}
    for(auto value:{json(-1),json(17),json(1.5),json("3")}) {mock f;auto b=body();b["max_retrieval_retries"]=value;rejects([&]{run_agentic_workflow(b,f.s);});check(f.generated==0);}
    {mock f;f.invalid=true;rejects([&]{run_agentic_workflow(body(),f.s);});check(f.generated==0);}
    {mock f;f.missing=true;rejects([&]{run_agentic_workflow(body(),f.s);});check(f.generated==0);}
    {mock f;f.cancelled=true;rejects([&]{run_agentic_workflow(body(),f.s);});check(f.generated==0);}
    {mock f;auto b=body();b["sufficiency_threshold"]=-1;b["reranking_parallel"]=true;auto r=run_agentic_workflow(b,f.s);check(!r["reranking_parallel"]["enabled"].get<bool>() && f.peak==1);}
    {mock f;f.s.rerank_parallel_safe=true;f.synchronize=true;auto b=body();b["memory_mode"]="constrained";b["sufficiency_threshold"]=-1;b["reranking_parallel"]=true;auto r=run_agentic_workflow(b,f.s);check(r["reranking_parallel"]["enabled"]==true && f.peak==2 && f.prepared==1 && f.reranker_unloads==1);check(f.active==0 && r["nodes"].size()==13);}
    {mock f;f.s.rerank_parallel_safe=true;f.synchronize=true;f.fail=true;auto b=body();b["reranking_parallel"]=true;rejects([&]{run_agentic_workflow(b,f.s);});check(f.active==0 && f.generated==0);}
    std::cout<<"selected-evidence-retry: "<<checks<<" checks passed\n";
}
