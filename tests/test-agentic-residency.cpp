#include "server-agentic-residency.h"
#include <iostream>
#include <atomic>
#include <thread>
#include <memory>

using namespace agentic_residency;
static int count = 0;
void check(bool ok) { ++count; if (!ok) throw std::runtime_error("residency check failed"); }
template<class F> void reject(F f) {
    bool failed = false;
    try { f(); } catch (const std::exception &) { failed = true; }
    check(failed);
}
struct fixture {
    memory mem{10000, 9000};
    std::map<std::string, profile> profiles{{"embedding",{500,700,true,true}},
        {"planner",{1200,1500,true,true}}, {"reranker",{1400,1600,true,true}}, {"generation",{1700,1900,true,true}}};
    std::map<std::string,int> loads, unloads;
    bool fail_load = false, fail_read = false;
    std::unique_ptr<manager> policy;
    fixture() {
        policy.reset(new manager(2500,200,profiles,{"planner","reranker","embedding","generation"},
            [&] { if (fail_read) throw std::runtime_error("read fault"); return mem; },
            [&](const std::string & m) { ++loads[m]; if (fail_load) throw std::runtime_error("load fault"); mem.available -= profiles.at(m).resident; },
            [&](const std::string & m) { ++unloads[m]; if (!fail_load) mem.available += profiles.at(m).resident; }));
    }
};
int main() {
    {
        fixture f;
        f.policy->ensure("embedding");
        for (int i=0;i<5;++i) f.policy->ensure("embedding");
        check(f.loads["embedding"]==1);
        f.policy->ensure("planner");
        check(f.unloads["embedding"]==0);
        f.policy->release("planner","planner_done");
        f.policy->ensure("reranker");
        check(f.unloads["embedding"]==0);
        f.policy->release_all("retrieval_complete");
        f.policy->ensure("generation");
        f.policy->release_all("done");
        check(f.mem.available==10000);
        f.policy->release_all("idempotent");
        check(f.unloads["generation"]==1);
    }
    {
        fixture f;f.policy->ensure("embedding");f.policy->ensure("planner");
        f.policy->ensure("reranker");
        check(f.unloads["planner"]==1 && f.unloads["embedding"]==0);
        f.policy->release_all("done");
    }
    {
        fixture f;f.policy->ensure("reranker");f.policy->ensure("embedding");
        check(f.loads["embedding"]==1);
        f.policy->release_all("done");
    }
    {
        fixture f;f.mem.available=8000;
        reject([&]{f.policy->ensure("embedding");});check(f.loads.empty());
    }
    {
        fixture f;f.mem.available=7400;
        reject([&]{f.policy->ensure("embedding");});check(f.loads.empty());
    }
    {
        fixture f;--f.mem.swap_free;
        reject([&]{f.policy->ensure("embedding");});check(f.loads.empty());
    }
    {
        fixture f;reject([&]{f.policy->ensure("unknown");});check(f.loads.empty());
    }
    {
        fixture f;f.fail_load=true;
        reject([&]{f.policy->ensure("embedding");});check(f.unloads["embedding"]==1);
    }
    {
        fixture f;f.policy->ensure("embedding");f.fail_read=true;
        reject([&]{f.policy->ensure("embedding");});f.policy->release_all("read_fault_cleanup");
        check(f.unloads["embedding"]==1);
    }
    {
        fixture f;
        std::thread a([&]{f.policy->ensure("reranker");});
        std::thread b([&]{f.policy->ensure("reranker");});a.join();b.join();
        check(f.loads["reranker"]==1);f.policy->release_all("done");
    }
    {
        memory m{10000,9000};int loads=0;
        manager p(2500,200,{{"unverified",{0,0,false}}},{},[&]{return m;},
            [&](const std::string&){++loads;},[](const std::string&){});
        reject([&]{p.ensure("unverified");});check(loads==0);
    }
    {
        fixture f;f.policy->ensure("embedding");
        f.mem.available=7800;
        reject([&]{f.policy->ensure("generation");});check(f.loads["generation"]==0);
        f.policy->release_all("done");
    }
    {
        check(paging_scope_matches(true,"9"));
        check(paging_scope_matches(false,"0"));
        check(!paging_scope_matches(false,"7"));
        check(!paging_scope_matches(false,"9"));
        check(!paging_scope_matches(true,"0"));
    }
    {
        memory m{10000,9000}; int loads=0;
        manager p(2500,200,{{"load_only",{500,700,true,false}}},{},[&]{return m;},
            [&](const std::string&){++loads;},[](const std::string&){});
        reject([&]{p.ensure("load_only");}); check(loads==0);
    }
    {
        memory m{10000,9000}; int loads=0,unloads=0;
        manager p(2500,200,{{"embedding",{600,700,true,true}},
            {"dual_rerank",{1700,1800,true,true}}},{"embedding"},[&]{return m;},
            [&](const std::string & name){++loads; m.available-=name=="embedding"?600:1700;},
            [&](const std::string&){++unloads; m.available+=600;});
        p.ensure("embedding"); p.ensure("dual_rerank");
        check(unloads==1 && loads==2);
    }
    {
        memory m{10000,9000}; int loads=0,unloads=0;
        manager p(2500,200,{{"embedding",{600,700,true,true}},
            {"dual_rerank",{1700,1800,true,true}}},{"embedding"},[&]{return m;},
            [&](const std::string&){++loads; m.available-=600;},
            [&](const std::string&){++unloads;});
        p.ensure("embedding"); reject([&]{p.ensure("dual_rerank");});
        check(unloads==1 && loads==1);
    }
    {
        fixture f; f.policy->ensure("reranker"); f.mem.available=7800;
        reject([&]{f.policy->ensure("reranker");});
        f.policy->release_all("reserve_failure");
    }
    {
        memory m{10000,9000}; int loads=0;
        manager p(2500,200,{{"unqualified",{0,0,false,false}}},{},[&]{return m;},
            [&](const std::string&){++loads;},[](const std::string&){}, {},4000);
        p.ensure("unqualified");check(loads==1);
        m.available=7000;p.ensure("unqualified");check(loads==1);
        check(p.history().dump().find("BUDGET_WARNING")!=std::string::npos);
        m.available=5900;reject([&]{p.ensure("unqualified");});
        p.release_all("diagnostic_stop");
    }
    {
        memory m{10000,9000};
        reject([&]{manager p(2500,200,{}, {},[&]{return m;},[](const std::string&){},[](const std::string&){},{},5000000000ULL);});
    }
    std::cout << "PASS residency checks=" << count << "\n";
}
