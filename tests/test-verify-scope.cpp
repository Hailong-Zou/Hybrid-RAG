#include "server-verify-scope.h"
#include <atomic>
#include <cassert>
#include <cstdio>
#include <thread>
#include <vector>

// The standalone race test links the actual budget TLS module. The diagnostic
// toggle is mocked here; the full sanitizer Executor test uses its real version.
static thread_local bool trace_enabled;
bool ggml_cpu_rag_verify_trace(bool enabled) {
    const bool previous=trace_enabled; trace_enabled=enabled; return previous;
}
int main() {
    char contexts[4];
    unsetenv("LLAMA_RAG_CPU_VERIFY_THREADS");
    assert(server_cpu_verify_threads()==4);
    for(const char * bad: {"", "1", "0", "5", "2x", " 3", "-1"}) {
        setenv("LLAMA_RAG_CPU_VERIFY_THREADS",bad,1);
        bool threw=false;
        try { server_verify_scope s(&contexts[0],true); } catch(const std::invalid_argument &) { threw=true; }
        assert(threw && ggml_cpu_rag_verify_threads(&contexts[0])==0);
    }
    setenv("LLAMA_RAG_CPU_VERIFY_THREADS","3",1);
    std::atomic<bool> cancel{false};
    std::vector<std::thread> workers;
    for(int i=0;i<4;++i) workers.emplace_back([&,i] {
        for(int n=0;n<10000;++n) {
            assert(ggml_cpu_rag_verify_threads(&contexts[i])==0);
            const auto old=ggml_cpu_rag_verify_enter(&contexts[i],2+i%3);
            assert(ggml_cpu_rag_verify_threads(&contexts[i])==2+i%3);
            assert(ggml_cpu_rag_verify_threads(&contexts[(i+1)%4])==0);
            {
                server_verify_scope inner(&contexts[(i+1)%4],true);
                assert(ggml_cpu_rag_verify_threads(&contexts[(i+1)%4])==3);
                assert(ggml_cpu_rag_verify_threads(&contexts[i])==0);
                assert(trace_enabled);
                { server_verify_scope ordinary(&contexts[(i+1)%4],false); assert(!trace_enabled); assert(ggml_cpu_rag_verify_threads(&contexts[(i+1)%4])==0); }
                assert(trace_enabled && ggml_cpu_rag_verify_threads(&contexts[(i+1)%4])==3);
                try { server_verify_scope failing(&contexts[i],true); throw 1; } catch(int) {}
                assert(ggml_cpu_rag_verify_threads(&contexts[(i+1)%4])==3);
            }
            assert(!trace_enabled);
            assert(ggml_cpu_rag_verify_threads(&contexts[i])==2+i%3);
            ggml_cpu_rag_verify_leave(old);
            assert(ggml_cpu_rag_verify_threads(&contexts[i])==0);
        }
        try { server_verify_scope cancelled(&contexts[i],true); while(!cancel.load()) std::this_thread::yield(); throw 2; } catch(int) {}
        assert(!trace_enabled && ggml_cpu_rag_verify_threads(&contexts[i])==0);
    });
    cancel=true;
    for(auto & worker:workers) worker.join();
    puts("PASS verify TLS: four independent budgets, nesting, exception/cancel unwind, invalid config, no leakage");
}
