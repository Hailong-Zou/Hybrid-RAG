#include "../ggml/src/ggml-cpu/rag-graph-gate.h"
#include <atomic>
#include <cassert>
#include <stdexcept>
#include <thread>
#include <vector>
#include <cstdio>
#include "../tools/server/server-decode-job.h"

struct fake_executor {
    rag_graph_gate & gate;
    std::shared_ptr<std::atomic<bool>> cancel;
    void set_graph_cancel(std::shared_ptr<std::atomic<bool>> flag) { cancel=std::move(flag); }
    void notify_graph_cancel() { gate.notify(); }
    int decode_next(int) {
        rag_graph_gate::permit p;
        if (!gate.acquire(p,[](void * d) { return static_cast<std::atomic<bool> *>(d)->load(); },cancel.get()))
            throw std::runtime_error("cancelled");
        return 1;
    }
};

int main() {
    for (unsigned k : {4u, 3u, 2u}) {
        rag_graph_gate gate(k);
        std::atomic<unsigned> count{0}, peak{0}, releases{0};
        std::vector<std::thread> threads;
        for (int c=0;c<4;++c) threads.emplace_back([&] {
            for (int g=0;g<100;++g) {
                try {
                    rag_graph_gate::permit p;
                    assert(gate.acquire(p,nullptr,nullptr));
                    unsigned n=++count, old=peak.load();
                    while (old<n && !peak.compare_exchange_weak(old,n)) {}
                    assert(n<=k);
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                    --count; ++releases;
                    if (g%7==0) throw std::runtime_error("graph failure");
                } catch (const std::runtime_error &) {}
            }
        });
        for (auto & t:threads) t.join();
        assert(gate.active()==0 && releases==400 && peak<=k);
        std::printf("K=%u acquired=released=400 peak=%u exception_release=PASS\n",k,peak.load());
    }
    for (bool shutdown : {false,true}) {
        rag_graph_gate gate(2);
        std::atomic<bool> cancelled{false}, done{false};
        {
            rag_graph_gate::permit a,b;
            assert(gate.acquire(a,nullptr,nullptr)); assert(gate.acquire(b,nullptr,nullptr));
            std::thread t([&] {
                rag_graph_gate::permit p;
                bool ok=gate.acquire(p,[](void * d){ return static_cast<std::atomic<bool> *>(d)->load(); },&cancelled);
                assert(!ok); done=true;
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            if (shutdown) gate.stop(); else { cancelled=true; gate.notify(); }
            t.join(); assert(done);
        }
        assert(gate.active()==0);
        std::printf("%s queued_wakeup=PASS active=0\n",shutdown?"shutdown":"cancel");
    }
    {
        rag_graph_gate gate(2);
        rag_graph_gate::permit a,b;
        assert(gate.acquire(a,nullptr,nullptr)); assert(gate.acquire(b,nullptr,nullptr));
        auto owner=std::make_shared<fake_executor>(fake_executor{gate,{}});
        std::weak_ptr<fake_executor> weak=owner;
        server_decode_job<fake_executor> job;
        job.submit(owner,32); owner.reset();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        job.cancel();
        std::optional<server_decode_job<fake_executor>::result> result;
        for (int i=0;i<100 && !result;++i) {
            result=job.poll(); std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        assert(result && result->cancelled && result->error && weak.expired());
        std::puts("existing_job_cancel_and_owner_release=PASS");
    }
}
