#include "server-init-job.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <thread>

struct handoff { int token = 42; };
struct executor {
    static inline std::atomic<int> live{0}, begins{0}, entered{0}, active{0}, peak{0};
    std::shared_ptr<std::atomic<bool>> cancel;
    bool fail = false;
    int delay = 20;
    std::shared_ptr<std::atomic<bool>> hold;
    executor() { ++live; }
    ~executor() { --live; }
    void set_graph_cancel(std::shared_ptr<std::atomic<bool>> flag) { cancel = flag; }
    int begin(const handoff & h) {
        ++begins; ++entered;
        const int n = ++active;
        int old = peak.load(); while (old < n && !peak.compare_exchange_weak(old, n)) {}
        while (hold && hold->load() && !cancel->load()) std::this_thread::yield();
        for (int i = 0; i < delay && !cancel->load(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        --active;
        if (fail) throw std::runtime_error("fixture init failure");
        return h.token;
    }
};
using job = server_init_job<executor, handoff>;

static job::result collect(job & j, bool & busy) {
    const auto deadline = job::clock::now() + std::chrono::seconds(5);
    while (job::clock::now() < deadline) {
        if (auto r = j.poll(busy)) return std::move(*r);
        std::this_thread::yield();
    }
    throw std::runtime_error("fixture timed out");
}

int main() {
    {
        bool busy = false;
        job j;
        auto hold = std::make_shared<std::atomic<bool>>(true);
        j.queue([hold] { auto e = std::make_shared<executor>(); e->hold = hold; return e; }, std::make_shared<handoff>());
        assert(j.start(busy));
        while (executor::active.load() == 0) std::this_thread::yield();
        auto other = std::async(std::launch::async, [] { return 123; });
        assert(other.get() == 123 && executor::active.load() == 1);
        assert(!j.poll(busy));
        hold->store(false);
        auto r = collect(j, busy); assert(!r.error);
        puts("PASS deterministic ready-future collection while initializer is blocked");
    }
    {
        bool busy = false;
        std::array<job, 4> jobs;
        for (auto & j : jobs) j.queue([] { return std::make_shared<executor>(); }, std::make_shared<handoff>());
        for (auto & j : jobs) {
            assert(j.start(busy));
            for (auto & other : jobs) assert(!other.start(busy));
            auto independent = std::async(std::launch::async, [] { return 17; });
            assert(independent.get() == 17); // control loop remains runnable during begin
            auto r = collect(j, busy);
            assert(!busy && !r.error && j.current(r) && r.owner && r.token == 42);
        }
        assert(executor::begins == 5 && executor::peak == 1);
        puts("PASS four queued jobs: one in flight, begin once, independent future collect");
    }
    {
        bool busy = false;
        job j;
        auto h = std::make_shared<handoff>(); std::weak_ptr<handoff> weak = h;
        j.queue([] { return std::make_shared<executor>(); }, h);
        h.reset(); assert(!weak.expired());
        j.cancel(); auto r = collect(j, busy);
        assert(r.cancelled && !r.owner && !j.current(r) && weak.expired());
        const auto stale = r;
        j.queue([] { auto e = std::make_shared<executor>(); e->fail = true; return e; }, std::make_shared<handoff>());
        assert(!j.current(stale)); assert(j.start(busy));
        r = collect(j, busy); assert(r.error && !busy);
        r.owner.reset();
        puts("PASS queued cancellation, handoff ownership, stale generation, failure collection");
    }
    {
        bool busy = false;
        job j;
        std::atomic<bool> begin_started{false};
        j.queue([] { auto e = std::make_shared<executor>(); e->delay = 1000; return e; },
                std::make_shared<handoff>(), [&](const char * e, uint64_t) {
                    if (std::string(e) == "INIT_BEGIN_START") begin_started = true;
                });
        assert(j.start(busy));
        while (!begin_started.load()) std::this_thread::yield();
        j.cancel_and_drain(); busy = false; // owner teardown is main-loop serialized
        assert(!j.pending() && executor::active == 0 && executor::live == 0);
        j.queue([] { return std::make_shared<executor>(); }, std::make_shared<handoff>());
        assert(j.start(busy)); auto r = collect(j, busy); assert(!r.error && !r.cancelled);
        puts("PASS running cancellation, drain before model release, slot reuse");
    }
    {
        bool busy = false;
        job j;
        j.queue([]() -> std::shared_ptr<executor> { throw std::runtime_error("constructor failed"); }, std::make_shared<handoff>());
        assert(j.start(busy)); auto r = collect(j, busy);
        assert(r.error && !r.owner && !busy);
        puts("PASS constructor exception");
    }
    assert(executor::live == 0 && executor::active == 0);
    puts("PASS no leaked workers or executors");
}
