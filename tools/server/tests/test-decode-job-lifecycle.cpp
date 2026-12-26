#include "server-decode-job.h"
#include <cassert>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <thread>
struct gate {
    std::mutex mutex; std::condition_variable cv; bool entered=false, finish=false;
    void wait_entered() { std::unique_lock<std::mutex> lock(mutex); cv.wait(lock,[&]{return entered;}); }
    void open() { std::lock_guard<std::mutex> lock(mutex); finish=true;cv.notify_all(); }
};
struct executor {
    std::shared_ptr<gate> g; bool fail=false;
    int decode_next(int budget) {
        if(g) {std::unique_lock<std::mutex> lock(g->mutex);g->entered=true;g->cv.notify_all();g->cv.wait(lock,[&]{return g->finish;});}
        if(fail) throw std::runtime_error("injected job exception");
        return budget+100;
    }
};
using job=server_decode_job<executor>;
job::result await(job & j) {
    for(int i=0;i<2000;++i) {if(auto r=j.poll())return *r;std::this_thread::sleep_for(std::chrono::milliseconds(1));}
    throw std::runtime_error("job poll timeout");
}
int main() {
    job j;auto e=std::make_shared<executor>();
    j.submit(e,5);auto normal=await(j);assert(normal.token==105&&j.current(normal));
    auto g=std::make_shared<gate>();e->g=g;j.submit(e,7);g->wait_entered();
    bool duplicate=false;try{j.submit(e,8);}catch(const std::logic_error &){duplicate=true;}assert(duplicate);
    j.cancel();assert(j.pending());g->open();auto cancelled=await(j);assert(cancelled.cancelled&&!j.current(cancelled));
    j.cancel_and_drain();assert(!j.current(normal));e->g.reset();j.submit(e,9);auto reused=await(j);assert(reused.token==109&&j.current(reused));
    e->fail=true;j.submit(e,1);auto failed=await(j);assert(failed.error);e->fail=false;
    for(int i=0;i<10;++i){j.cancel_and_drain();j.submit(e,i);auto r=await(j);assert(r.token==100+i&&j.current(r)&&!j.current(reused));}
    // The worker retains its executor. Unload waits before releasing the model owner.
    g=std::make_shared<gate>();e->g=g;std::weak_ptr<executor> weak=e;j.submit(e,2);g->wait_entered();e.reset();assert(!weak.expired());
    std::thread release([g]{std::this_thread::sleep_for(std::chrono::milliseconds(20));g->open();});
    j.cancel_and_drain();release.join();assert(!j.pending()&&weak.expired());
    std::cout<<"PASS normal cancel slot-reuse unload exception generation single-inflight owner-lifetime\n";
}
