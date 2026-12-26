// Synthetic ring fixture: six 4096-byte "layers", each filled with its own value,
// so any cross-layer bleed shows up as a byte mismatch. No model is loaded; this
// exercises the stream protocol itself: chunked slots, sparse graphs, cancellation,
// failed reads, several independent rings, and -- since step 3 -- several consumers
// sharing one ring.
#include "llama-stream.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <sys/mman.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <thread>
#include <unistd.h>
#include <vector>

void llama_log_internal(ggml_log_level, const char * fmt, ...) {
    va_list ap; va_start(ap, fmt); vfprintf(stderr, fmt, ap); va_end(ap);
}

static const int N_LAYER = 36;
static const int LAYER_BYTES = 4096;

struct fixture {
    char path[64] = "/tmp/hero-ring-test-XXXXXX";
    std::array<ggml_tensor, N_LAYER> tensors{};
    llama_stream stream;
    int chunk = 1;
    int32_t cid = -1;

    explicit fixture(int chunk_layers = 1) : chunk(chunk_layers) {
        int fd = mkstemp(path); assert(fd >= 0);
        std::vector<unsigned char> bytes(N_LAYER * LAYER_BYTES);
        for (int l = 0; l < N_LAYER; ++l) memset(bytes.data() + l*LAYER_BYTES, l+1, LAYER_BYTES);
        assert(write(fd, bytes.data(), bytes.size()) == (ssize_t)bytes.size()); close(fd);
        int idx = stream.add_file(path, bytes.size());
        for (int l=0; l<N_LAYER; ++l) {
            std::string name = "blk."+std::to_string(l)+".weight";
            assert(stream.add_tensor(idx, l*LAYER_BYTES, LAYER_BYTES, name, &tensors[l]));
        }
        assert(stream.finalize(N_LAYER, 2, LLAMA_STREAM_IO_DIRECT, {nullptr}, chunk));
        assert(stream.n_slots()==2 && stream.chunk_layers()==chunk);
        // one slot holds `chunk` consecutive layers
        assert(stream.ring_bytes()==(size_t)(2*chunk*LAYER_BYTES));
        for (int l=0;l<N_LAYER;++l) {
            std::string name="blk."+std::to_string(l)+".weight";
            assert(stream.map_tensor(name,LAYER_BYTES,&tensors[l].data));
        }
        cid = stream.attach_consumer();
        assert(cid == 0);
    }
    ~fixture() { stream.end_compute(cid); stream.detach_consumer(cid); unlink(path); }

    // finalize faults the whole ring in, so no page fault lands inside a fetch
    void assert_ring_resident() const {
        const size_t page = (size_t) sysconf(_SC_PAGESIZE);
        const size_t n = (stream.ring_bytes()+page-1)/page;
        std::vector<unsigned char> res(n, 0);
        assert(mincore(stream.ring_data(), stream.ring_bytes(), res.data())==0);
        for (size_t i=0;i<n;++i) assert(res[i]&1);
    }

    // One graph compute over `plan` (layers, any order): every layer's bytes must
    // still be its own. mark_done is group atomic, so it is only called for the last
    // planned layer of each group -- which is how a real graph drives it (at the
    // group boundary), and what keeps a group's slot alive for its later layers.
    void run(int32_t c, const std::vector<int32_t> & plan, bool cancel=false) {
        assert(c >= 0);
        stream.set_plan(c, plan);
        stream.begin_compute(c);
        std::vector<int32_t> p = plan;
        std::sort(p.begin(), p.end());
        for (size_t i = 0; i < p.size(); ++i) {
            const int32_t l = p[i];
            stream.wait_ready(c, (uint32_t) l);
            const unsigned char * ptr = (const unsigned char *) tensors[(size_t) l].data;
            assert(ptr);
            for (int n=0;n<LAYER_BYTES;++n) assert(ptr[n]==l+1);
            if (cancel) break;
            const bool last_of_group = (i+1 == p.size()) || (p[i+1]/chunk != l/chunk);
            if (last_of_group) stream.mark_done(c, (uint32_t) l);
        }
        stream.end_compute(c);
    }
    void run(const std::vector<int32_t> & plan, bool cancel=false) { run(cid, plan, cancel); }
};

int main() {
    {
        fixture f(4); // nine logical groups, two physical slots
        std::atomic<bool> finished{false};
        std::thread computing([&] {
            for (int n = 0; n < 100; ++n) f.run({0, 3, 8, 17, 24, 35});
            finished = true;
        });
        // Force vector size changes while all five entry points are in use.
        std::array<int32_t, 7> ids{};
        for (auto & id : ids) { id = f.stream.attach_consumer(); assert(id >= 0); }
        while (!finished.load()) {
            for (auto id : ids) {
                f.stream.set_plan(id, {});
                f.stream.begin_compute(id);
                f.stream.wait_ready(id, 999); // valid early-return with no read
                f.stream.mark_done(id, 999);
                f.stream.end_compute(id);
                f.stream.detach_consumer(id);
                assert(f.stream.attach_consumer() == id);
            }
            // Out-of-range consumer checks race with registration before the fix.
            f.stream.set_plan(999, {}); f.stream.begin_compute(999);
            f.stream.wait_ready(999, 0); f.stream.mark_done(999, 0); f.stream.end_compute(999);
        }
        computing.join();
        for (auto id : ids) f.stream.detach_consumer(id);
        puts("PASS registration interleaving: 9 groups x 4 layers, 2 slots, five entry points");
    }
    {
        fixture f;
        ggml_tensor large{}; large.type=GGML_TYPE_F32;
        for(int d=0;d<GGML_MAX_DIMS;++d) {large.ne[d]=1;large.nb[d]=8192;}
        large.ne[0]=2048;large.nb[0]=4;
        const size_t logical=ggml_nbytes(&large);assert(logical==8192);
        auto * buft=f.stream.buffer_type();
        assert(ggml_backend_buft_get_alloc_size(buft,&large)>=logical);
        auto * buffer=ggml_backend_buft_alloc_buffer(buft,logical);assert(buffer);
        auto * layout=ggml_backend_buffer_get_base(buffer);
        (void)layout;
        // the ring is prefaulted at finalize: no page fault inside a fetch
        f.assert_ring_resident();
        ggml_backend_buffer_clear(buffer,0x5a);
        auto * ring=(unsigned char *)f.stream.ring_data();
        for(size_t b=0;b<f.stream.ring_bytes();++b)assert(ring[b]==0x5a);
        ggml_backend_buffer_free(buffer);
        bool twice=false;
        f.stream.begin_compute(f.cid);
        try {f.stream.begin_compute(f.cid);} catch(...) {twice=true;}
        assert(twice); f.stream.end_compute(f.cid);
        for(int i=0;i<20;++i) {f.run({0,1,2,3,4,5}); f.run({0,2,5}); f.run({1,4}); f.run({0,3,5},true);}
        puts("PASS single: first-ready, reuse, sparse, cancellation, double-begin guard");
    }
    for (int c : {1,2,3,4,6}) {
        fixture f(c);
        f.assert_ring_resident();
        for (int i=0;i<10;++i) {f.run({0,1,2,3,4,5}); f.run({0,2,5}); f.run({1,4}); f.run({3,5},true);}
        printf("PASS chunk=%d: per-layer bytes correct, sparse plans, cancellation, prefault\n", c);
    }
    {
        // Several consumers on ONE ring, with real slot reuse: chunk = 1 gives
        // n_group = 6 for n_slots = 2, so groups g and g+2 share a slot and the cohort
        // must stay inside a window of n_slots groups or their needs collide. (A
        // fixture with chunk >= n_group would give every group its own slot and would
        // not exercise this at all.)
        fixture f(1);
        const int N = 4;
        std::array<int32_t, N> ids{};
        for (int i=0;i<N;++i) { ids[(size_t)i] = f.stream.attach_consumer(); assert(ids[(size_t)i] > 0); }
        std::atomic<int> arrived{0};
        std::vector<std::thread> threads;
        for (int i=0;i<N;++i) {
            threads.emplace_back([&,i]{
                ++arrived; while(arrived.load()<N) std::this_thread::yield();
                // different plans per consumer, so the cohort is not in lockstep by luck
                for (int n=0;n<25;++n) {
                    switch ((n+i) % 4) {
                        case 0: f.run(ids[(size_t)i], {0,1,2,3,4,5}); break;
                        case 1: f.run(ids[(size_t)i], {0,2,5});      break;
                        case 2: f.run(ids[(size_t)i], {1,4});        break;
                        default:f.run(ids[(size_t)i], {0,3,5}, (n+i)%7==0); break;
                    }
                }
            });
        }
        for (auto & t : threads) t.join();
        for (int i=0;i<N;++i) f.stream.detach_consumer(ids[(size_t)i]);
        llama_stream_stats st{}; f.stream.get_stats(&st);
        assert(st.read_failures==0 && st.fetches>0);
        printf("PASS shared ring: %d consumers, %llu fetches, 0 read failures\n",
               N, (unsigned long long) st.fetches);
    }
    {
        std::array<std::unique_ptr<fixture>,4> f;
        for(auto & x:f) x.reset(new fixture);
        for(int i=0;i<4;++i)for(int j=0;j<i;++j) {
            assert(f[i]->stream.ring_data()!=f[j]->stream.ring_data());
            assert(f[i]->stream.buffer_type()!=f[j]->stream.buffer_type());
        }
        std::atomic<int> arrived{0}; std::vector<std::thread> threads;
        for(int i=0;i<4;++i) threads.emplace_back([&,i] {
            ++arrived; while(arrived.load()<4)std::this_thread::yield();
            for(int n=0;n<30;++n)f[i]->run({0,2,3,5},(n+i)%3==0);
        });
        for(auto & t:threads)t.join();
        puts("PASS four: independent rings/buffers, concurrent sparse/cancel windows");
    }
    {
        fixture f; assert(truncate(f.path,0)==0);
        bool failed=false;
        try { f.stream.begin_compute(f.cid); f.stream.wait_ready(f.cid, 0); } catch(...) { failed=true; }
        assert(failed); f.stream.end_compute(f.cid);
        puts("PASS failed read: not READY, exception propagated, reader safely stopped");
    }
    return 0;
}
