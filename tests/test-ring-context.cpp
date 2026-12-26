#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <memory>
#include <thread>
#include <vector>
#include <cstdlib>
struct instance {
    llama_model * m;
    llama_context * c;
    instance(const char * path,bool ring,int32_t chunk=1) {
        auto mp=llama_model_default_params(); mp.n_gpu_layers=0;
        mp.use_mmap=true; mp.no_mmap_prefetch=true; mp.use_extra_bufts=false;
        mp.stream_weights=ring; mp.stream_slots=(getenv("TSLOTS")?atoi(getenv("TSLOTS")):2); mp.stream_io=LLAMA_STREAM_IO_DIRECT;
        mp.stream_chunk=chunk;
        m=llama_model_load_from_file(path,mp); assert(m);
        auto cp=llama_context_default_params(); cp.n_ctx=128; cp.n_batch=8; cp.n_ubatch=8;
        cp.n_threads=4; cp.n_threads_batch=4; cp.n_seq_max=4;
        c=llama_init_from_model(m,cp); assert(c);
    }
    ~instance(){llama_free(c);llama_model_free(m);}
    std::vector<float> step(int pos, bool sparse=false, bool tree=false) {
        // ConFLayer preserves the first and last layers.
        const int32_t skips[]={1,2};
        for (int id : skips) assert(id > 0 && id < llama_model_n_layer(m)-1);
        fprintf(stderr,"FIXTURE_GRAPH context=%p position=%d sparse=%d skip=%s kept_first_last=1\n",
                (void *)c,pos,(int)sparse,sparse?"1,2":"none");
        llama_set_layer_skip(c,sparse?skips:nullptr,sparse?2:0);
        llama_batch b=llama_batch_init(tree?3:1,0,tree?3:1);
        b.n_tokens=tree?3:1;
        for(int i=0;i<b.n_tokens;++i) {
            b.token[i]=3+pos+i; b.pos[i]=pos; b.n_seq_id[i]=1; b.seq_id[i][0]=i; b.logits[i]=1;
        }
        assert(llama_decode(c,b)==0);
        std::vector<float> out;
        for(int j=0;j<b.n_tokens;++j) {
            auto * p=llama_get_logits_ith(c,j);assert(p);
            for(int i=0;i<32;++i) {assert(std::isfinite(p[i]));out.push_back(p[i]);}
        }
        llama_batch_free(b); return out;
    }
};
int main(int argc,char**argv) {
    assert(argc==2 || argc==3); const bool sparse=argc==3; llama_backend_init();
    std::vector<std::vector<float>> expect;
    {
        instance ref(argv[1],false);
        for(int p=0;p<4;++p) expect.push_back(ref.step(p,p%2));
        for (int32_t chunk : (getenv("CHUNKS")? std::vector<int32_t>{atoi(getenv("CHUNKS"))} : std::vector<int32_t>{1,2,3,4})) {
            instance ring(argv[1],true,chunk);
            for(int p=0;p<4;++p) {
                auto b=ring.step(p,p%2);
                assert(b.size()==expect[(size_t)p].size());
                float worst=0; size_t wi=0;
                for(size_t i=0;i<b.size();++i){ const float d=std::abs(expect[(size_t)p][i]-b[i]); if(d>worst){worst=d;wi=i;} }
                if (worst >= 1e-5f) fprintf(stderr,"MISMATCH chunk=%d p=%d worst=%.6g at %zu (expect %.6g got %.6g)\n",
                    (int)chunk,p,worst,wi,expect[(size_t)p][wi],b[wi]);
                assert(worst<1e-5f);
            }
            llama_stream_stats st{};llama_get_stream_stats(ring.c,&st);
            assert(st.n_slots>0 && st.read_failures==0 && st.fetches>0);
            fprintf(stderr,"PASS chunk=%d: logits match mmap reference (slots=%d fetches=%llu streams=%d)\n",
                    (int)chunk,st.n_slots,(unsigned long long)st.fetches,st.n_streamed_layers);
        }
        puts("PASS actual context: Full/Sparse switching and logits match mmap reference for chunk 1..4");
    }
    {
        std::array<std::unique_ptr<instance>,4> x;
        for(auto & p:x)p.reset(new instance(argv[1],true,2));
        std::atomic<int> start{0};std::vector<std::thread> t;
        for(int i=0;i<4;++i)t.emplace_back([&,i]{
            ++start;while(start.load()<4)std::this_thread::yield();
            for(int p=0;p<3+i;++p)x[i]->step(p,sparse && p%2,true);
        });
        for(auto & p:t)p.join();
        for(auto & p:x){llama_stream_stats s{};llama_get_stream_stats(p->c,&s);assert(s.allocated_bytes>0);}
        puts("PASS four actual models/contexts: concurrent multisequence graphs");
    }
    {
        // Step 3 shape: ONE ring model shared by four contexts. All four decode
        // concurrently through the same slots, so every context's logits must still
        // match the single-context mmap reference above.
        auto mp=llama_model_default_params(); mp.n_gpu_layers=0;
        mp.use_mmap=true; mp.no_mmap_prefetch=true; mp.use_extra_bufts=false;
        mp.stream_weights=true; mp.stream_slots=2; mp.stream_io=LLAMA_STREAM_IO_DIRECT; mp.stream_chunk=2;
        llama_model * m=llama_model_load_from_file(argv[1],mp); assert(m);
        const int32_t skips[]={1,2};
        std::array<llama_context*,4> cs{};
        for(int i=0;i<4;++i) {
            auto cp=llama_context_default_params(); cp.n_ctx=128; cp.n_batch=8; cp.n_ubatch=8;
            cp.n_threads=4; cp.n_threads_batch=4; cp.n_seq_max=4;
            cs[(size_t)i]=llama_init_from_model(m,cp); assert(cs[(size_t)i]);
        }
        std::atomic<int> arrived{0};
        std::array<std::vector<float>,4> got{};
        std::vector<std::thread> th;
        for(int i=0;i<4;++i) th.emplace_back([&,i]{
            ++arrived; while(arrived.load()<4)std::this_thread::yield();
            for(int p=0;p<4;++p) {
                const bool sp = (p%2)!=0;
                llama_set_layer_skip(cs[(size_t)i], sp?skips:nullptr, sp?2:0);
                llama_batch b=llama_batch_init(1,0,1); b.n_tokens=1;
                b.token[0]=3+p; b.pos[0]=p; b.n_seq_id[0]=1; b.seq_id[0][0]=0; b.logits[0]=1;
                assert(llama_decode(cs[(size_t)i],b)==0);
                const float * lp=llama_get_logits_ith(cs[(size_t)i],0); assert(lp);
                if(p==3) for(int j=0;j<32;++j) got[(size_t)i].push_back(lp[j]);
                llama_batch_free(b);
            }
        });
        for(auto & t:th)t.join();
        llama_stream_stats st{}; llama_get_stream_stats(cs[0],&st);
        for(int i=0;i<4;++i) {
            assert(got[(size_t)i].size()==32);
            for(size_t j=0;j<got[(size_t)i].size();++j)
                assert(std::abs(got[(size_t)i][j]-expect[3][j])<1e-5f);
            llama_free(cs[(size_t)i]);
        }
        assert(st.read_failures==0 && st.fetches>0);
        printf("PASS shared model/ring: 4 contexts on one ring, logits match reference (%llu fetches, %llu read failures)\n",
               (unsigned long long) st.fetches, (unsigned long long) st.read_failures);
        llama_model_free(m);
    }
    llama_backend_free();return 0;
}
