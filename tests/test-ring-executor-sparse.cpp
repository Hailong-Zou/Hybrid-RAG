#include "server-generation-executor.h"
#include "server-decode-job.h"
#include "ggml.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <thread>

static llama_context_params context_params() {
    auto cp=llama_context_default_params();
    cp.n_ctx=512; cp.n_batch=64; cp.n_ubatch=64; cp.n_seq_max=9;
    cp.n_outputs_max=65; cp.kv_unified=true; cp.cluster_attn=false;
    cp.n_threads=4; cp.n_threads_batch=4; cp.layer_chunks=4;
    return cp;
}
static llama_model * load(const char * path,bool ring) {
    auto p=llama_model_default_params(); p.n_gpu_layers=0;
    p.use_mmap=true; p.no_mmap_prefetch=true; p.use_extra_bufts=false;
    p.stream_weights=ring; p.stream_slots=2; p.stream_io=LLAMA_STREAM_IO_DIRECT;
    auto * m=llama_model_load_from_file(path,p); assert(m); return m;
}
static server_generation_handoff prefill(const char * path) {
    auto * m=load(path,false); auto * c=llama_init_from_model(m,context_params()); assert(c);
    std::vector<llama_token> tokens;
    llama_token t=3;
    // Build a legitimate generated-token history for the native n-gram trie.
    for(int p=0;p<64;++p) {
        auto b=llama_batch_init(1,0,1); b.n_tokens=1;
        b.token[0]=t; b.pos[0]=p; b.n_seq_id[0]=1; b.seq_id[0][0]=0; b.logits[0]=1;
        assert(llama_decode(c,b)==0); tokens.push_back(t); llama_batch_free(b);
        const float * logits=llama_get_logits_ith(c,0); assert(logits);
        t=std::max_element(logits,logits+32)-logits;
    }
    common_params_sampling s; s.seed=1234; s.temp=0; s.penalty_repeat=1;
    auto h=server_generation_handoff_export(c,0,1001,server_generation_model_identity(c),
        server_generation_runtime_identity(c),"CPU_HOST_FIXTURE",tokens,
        llama_get_logits_ith(c,0),32,64,s);
    llama_free(c); llama_model_free(m); return h;
}
int main(int argc,char**argv) {
    assert(argc==2); llama_backend_init();
    setenv("LLAMA_NGRAM_DIAG","1",1);setenv("LLAMA_NGRAM_DIAG_TREE","1",1);
    setenv("LLAMA_NGRAM_NATIVE_FRAMEWORK","native",1);
    setenv("LLAMA_NGRAM_SIZE","8",1);setenv("LLAMA_NGRAM_PREFIX_LENGTH","2",1);
    setenv("LLAMA_NGRAM_TREE_MIN_PREFIX_LENGTH","1",1);
    setenv("LLAMA_NGRAM_TREE_MAX_BRANCHES","2",1);setenv("LLAMA_NGRAM_TREE_MAX_DRAFT","2",1);
    setenv("LLAMA_CONFLAYER_MASK_TRACE","1",1);setenv("LLAMA_GEN_DECODE_TRACE","1",1);
    unsetenv("LLAMA_DIAG_TREE_NO_CONFLAYER"); unsetenv("LLAMA_NGRAM_DIAG_FORCE_SEQ");
    auto h=prefill(argv[1]);
    const auto checksum=h.sequence_state_checksum;
    {
        auto * m=load(argv[1],true);
        auto e=std::make_shared<server_generation_decode_executor>(m,context_params(),0,true,10,true);
        e->begin(h);
        for(int p=0;p<32;++p) {assert(e->decode_next(32-p)>=0);}
        llama_stream_stats stats{};llama_get_stream_stats(e->context(),&stats);
        assert(stats.n_slots==2 && stats.fetches>0 && stats.read_failures==0);
        e->reset();e.reset();llama_model_free(m);
        puts("PASS real executor single: restore, Native Tree/ConFLayer decode, reset");
    }
    {
        // ONE ring model shared by all four executors -- the server's shape after the
        // step-3 change (one CPU model, four decode contexts, one shared ring). This is
        // the case that reproduced the shared-ring deadlock; it is the gate for any
        // change to the ring's multi-consumer protocol.
        std::array<llama_model *,4> models{};
        std::array<std::shared_ptr<server_generation_decode_executor>,4> e;
        std::array<server_decode_job<server_generation_decode_executor>,4> jobs;
        {
            llama_model * shared = load(argv[1],true);
            for(int i=0;i<4;++i) {
                models[i]=shared;
                e[i]=std::make_shared<server_generation_decode_executor>(models[i],context_params(),0,true,10,true);
                e[i]->begin(h);
            }
        }
        std::atomic<int> entered{0};
        for(int i=0;i<4;++i)jobs[i].submit(e[i],12,[&](const char * event,uint64_t,uint64_t){
            if(std::string(event)=="CPU_JOB_START") {
                ++entered;while(entered.load()<4)std::this_thread::yield();
            }
        });
        jobs[1].cancel();
        for(int i=3;i>=0;--i) {
            std::optional<server_decode_job<server_generation_decode_executor>::result> r;
            while(!(r=jobs[i].poll()))std::this_thread::yield();
            assert(!r->error); assert(i!=1 || r->cancelled);
        }
        for(int i: {2,0,3})for(int p=0;p<8+i;++p) {
            jobs[i].submit(e[i],12-p);
            std::optional<server_decode_job<server_generation_decode_executor>::result> r;
            while(!(r=jobs[i].poll()))std::this_thread::yield();assert(!r->error);
        }
        for(int i: {1,3,0,2}) {
            jobs[i].cancel_and_drain();
            llama_stream_stats stats{};llama_get_stream_stats(e[i]->context(),&stats);
            assert(stats.n_slots==2 && stats.fetches>0 && stats.read_failures==0);
            e[i]->reset();e[i].reset();
        }
        llama_model_free(models[0]);
        assert(h.sequence_state_checksum==checksum);
        puts("PASS real executor four: independent models, concurrent Jobs, cancel/drain, varied free order");
    }
    llama_backend_free();return 0;
}
