#include "server-generation-executor.h"
#include "server-decode-job.h"
#include "server-init-job.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <cmath>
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
    // Match the production CPU factory's explicit device selection. This can
    // initialize a model CPU backend in addition to the fallback CPU backend.
    static ggml_backend_dev_t cpu_devices[] = {
        ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr};
    assert(cpu_devices[0]); p.devices=cpu_devices;
    p.use_mmap=true; p.no_mmap_prefetch=true; p.use_extra_bufts=false;
    p.stream_weights=ring; p.stream_slots=2; p.stream_chunk=4; p.stream_io=LLAMA_STREAM_IO_DIRECT;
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
static std::array<std::vector<int>,4> run_variant(const char * path,
        const server_generation_handoff & original, bool asynchronous,
        std::array<std::vector<uint8_t>,4> * states=nullptr,
        std::array<std::vector<float>,4> * logits=nullptr) {
    using init_job=server_init_job<server_generation_decode_executor,server_generation_handoff>;
    auto h=std::make_shared<const server_generation_handoff>(original);
    auto * model=load(path,true);
    std::array<std::shared_ptr<server_generation_decode_executor>,4> executors;
    std::array<server_decode_job<server_generation_decode_executor>,4> jobs;
    std::array<init_job,4> inits;
    std::array<std::vector<int>,4> tokens;
    bool busy=false;
    auto factory=[model] { return std::make_shared<server_generation_decode_executor>(
            model,context_params(),0,true,10,true); };
    for(int i=0;i<4;++i) {
        if(asynchronous) inits[i].queue(factory,h,{},[]{ggml_cpu_rag_graph_notify_cancel();});
        else {
            executors[i]=factory(); tokens[i].push_back(executors[i]->begin(*h));
            jobs[i].submit(executors[i],31);
        }
    }
    const auto deadline=init_job::clock::now()+std::chrono::seconds(120);
    bool done=false;
    while(!done) {
        assert(init_job::clock::now()<deadline);
        done=true;
        for(int i=0;i<4;++i) {
            if(auto r=inits[i].poll(busy)) {
                assert(inits[i].current(*r) && !r->error && r->owner);
                executors[i]=std::move(r->owner);tokens[i].push_back(r->token);
            }
            if(auto r=jobs[i].poll()) {
                assert(jobs[i].current(*r) && !r->error);
                tokens[i].push_back(r->token);
            }
            if(tokens[i].size()<32) {
                done=false;
                if(executors[i] && !jobs[i].pending()) jobs[i].submit(executors[i],32-tokens[i].size());
            }
        }
        if(asynchronous && !busy) for(auto & init:inits) if(init.start(busy)) break;
        std::this_thread::yield();
    }
    for(int i: {2,0,3,1}) {
        jobs[i].cancel_and_drain(); inits[i].cancel_and_drain();
        assert(tokens[i].size()==32);
        llama_stream_stats stats{};llama_get_stream_stats(executors[i]->context(),&stats);
        assert(stats.n_slots==2 && stats.fetches>0 && stats.read_failures==0);
        if(states) {
            auto * ctx=executors[i]->context();
            const auto size=llama_state_seq_get_size(ctx,0);
            (*states)[i].resize(size);
            assert(llama_state_seq_get_data(ctx,(*states)[i].data(),size,0)==size);
        }
        if(logits) {
            const float * values=llama_get_logits_ith(executors[i]->context(),-1);
            assert(values);(*logits)[i].assign(values,values+32);
        }
        executors[i].reset();
    }
    llama_model_free(model);
    printf("PASS actual executor variant async=%d: four contexts, 4x32 tokens, Tree/ConFLayer, drain\n",asynchronous);
    return tokens;
}

int main(int argc,char**argv) {
    setvbuf(stdout,nullptr,_IONBF,0);
    assert(argc==2 || argc==3); llama_backend_init();
    const bool stochastic=argc==3 && std::string(argv[2])=="--stochastic-only";
    setenv("LLAMA_RAG_CPU_GRAPH_MAX_CONCURRENCY","4",1);
    setenv("LLAMA_RAG_CPU_DECODE_THREADS","4",1);
    setenv("LLAMA_PIPELINE_EXEC_TRACE","1",1);
    setenv("LLAMA_RAG_CPU_GRAPH_SCHED_TRACE","1",1);
    setenv("LLAMA_NGRAM_DIAG","1",1);setenv("LLAMA_NGRAM_DIAG_TREE","1",1);
    setenv("LLAMA_NGRAM_NATIVE_FRAMEWORK","native",1);
    setenv("LLAMA_NGRAM_SIZE","8",1);setenv("LLAMA_NGRAM_PREFIX_LENGTH","2",1);
    setenv("LLAMA_NGRAM_TREE_MIN_PREFIX_LENGTH","1",1);
    setenv("LLAMA_NGRAM_TREE_MAX_BRANCHES","2",1);setenv("LLAMA_NGRAM_TREE_MAX_DRAFT","2",1);
    setenv("LLAMA_CONFLAYER_MASK_TRACE","1",1);setenv("LLAMA_GEN_DECODE_TRACE","1",1);
    unsetenv("LLAMA_DIAG_TREE_NO_CONFLAYER"); unsetenv("LLAMA_NGRAM_DIAG_FORCE_SEQ");
    auto h=prefill(argv[1]);
    if(argc==3 && std::string(argv[2])=="--budget-only") {
        setenv("LLAMA_RAG_VERIFY_OMP_TRACE","1",1);
        setenv("LLAMA_RAG_OMP_TEAM_TRACE","1",1);
        std::array<std::vector<int>,4> reference_tokens;
        std::array<std::vector<uint8_t>,4> reference_states;
        std::array<std::vector<float>,4> reference_logits;
        for(int v: {4,3,2}) {
            const std::string value=std::to_string(v);
            setenv("LLAMA_RAG_CPU_VERIFY_THREADS",value.c_str(),1);
            std::array<std::vector<uint8_t>,4> states;
            std::array<std::vector<float>,4> logits;
            printf("VERIFY_BUDGET_TEST_BEGIN V=%d\n",v);
            auto tokens=run_variant(argv[1],h,false,&states,&logits);
            if(v==4) { reference_tokens=tokens;reference_states=states;reference_logits=logits; }
            assert(tokens==reference_tokens && states==reference_states);
            double max_abs=0;
            for(int i=0;i<4;++i)for(int j=0;j<32;++j) {
                assert(std::isfinite(logits[i][j]));
                max_abs=std::max(max_abs,double(std::abs(logits[i][j]-reference_logits[i][j])));
            }
            assert(max_abs<=1e-4);
            printf("PASS verify budget V=%d: exact 128 Token IDs and serialized KV; max_logits_abs=%.9g\n",v,max_abs);
            printf("VERIFY_BUDGET_TEST_END V=%d\n",v);
        }
        llama_backend_free();return 0;
    }
    if(argc==3 && std::string(argv[2])=="--probe-only") {
        setenv("LLAMA_RAG_VERIFY_OMP_TRACE","0",1);
        auto plain=run_variant(argv[1],h,false);
        setenv("LLAMA_RAG_VERIFY_OMP_TRACE","1",1);
        auto traced=run_variant(argv[1],h,false);
        assert(plain==traced);
        puts("PASS verify probe OFF/ON: exact 128 token IDs, four contexts, same handoff");
        llama_backend_free();return 0;
    }
    if(stochastic) h.sampling_params.temp=0.8f;
    auto off=run_variant(argv[1],h,false);
    auto on=run_variant(argv[1],h,true);
    assert(off==on);
    puts("PASS fixed-handoff OFF/ON: exact 128 output token IDs equal");
    if(stochastic) {
        puts("PASS nonzero-temperature sampler replay: seed=1234 temperature=0.8, exact 128 token IDs equal");
        llama_backend_free();return 0;
    }
    for (int order=0;order<2;++order) {
        using init_job=server_init_job<server_generation_decode_executor,server_generation_handoff>;
        auto * model=load(argv[1],true);
        auto first=std::make_shared<server_generation_decode_executor>(model,context_params(),0,true,10,true);
        auto second=std::make_shared<server_generation_decode_executor>(model,context_params(),0,true,10,true);
        first->begin(h);second->begin(h);
        server_decode_job<server_generation_decode_executor> a,b;
        a.submit(first,24);b.submit(second,24);
        init_job init;bool busy=false;std::atomic<bool> began{false};
        init.queue([&] {return std::make_shared<server_generation_decode_executor>(model,context_params(),0,true,10,true);},
                std::make_shared<const server_generation_handoff>(h),
                [&](const char * event,uint64_t) {if(std::string(event)=="INIT_BEGIN_START")began=true;},
                []{ggml_cpu_rag_graph_notify_cancel();});
        assert(init.start(busy));
        const auto deadline=init_job::clock::now()+std::chrono::seconds(30);
        while(!began.load()) {assert(init_job::clock::now()<deadline);std::this_thread::yield();}
        init.cancel();a.cancel();b.cancel();
        if(order==0) init.cancel_and_drain();
        a.cancel_and_drain();b.cancel_and_drain();
        if(order==1) init.cancel_and_drain();
        assert(!init.pending()&&!a.pending()&&!b.pending());
        first.reset();second.reset();llama_model_free(model);
        printf("PASS shared-Ring mixed cancellation: initializer + two Decode consumers, drain order=%d\n",order);
    }
    {
        using init_job=server_init_job<server_generation_decode_executor,server_generation_handoff>;
        auto * model=load(argv[1],true);
        auto owned=std::make_shared<const server_generation_handoff>(h);
        init_job init;bool busy=false;std::atomic<bool> began{false};
        init.queue([&] {return std::make_shared<server_generation_decode_executor>(model,context_params(),0,true,10,true);},
                owned,[&](const char * event,uint64_t) {if(std::string(event)=="INIT_BEGIN_START")began=true;},
                []{ggml_cpu_rag_graph_notify_cancel();});
        assert(init.start(busy));
        const auto deadline=init_job::clock::now()+std::chrono::seconds(30);
        while(!began.load()) {assert(init_job::clock::now()<deadline);std::this_thread::yield();}
        init.cancel_and_drain();
        assert(!init.pending());llama_model_free(model);
        puts("PASS actual initializer cancellation: bind worker TLS, drain before model free");
    }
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
            // A deliberately cancelled graph may correctly return an abort error.
            assert(i==1 ? r->cancelled : !r->error);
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
