#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include <cassert>
#include <cstdio>
#include <thread>
#include <vector>

int main() {
    std::vector<std::thread> workers;
    for (int id=0;id<4;++id) workers.emplace_back([id] {
        ggml_context * ctx=ggml_init({2*1024*1024,nullptr,false});
        assert(ctx);
        auto * a=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,1024);
        auto * b=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,1024);
        auto * c=ggml_add(ctx,a,b);
        ggml_set_f32(a,2.0f); ggml_set_f32(b,3.0f);
        auto * graph=ggml_new_graph(ctx); ggml_build_forward_expand(graph,c);
        auto backend=ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(backend,4);
        for (int i=0;i<20;++i) {
            ggml_cpu_rag_graph_scope(ctx,i%2?3:1,nullptr,nullptr);
            assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
            ggml_cpu_rag_graph_scope_clear();
            assert(ggml_get_f32_1d(c,0)==5.0f);
        }
        ggml_backend_free(backend); ggml_free(ctx);
        std::printf("context=%d correctness=PASS\n",id);
    });
    for (auto & t:workers) t.join();
}
