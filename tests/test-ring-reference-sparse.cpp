#define main ring_context_test_main
#include "test-ring-context.cpp"
#undef main
int main(int argc,char**argv) {
    assert(argc==2); llama_backend_init();
    instance reference(argv[1],false);
    fprintf(stderr,"REFERENCE_ONLY stream_weights=0 step0 full\n");
    reference.step(0,false);
    fprintf(stderr,"REFERENCE_ONLY stream_weights=0 step1 sparse\n");
    reference.step(1,true);
    puts("PASS reference-only mask transition");
}
