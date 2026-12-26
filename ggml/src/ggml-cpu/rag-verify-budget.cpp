#include "ggml-cpu.h"
#include <cassert>

namespace {
thread_local ggml_cpu_rag_verify_scope current{nullptr, 0};
}

ggml_cpu_rag_verify_scope ggml_cpu_rag_verify_enter(const void * context, int threads) {
    assert(context ? threads >= 2 && threads <= 4 : threads == 0);
    const auto previous = current;
    current = {context, threads};
    return previous;
}

void ggml_cpu_rag_verify_leave(ggml_cpu_rag_verify_scope previous) {
    current = previous;
}

int ggml_cpu_rag_verify_threads(const void * context) {
    return context && current.context == context ? current.threads : 0;
}
