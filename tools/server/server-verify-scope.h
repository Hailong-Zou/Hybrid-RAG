#pragma once
#include "ggml-cpu.h"
#include <cstdlib>
#include <cstring>
#include <stdexcept>

inline int server_cpu_verify_threads() {
    const char * value = std::getenv("LLAMA_RAG_CPU_VERIFY_THREADS");
    if (!value) return 4;
    if (value[0] >= '2' && value[0] <= '4' && value[1] == '\0') return value[0]-'0';
    throw std::invalid_argument("LLAMA_RAG_CPU_VERIFY_THREADS must be 2, 3 or 4");
}

class server_verify_scope {
    ggml_cpu_rag_verify_scope previous;
    bool previous_trace;
public:
    server_verify_scope(const void * context, bool verify)
        : previous(ggml_cpu_rag_verify_enter(verify ? context : nullptr,
                  verify ? server_cpu_verify_threads() : 0)),
          previous_trace(ggml_cpu_rag_verify_trace(verify)) {}
    ~server_verify_scope() {
        ggml_cpu_rag_verify_trace(previous_trace);
        ggml_cpu_rag_verify_leave(previous);
    }
    server_verify_scope(const server_verify_scope &) = delete;
    server_verify_scope & operator=(const server_verify_scope &) = delete;
};
