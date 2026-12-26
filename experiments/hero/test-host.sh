#!/bin/sh
# Linux, C++17. Tests run without devices, weights or network access.
set -eu
cd "$(dirname "$0")/../.."
out=$(mktemp -d)
trap 'rm -rf -- "$out"' EXIT
build() {
    "${CXX:-c++}" -std=c++17 -O0 -g0 -pthread -Itools/server -Itools/rag/scheduler \
        -Iinclude -Isrc -Iggml/include -Iggml/src -Ivendor "$@"
}
test_one() {
    name=$(basename "$1" .cpp)
    echo "Testing $name"
    build "$@" -o "$out/$name"
    timeout 60 "$out/$name"
}
for test in tests/hero/test-*.cpp tests/test-agentic-residency.cpp tests/test-rag-async-init.cpp \
            tests/test-rag-graph-gate.cpp tools/server/tests/test-rag-selection.cpp; do
    test_one "$test"
done
test_one tests/test-verify-scope.cpp ggml/src/ggml-cpu/rag-verify-budget.cpp
build -c tools/server/server-agentic-core.cpp -o "$out/core.o"
test_one tests/test-agentic-rag.cpp "$out/core.o"
build -c tools/server/server-agentic-workflow.cpp -o "$out/workflow.o"
build -c tools/server/server-rag.cpp -o "$out/rag.o"
build -c tools/rag/scheduler/rag-scheduler.cpp -o "$out/scheduler.o"
for test in tests/test-agentic-workflow.cpp tests/test-selected-evidence-retry.cpp; do
    test_one "$test" "$out/core.o" "$out/workflow.o" "$out/rag.o" "$out/scheduler.o"
done
if [ "$#" = 1 ]; then
    test_one tests/test-ring-stream.cpp src/llama-stream.cpp -L"$1/bin" \
        -Wl,-rpath,"$(cd "$1/bin" && pwd)" -lggml -lggml-base
fi
echo "HeRo host tests passed"
