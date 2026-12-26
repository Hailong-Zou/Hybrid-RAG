#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
OUT="$ROOT/build-agentic-unit"
mkdir -p "$OUT"
MODE=${1:-asan}
case "$MODE" in
  asan) SAN=address,undefined ;;
  tsan) SAN=thread ;;
  *) echo 'usage: run-agentic-unit.sh [asan|tsan]' >&2; exit 2 ;;
esac
cd "$ROOT"
"${CXX:-c++}" -std=c++17 -O1 -g -fno-omit-frame-pointer -fsanitize="$SAN" -pthread \
  -Itools/server -Itools/rag/scheduler -Ivendor \
  tools/server/server-agentic-core.cpp tests/test-agentic-rag.cpp -o "$OUT/test-agentic-core-$MODE"
"$OUT/test-agentic-core-$MODE"
"${CXX:-c++}" -std=c++17 -O1 -g -fno-omit-frame-pointer -fsanitize="$SAN" -pthread \
  -Itools/server -Itools/rag/scheduler -Ivendor \
  tools/server/server-agentic-core.cpp tools/server/server-agentic-workflow.cpp \
  tools/server/server-rag.cpp tools/rag/scheduler/rag-scheduler.cpp \
  tests/test-agentic-workflow.cpp -o "$OUT/test-agentic-workflow-$MODE"
"$OUT/test-agentic-workflow-$MODE"
