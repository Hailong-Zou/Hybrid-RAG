# HeRo on 8Gen5

**English** · [简体中文](README.zh-CN.md)

This directory contains experiment configurations, a device-local HTTP client, host tests and measurement tools for Hybrid-RAG. The inference engine is part of `llama-server`. Model-free host tests require neither a phone nor vendor SDKs. The reference measurements come from one 8Gen5 handset. Other devices may have different backend versions, memory sizes or thermal limits.

## 1. Check the implementation on Linux

From the repository root, use CMake, C and C++17 compilers, a POSIX shell, GNU coreutils and Python 3.10 or newer. The Python tools use only the standard library.

```sh
cmake -S . -B build-hero -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build-hero --target llama-server -j 4
build-hero/bin/llama-server --version
sh experiments/hero/test-host.sh build-hero
python3 -B -m unittest discover -s experiments/hero -v
```

The tests cover planning and evidence selection, parallel reranking, retrieval retries, admission checks, Decode cancellation, thread budgets and Shared Ring. Passing the build directory enables synthetic reads through the actual ring implementation. The Python client test substitutes a local response fixture for curl. For additional concurrency checks, run `sh tests/run-agentic-unit.sh asan` or `sh tests/run-agentic-unit.sh tsan`.

## 2. Study design

| Study | Mode | Configuration |
| --- | --- | --- |
| Generation TTFT at 2,048 input tokens | `resident` | Resident weights, no paging or prepacking |
| Generation | `online` | Nine paging groups, runtime repacking |
| Generation | `offline` | Nine paging groups, prepacked weights |
| End-to-end RAG | `A` | Resident baseline, no paging or HeRo residency budget |
| RAG | `C` | Nine generation groups, Offline Prepack and HeRo residency management |
| RAG | `E` | C with Tree SD and Shared Ring, ConFLayer off |

**Generation** uses Qwen3-4B, HTP0 Prefill and CPU Decode. Context is 2304, Batch/Ubatch 128/128, with four threads, seed 1234, temperature 0.1 and at most 32 output tokens. Stop at EOS. Supply the same 2,048 actual token IDs, including the prompt template and question, for every mode.

**RAG** uses four roles for encoding documents and queries, planning, reranking and generation. One initial retrieval may be followed by up to three retries, with top-k 20 and top-n 5. Generation has a 2048-token context and a 32-token output limit. Measure documents in UTF-8 bytes at 4, 6, 8 and 10 KiB. Record the actual generation prompt length separately. The evidence threshold in `workflow.json` is specific to the selected-score experiment. Check `retries` before comparing trials because different input text can terminate retrieval earlier.

C and E have a 2,500,000,000-byte budget. Paging applies to the generator only. In E, [generation-d1-scope.h](../../tools/server/generation-d1-scope.h) limits Tree SD, two stream slots and four-layer reads to the generation child. NPU weight grouping and CPU stream chunking use different units.

## 3. Build and prepare inputs

Android builds require the arm64-v8a NDK, Hexagon SDK, Hexagon tools and compatible HTP runtime libraries. Configure SDK paths using the [Snapdragon backend documentation](../../docs/backend/snapdragon/README.md). The options below reflect the experimental setup. General Snapdragon presets can differ in API level, OpenMP and OpenCL settings. Host tests cannot validate the Android binary.

```sh
cmake -S . -B build-8gen5 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_ROOT/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 \
  -DHEXAGON_SDK_ROOT="$HEXAGON_SDK_ROOT" -DHEXAGON_TOOLS_ROOT="$HEXAGON_TOOLS_ROOT" \
  -DGGML_HEXAGON=ON -DGGML_OPENMP=ON -DGGML_OPENCL=OFF -DGGML_NATIVE=OFF \
  -DGGML_CPU_REPACK=ON -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build build-8gen5 --target llama-server -j 4
"$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang" \
  experiments/hero/monotonic.c -o build-8gen5/monotonic
```

Provide the following files under one device directory. Check the actual model hashes against `floors.json` before use. It records reference SHA-256 values and minimum policy bounds. Matching a file name does not validate the weights. Recalibrate if weights change.

| Role | Preset | File |
| --- | --- | --- |
| Document and query encoding | `qwen3-embedding-0.6b` | `Qwen3-Embedding-0.6B-Q8_0.gguf` |
| Planning | `qwen3-planner-1.7b` | `Qwen3-1.7B-Q4_0.gguf` |
| Reranking | `qwen3-reranker-0.6b` | `Qwen3-Reranker-0.6B-q8_0-rank-fixed.gguf` |
| Generation | `qwen3-4b` | `Qwen3-4B-Q4_0.gguf` |

The reranker uses the rank-corrected artifact. Supply the GGUF files, prepacked weights, documents and device infrastructure separately. Set `MODEL_DIR`, `PACK_DIR`, `C_PROFILE` and `E_PROFILE` to absolute paths on the device. The preparation host reads `doc.txt` and `ids.json` locally. Set `QUERY` to the question.

```sh
H=experiments/hero
python3 "$H/prepare.py" resident experiments/hero/runs/g-resident --model-dir "$MODEL_DIR" --ids ids.json
python3 "$H/prepare.py" online experiments/hero/runs/g-online --model-dir "$MODEL_DIR" --ids ids.json
python3 "$H/prepare.py" offline experiments/hero/runs/g-offline --model-dir "$MODEL_DIR" --ids ids.json --load "$PACK_DIR"

python3 "$H/prepare.py" A experiments/hero/runs/A --model-dir "$MODEL_DIR" --doc doc.txt --query "$QUERY"
python3 "$H/prepare.py" C experiments/hero/runs/C --model-dir "$MODEL_DIR" --doc doc.txt --query "$QUERY" \
  --profile "$C_PROFILE" --load "$PACK_DIR"
python3 "$H/prepare.py" E experiments/hero/runs/E --model-dir "$MODEL_DIR" --doc doc.txt --query "$QUERY" \
  --profile "$E_PROFILE" --load "$PACK_DIR"
```

`ids.json` is an integer array. Use `[DOC]` to delimit documents and `[TLE]` and `[PAR]` to mark titles and paragraphs. Each new output directory contains `models.ini`, `env.json` and `request.json`. Generation adds `decode-template.json`. The script refuses to overwrite existing directories.

### Offline Prepack and pacing

Use `prepare.py online` with `--dump "$PACK_DIR"` in a separate preparation job. Use a new dedicated directory and check available space in advance. Verify group files against the model, build and layout. Load them in a fresh process with `--load`. Never combine dump and load or count a dump run toward the Online baseline. The [child environment adapter](../../tools/server/generation-prepack-child-env.h) requires nine groups, HTP0 Prefill and CPU handoff. The measurement script rejects incomplete group coverage and load misses.

Some historical Generation comparisons used a 300 ms minimum interval between Prefill batch starts. The default build has no additional wait. To reproduce the paced protocol, run `git apply experiments/hero/pace-300ms.patch` in a separate worktree and rebuild. Use the same paced binary across all three modes. `COLD_PREFILL_PACE` records actual waiting time, included in TTFT. Report paced and unpaced trials separately. Use the standard binary for RAG.

## 4. Calibration and measured trials

**Memory calibration.** Each C/E workload requires a matching request, model paths, group count and concurrency. Start with a separately authorized diagnostic run that passed external resource checks. Its directory must contain `request.json`, `models.ini`, `response.json`, `server.log`, `memory-fast.csv` and `memory-runtime.tsv`. The diagnostic request has `memory_diagnostic: true`. It must exercise all three retries and overlapping reranker branches. Archive diagnostic and measured runs separately.

```sh
python3 experiments/hero/qualify.py C calibration/C bounds-C.json
python3 experiments/hero/qualify.py E calibration/E bounds-E.json
```

The tool estimates incremental memory peaks from `LOAD_BEGIN` through `UNLOAD_END` and charges the planner separately during the first embedding residency interval. It takes the larger of the historical floor and the observed increment plus uncertainty, with an overall 200 MB margin. Sample gaps must be below 100 ms. The calibration threshold is a drop below 2,490,000,000 bytes. `floors.json` is not an admission profile. The 256 MiB SwapFree drop tolerance is independent of the memory budget.

Deploy each profile to the corresponding `--profile` path. Verify that its `request` matches the measured request and check model hashes independently. The server also checks loading state, concurrency, reservations and pressure. Never reuse a profile from a different document or use a measured trial to construct its own prior calibration.

**Device execution.** Use a supervised lab session. The reference setup requires SSH-only access, a 60-second Guard, Watchdog, Lease, a dedicated lock, memory and thermal checks, hard deadlines and cleanup scoped to the job. At preflight, during execution and at postcheck, `/data` must have at least 1,048,576 KiB available. Stop on missing or insufficient readings. Device authorization and deployment remain external. The client sends a single local trial and does not manage the device lifecycle.

1. Allocate a private directory, an unused port and a new process per trial. Preserve the OS page cache. Configure shared-library and DSP paths, clear residual experimental flags and set environment variables from `env.json` before starting the server. Do not execute JSON as shell code.
2. The supervisor starts `llama-server --models-max 4 --models-preset INPUT/models.ini --host 127.0.0.1 --port PORT` on the device. Use a limit of 1 for Generation. Before timing, confirm the router is healthy, target models are unloaded and monitors are active.
3. Place `monotonic` beside `client.sh`. Run `sh client.sh INPUT NEW_RESULT_DIR PORT` through the supervisor on the device. RAG uses `/v1/rag`. Generation posts Prefill to `/completion` and sends CPU Decode to the same endpoint with the returned handoff handle. Timing and inference must use the same device clock.
4. Keep the full server log and response. Put the two external memory traces in the client result directory. Check HTTP status, safeguards, artifact integrity and cleanup before counting a run. Keep rejected, failed and diagnostic samples separately.

## 5. Recompute metrics

```sh
python3 experiments/hero/metrics.py resident results/g-resident
python3 experiments/hero/metrics.py online results/g-online
python3 experiments/hero/metrics.py offline results/g-offline
python3 experiments/hero/metrics.py A results/A
python3 experiments/hero/metrics.py C results/C
python3 experiments/hero/metrics.py E results/E
```

| Field | Definition |
| --- | --- |
| `cold_ttft_s` | Generation request to first CPU content token, including on-demand loading |
| `loaded_ttft_s` | Cold TTFT less the generator's load interval, retaining handoff and pacing waits |
| `cold_e2e_s` | First RAG model load to last visible token, excluding EOS and teardown. C/E use residency timestamps. A estimates load start from the first node and relative log times |
| `request_e2e_s` | Workflow request start to last visible token |
| `visible_tokens` | Tokens excluding the final Qwen3 EOS, ID 151645 |
| `drop_B` | First `mem_baseline_B` in `memory-runtime.tsv` minus minimum `MemAvailable_bytes` in `memory-fast.csv`. Omitted if both traces are absent |
| `under_budget` | Whether the measured C/E drop is below 2,500,000,000 bytes when memory traces exist |

Compare identical inputs, actual retry and output counts, pacing and sampling windows. Investigate missing clocks, unexpected EOS, incomplete Prepack coverage and inconsistent Tree or Ring events in the original logs. When aggregating trials, state the number of samples, statistic and failure reasons.
