# Hybrid-RAG | HeRo

**English** · [简体中文](README.zh-CN.md)

On-device retrieval-augmented generation for 8Gen5. The project integrates the HeRo experiments into the llama.cpp server. It includes the planner, evidence selection and retry logic, NPU-to-CPU generation handoff, layer paging, model residency, Tree SD and Shared Ring.

**[实验说明与复现步骤 / Experiment guide](experiments/hero/README.md)** · [Model presets and tools](experiments/hero/) · [Snapdragon backend](docs/backend/snapdragon/README.md)

## Experiments

| Study | Comparisons | Measurement |
| --- | --- | --- |
| Generation | Resident, nine-group Online Repack, nine-group Offline Prepack | Cold and load-adjusted TTFT for 2,048 input tokens, NPU Prefill and CPU Decode |
| Planner-driven RAG | A resident, C memory-managed, E memory-managed with Tree SD and Shared Ring | First model load to last visible token for 4, 6, 8 and 10 KiB documents, up to three retrieval retries |

C and E use a 2.5 GB request-relative MemAvailable drop budget. Generation-only and A have no such study budget. The input fixtures, weights, prepacked artifacts and private device infrastructure are external to this repository. Measurements cover a single 8Gen5 handset. Runtime versions, memory configurations and thermal policies vary across devices.

## Linux quick start

Run the model-free checks from the repository root with CMake, a C++17 toolchain, GNU coreutils and Python 3.10+.

```sh
cmake -S . -B build-hero -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build-hero --target llama-server -j 4
sh experiments/hero/test-host.sh build-hero
python3 -B -m unittest discover -s experiments/hero -v
```

The host tests exercise scheduling, memory admission, retries, cancellation, ring reads and measurement logic. Device timing requires the Android Hexagon backend, matching models, a calibrated profile for each managed workload and a supervised device session.

## Code map

| Component | Source |
| --- | --- |
| Planner, evidence and retrieval | [Core](tools/server/server-agentic-core.cpp), [workflow](tools/server/server-agentic-workflow.cpp), [scheduler](tools/rag/scheduler/) |
| Model lifecycle and memory admission | [Router](tools/server/server-agentic-rag.cpp), [residency manager](tools/server/server-agentic-residency.h) |
| Heterogeneous generation | [Handoff](tools/server/server-generation-handoff.cpp), [executor](tools/server/server-generation-executor.cpp), [context](tools/server/server-context.cpp) |
| Offline Prepack and decode controls | [Model loader](src/llama-model.cpp), [child environment](tools/server/generation-prepack-child-env.h), [Tree and Ring settings](tools/server/generation-d1-scope.h) |
| Shared Ring | [Weight stream](src/llama-stream.cpp), [synthetic tests](tests/test-ring-stream.cpp) |
| Experiment preparation and analysis | [Requests](experiments/hero/prepare.py), [calibration](experiments/hero/qualify.py), [measurements](experiments/hero/metrics.py) |

See the [original llama.cpp documentation](README.llama.cpp.md). See [LICENSE](LICENSE) and [licenses](licenses/) for the existing license and third-party notices.
