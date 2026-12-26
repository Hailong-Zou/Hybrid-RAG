# HeRo on 8Gen5

[English](README.md) · **简体中文**

本目录提供 Hybrid-RAG 的真机实验配置、请求客户端、主机测试和日志分析工具。推理逻辑编入仓库的 `llama-server`。只运行主机测试无需模型、手机或厂商 SDK。参考数据来自一台 8Gen5 手机，其他设备的运行库、内存大小和温控策略可能不同。

## 1. 在 Linux 上检查代码

从仓库根目录运行。需要 CMake、C++17 编译器、C 编译器、POSIX shell、GNU coreutils 和 Python 3.10+。Python 代码只用标准库。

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

主机测试覆盖规划与证据选择、并行重排、重检索、驻留准入、解码任务取消、线程预算和 Shared Ring。传入构建目录时增加真实 Ring 实现的合成读测试。Python 的客户端测试用本地桩替代 curl。更完整的并发检测可运行 `sh tests/run-agentic-unit.sh asan` 或 `sh tests/run-agentic-unit.sh tsan`。

## 2. 两组实验

| 研究问题 | 模式 | 配置 |
| --- | --- | --- |
| 2048 Token 的 Generation 首字时延 | `resident` | 权重常驻，关闭分层和预打包 |
| 同上 | `online` | 九组加卸载，运行时 Repack |
| 同上 | `offline` | 九组加卸载，加载提前生成的 Prepack |
| 完整 RAG 的端到端时延 | `A` | 常驻基线，无分层，无 HeRo 驻留预算 |
| 同上 | `C` | 生成模型分九组，Offline Prepack，HeRo 管理模型驻留 |
| 同上 | `E` | C 组加 Tree SD 和 Shared Ring，关闭 ConFLayer |

**Generation** 仅使用 Qwen3-4B，Prefill 在 HTP0，Decode 在 CPU。Context 2304，Batch/Ubatch 128/128，4 线程，seed 1234，温度 0.1，输出上限 32，遇 EOS 停止。输入是含模板和问题的 2048 个实际 Token ID。所有对照组必须共用同一份 ID 数组。

**RAG** 使用文档和查询编码器、Planner、Reranker、Generator 四个角色。一次初检，最多三轮重检索，top-k 20、top-n 5。生成上下文为 2048，输出上限 32。实验文档按 UTF-8 字节数分为 4、6、8、10 KiB。文档字节数与生成模型实际 Prefill 长度分别记录。`workflow.json` 中的充分性阈值来自选定证据分数的研究配置，只用于该协议。不同文本可能提前结束重检索，应核验 `retries` 后再比较。

C/E 的预算为 2,500,000,000 字节。只有生成模型使用分层加卸载。E 组的 Tree SD、双槽 Shared Ring 和 4 层读取块由 [generation-d1-scope.h](../../tools/server/generation-d1-scope.h) 限定在生成子进程。九组 NPU 权重与 CPU 侧的环形读取块是两种不同的划分。

## 3. 构建目标与输入

Android 真机需要 arm64-v8a NDK、Hexagon SDK、Hexagon 工具链和与设备匹配的 HTP 运行库。参考 [Snapdragon 后端说明](../../docs/backend/snapdragon/README.md) 配置 SDK。下列选项按实验构建记录列出，通用 Snapdragon 预设的 OpenMP、OpenCL 和 API 等级可能不同。Linux 主机构建无法替代 Android 构建。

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

模型文件需自行准备。内置模板要求在同一设备目录下提供下列文件。`floors.json` 里有参考模型的 SHA-256 和策略下限，实验前须独立核对实际文件。模板不会根据名称验证权重。替换权重后需重新校准。

| 角色 | 预设名称 | 文件 |
| --- | --- | --- |
| 文档和查询编码 | `qwen3-embedding-0.6b` | `Qwen3-Embedding-0.6B-Q8_0.gguf` |
| 规划 | `qwen3-planner-1.7b` | `Qwen3-1.7B-Q4_0.gguf` |
| 重排 | `qwen3-reranker-0.6b` | `Qwen3-Reranker-0.6B-q8_0-rank-fixed.gguf` |
| 生成 | `qwen3-4b` | `Qwen3-4B-Q4_0.gguf` |

重排模型使用实验中的 rank 修正版。仓库不附带 GGUF、预打包权重、私有测试文档、设备凭据或后台管理脚本。下列示例中 `MODEL_DIR`、`PACK_DIR`、`C_PROFILE` 和 `E_PROFILE` 是设备上的绝对路径，输入文本与 ID 文件来自运行准备脚本的本机。建议将生成物放到仓库外。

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

`ids.json` 是整数数组。文档使用 `[DOC]` 分隔段落，`[TLE]` 和 `[PAR]` 标识标题与正文。脚本只生成新目录，不覆盖已有试验。每份配置包括 `models.ini`、`env.json`、`request.json`。单独生成另有 `decode-template.json`。

### Offline Prepack 与限速对照

预打包准备阶段可用 `prepare.py online` 加 `--dump "$PACK_DIR"`，交由独立的准备任务运行。使用新的专属目录，预先核对可用空间。确认分组文件和模型、构建、布局匹配后，另起进程用 `--load`。同一任务不能同时 dump 和 load。带 dump 的运行不能计入 Online 基线。根据 [子进程适配代码](../../tools/server/generation-prepack-child-env.h)，仅九组 HTP0 Prefill + CPU Decode 可使用这一路径。分析脚本要求九组均命中，不接受加载回退。

历史 Generation 对照还使用过连续 Prefill 批次起点至少间隔 300 ms 的版本。默认源码没有附加等待。需要复现该口径时，在单独工作树中执行 `git apply experiments/hero/pace-300ms.patch` 后重新构建，三组使用同一限速版本。`COLD_PREFILL_PACE` 记录实际等待，已计入首字时延。原速和限速结果分开统计，完整 RAG 使用原速版本。

## 4. 校准与正式运行

**内存校准。** C/E 正式请求需要与实际请求、模型路径、组数和并发方式一致的驻留配置。使用已获准且通过外部资源门禁的独立诊断归档。目录中应有 `request.json`、`models.ini`、`response.json`、`server.log`、`memory-fast.csv` 和 `memory-runtime.tsv`。诊断请求带有 `memory_diagnostic: true`，必须实际覆盖三次重检索和两路重排重叠。诊断与正式实验分开归档。该工具不签发实验许可。

```sh
python3 experiments/hero/qualify.py C calibration/C bounds-C.json
python3 experiments/hero/qualify.py E calibration/E bounds-E.json
```

脚本基于 `LOAD_BEGIN` 到 `UNLOAD_END` 的增量峰降，单独核算首次编码器驻留期间嵌套的 Planner。以测得增量加不确定性余量，与历史策略下限取较大值，整体预留 200 MB。输入采样空档需小于 100 ms，历史校准门槛为峰降小于 2,490,000,000 B。`floors.json` 不是可直接准入的配置。脚本保留实验的 256 MiB SwapFree 下降容差，它与整程内存预算是不同指标。

在正式运行前，将输出的配置部署到各自的 `--profile` 路径。校验输出中的 `request` 与正式请求一致，模型哈希与实际文件一致。服务器还会检查加载状态、并发、预留和压力。不能使用其他文档的 profile 代替本次校准，也不能用正式运行的结果反填事前校准。

**设备运行。** 使用实验室既有的受控运行环境。8Gen5 要求 SSH-only、60 秒 Guard、Watchdog、Lease、独立锁、内存和温控等资源门禁、硬截止及定向回收。预检、运行中和收尾时 `/data` 可用空间均须至少 1,048,576 KiB，读数缺失或不足即停止。设备控制器、授权与部署路径独立管理。仓库中的客户端只负责发送一次本机请求，不接管设备生命周期。

1. 为每轮分配一个隔离目录、空闲端口和新进程，保持系统页缓存。按部署环境设置动态库与 DSP 搜索路径，清除上一轮遗留的实验开关，在启动进程前加载 `env.json` 的键值。不要把 JSON 当作 shell 脚本执行。
2. 受控启动器在设备上执行 `llama-server --models-max 4 --models-preset INPUT/models.ini --host 127.0.0.1 --port PORT`，单独生成将上限改为 1。仅在路由器健康、相应模型尚未加载、监控已启动时开始计时。
3. 把 `monotonic` 放在 `client.sh` 同一目录下。由控制器在设备上执行 `sh client.sh INPUT NEW_RESULT_DIR PORT`。RAG 请求走 `/v1/rag`。Generation 先向 `/completion` 发送 Prefill 请求，读取 handoff handle，再向同一路径发送 CPU Decode 请求。计时和推理必须在同一台设备上。
4. 保存该轮完整 `server.log` 和响应。将外部采集的 `memory-runtime.tsv`、`memory-fast.csv` 与客户端输出置于同一结果目录。核验 HTTP、保护记录、结果完整性及回收状态后，再统计有效轮次。拒绝、失败和诊断数据保留在独立记录中。

## 5. 复算指标

```sh
python3 experiments/hero/metrics.py resident results/g-resident
python3 experiments/hero/metrics.py online results/g-online
python3 experiments/hero/metrics.py offline results/g-offline
python3 experiments/hero/metrics.py A results/A
python3 experiments/hero/metrics.py C results/C
python3 experiments/hero/metrics.py E results/E
```

| 字段 | 定义 |
| --- | --- |
| `cold_ttft_s` | Generation 请求发起至首个 CPU 内容 Token，含按需加载 |
| `loaded_ttft_s` | 冷启动 TTFT 扣除 Generation 模型的 `MODEL_LOAD_BEGIN` 到 `MODEL_LOAD_END`，保留交接和限速等待 |
| `cold_e2e_s` | RAG 首次模型加载到最后一个可见 Token，不计 EOS 和最终释放。C/E 使用驻留事件时间，A 由首节点与加载日志的偏移估算 |
| `request_e2e_s` | 工作流请求开始到最后一个可见 Token |
| `visible_tokens` | 实际生成的内容 Token 数，去掉尾部 EOS。此协议使用 Qwen3 的 EOS ID 151645 |
| `drop_B` | `memory-runtime.tsv` 首行的 `mem_baseline_B` 减去 `memory-fast.csv` 最小的 `MemAvailable_bytes`。两份文件同时缺省则不报告 |
| `under_budget` | 有内存记录时，对 C/E 检查 `drop_B < 2500000000` |

`metrics.py` 针对所列 8Gen5 研究协议。比较前核对相同输入、实际重检索次数、生成 Token 数、限速设置及采样区间。时间戳缺失、非预期 EOS、九组命中不完整或 Tree/Ring 轨迹与指定模式不符时应检查原始日志。单次结果只描述该轮，跨轮汇总需同时报告样本数、所用统计量和失败原因。
