# Hybrid-RAG | HeRo

[English](README.md) · **简体中文**

本项目在 llama.cpp 服务端实现了面向 8Gen5 移动平台的检索增强生成。HeRo 负责规划、证据选择与重检索，并协调 NPU Prefill 和 CPU Decode。研究代码包含分层加卸载、模型驻留、Tree SD 和 Shared Ring。

**[实验说明与复现步骤](experiments/hero/README.zh-CN.md)** · [模型预设和工具](experiments/hero/) · [Snapdragon 后端](docs/backend/snapdragon/README.md)

## 研究内容

| 实验 | 对照方案 | 测量口径 |
| --- | --- | --- |
| 单独生成 | 模型常驻、九组 Online Repack、九组 Offline Prepack | 2048 Token 输入，分别统计冷启动和扣除加载时间后的首字时延 |
| 规划式 RAG | A 常驻、C 控制内存、E 控制内存并启用 Tree SD 和 Shared Ring | 4、6、8、10 KiB 文档，最多三轮重检索，从首次加载模型计至最后一个可见 Token |

C、E 两组的内存预算是相对请求前的 MemAvailable 最多下降 2.5 GB。单独生成和 A 组不受该项研究预算约束。测试文档、模型权重、离线预打包文件和实验室设备管理系统由运行方提供。实验数据来自一台 8Gen5 参考设备，其他设备的运行库、内存与温控配置可能不同。

## Linux 快速开始

在仓库根目录执行以下命令，无需下载模型。需要 CMake、C++17 工具链、GNU coreutils 和 Python 3.10 或更高版本。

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

主机测试覆盖调度、内存准入、重检索、任务取消、环形缓存读取和指标计算。真机测量需要 Android Hexagon 后端、匹配的模型、相应工作负载的内存校准配置及受控设备环境。

## 代码索引

| 模块 | 源文件 |
| --- | --- |
| 规划、证据与检索 | [核心逻辑](tools/server/server-agentic-core.cpp)、[工作流](tools/server/server-agentic-workflow.cpp)、[调度器](tools/rag/scheduler/) |
| 模型生命周期与内存准入 | [路由器](tools/server/server-agentic-rag.cpp)、[驻留管理](tools/server/server-agentic-residency.h) |
| 异构生成 | [状态交接](tools/server/server-generation-handoff.cpp)、[执行器](tools/server/server-generation-executor.cpp)、[上下文](tools/server/server-context.cpp) |
| 离线预打包与解码控制 | [权重加载](src/llama-model.cpp)、[子进程环境](tools/server/generation-prepack-child-env.h)、[Tree 与 Ring 开关](tools/server/generation-d1-scope.h) |
| Shared Ring | [权重流](src/llama-stream.cpp)、[合成测试](tests/test-ring-stream.cpp) |
| 实验工具 | [请求准备](experiments/hero/prepare.py)、[内存校准](experiments/hero/qualify.py)、[指标复算](experiments/hero/metrics.py) |

保留 [llama.cpp 原版说明](README.llama.cpp.md)、[项目许可证](LICENSE)和[第三方许可声明](licenses/)。
