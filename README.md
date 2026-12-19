# local-llm-cuda — 自研 Windows 消费级 N 卡本地 LLM 推理引擎

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![build](https://github.com/Siselea/local-llm-cuda/actions/workflows/build.yml/badge.svg?branch=main)](https://github.com/Siselea/local-llm-cuda/actions/workflows/build.yml)

面向 Windows + 消费级 NVIDIA 显卡的自研 LLM 推理引擎（C++17 + CUDA，NVRTC 运行时编译
kernel，cuBLAS/cudart 通过 pip 的 NVIDIA wheels 动态加载，无 MSVC / CUDA Toolkit 依赖）。

> **本项目不包含任何模型权重。** 模型需自行下载并遵守其各自许可证；引擎只是一个运行时。

> **v0.1.15 精简版**：本版把代码量削减了 52%（96,384 → 46,004 行 C++/CUDA）。
> 已移除：HTTP 服务与 WebUI、Win32 图形启动器（`launcher.cpp` + `launcher.exe`）、
> GES 调度实验、MTP 投机解码、MoE 专家 CPU 卸载、`tools/` 工具链。
> 当前只保留命令行引擎：`info` / `ir` / `plan` / `run` / `models` / `cuda-check`。
> 历史版本（v0.1.14 及之前）请看 git tag / Releases。

---

## 亮点（在一张 RTX 3060 12GB 上）

- **稠密 / MoE / MLA / hybrid SSM 全打通**：llama-like dense、DeepSeek-V2 MLA、Qwen3.5 hybrid
  Gated DeltaNet + MoE、Qwen4-35B-A3B（qwen4exp：超连接、PLE、QSA indexer）。
- **MoE 自动放置决策器**：`auto` 档在装载前实测“显存 / 主机内存”，自动选择 `gpu` /
  `vram+ram split`，按层粒度决定多少专家上 GPU。
- **热专家 pin（`expert-pin-file`）**：按专家频率把最热的 N 个专家钉在 GPU、其余在主机，
  路由 id 重映射以保持 logits 不变。
- **融合 Q4_K/Q5_K/Q6_K/Q8_0/Q5_1/IQ4_XS 专家内核**、**逐层 CUDA Graph**、
  **int8 dp4a GEMV**、**fp16 tensor-core prefill GEMM**、**KV q8_0/q4_0/f16 量化**、
  **ctx 自适应**、**确定性 greedy decode**。

---

## 性能实测（真实机器，非合成 benchmark）

测试条件：**RTX 3060 12 GB**，i5-10400F（6C/12T），32 GB DDR4，Windows 11，`ctx=1024`、
KV `f32`、greedy decode、`expert-pin-file` 128（自动取 64）。

| 模型 | 量化 | 大小 | decode | 说明 |
|---|---|---:|---:|---|
| Qwen4-35B-A3B | IQ4_XS | 18.6 GB | **17.9 tok/s**（55.8 ms/token） | 40 层 qwen4exp MoE，256 专家 top-8，pin 64 |
| DeepSeek-Coder-V2-Lite | Q5_K_M | 11.85 GB | 见 docs/reports | MLA + MoE |

（更快/更慢取决于显存余量；`--threads`、`--gpu-layers`、`--expert-pin-top` 可调。）

---

## 快速开始（Windows 11 x64）

### 1. 依赖

- Windows x64、NVIDIA 显卡（驱动版本 ≥ 527.41，CUDA 12）
- [ziglang](https://pypi.org/project/ziglang/) `>= 0.13`（`python -m pip install ziglang`）
- 可选但推荐：pip 的 `nvidia-cublas-cu12` / `nvidia-cuda-nvrtc-cu12` wheels（无需装 CUDA Toolkit）

### 2. CUDA 依赖自检（`cuda-check`）

```
build\engine.exe cuda-check            # 文本报告
build\engine.exe cuda-check --json     # 机读 JSON
```

逐项检查 NVIDIA 驱动、NVRTC（+ builtins）、cuBLAS（+ cublasLt）、可选 cudart，
失败时给出缺失 DLL、Win32 错误码（126/127/193）与安装建议；不 `cuInit`、不分配显存。
退出码 0 = 必需组件齐全。

### 3. 构建

```
pip install ziglang
bash build.sh
```

生成 `build/engine.exe` 与 `build/test_*.exe`。不依赖 MSVC / CUDA Toolkit。
CPU 基线固定 `-mcpu=x86_64_v3`（无 AVX-512）。

### 4. 命令行

```
engine info   <model.gguf>                 解析 IR 摘要 + 校验
engine ir     <model.gguf> [--out FILE]    导出完整 IR (JSON)
engine plan   <model.gguf> [--ctx N] ...   预算 / 逐层放置计划
engine run    <model.gguf> --ids 1,2,3 --n 8   贪心生成 N 个 token
engine models [--json|--plain|--tsv]       列出扫描到的 GGUF 模型
engine cuda-check [--json]                 CUDA 依赖自检
```

常用全局选项：`--ctx N`、`--threads N`、`--gpu-layers N`、`--kv-type f32|q8_0|q4_0|f16`、
`--expert-pin-file FILE --expert-pin-top N`、`--config FILE`、`--print-config`、
`--no-interactive`（脚本/CI 用）。全部配置键与说明见 `engine.exe run --print-config`
和 `docs/CONFIG.md`。

---

## 架构与模块

| 文件 | 说明 |
|---|---|
| `src/gguf.cpp` | GGUF 读取、mmap |
| `src/ir.cpp` | 模型 IR（层类型、MoE、SSM、注意力描述）与校验 |
| `src/planner.cpp` | 显存/内存预算与逐层放置计划 |
| `src/cuda.cpp` / `src/cublas.cpp` / `src/cuda_precheck.cpp` | CUDA 驱动/cuBLAS 动态加载与依赖预检 |
| `src/kernel_select.cpp` | GEMV kernel 选择与校准 |
| `src/qwen35.cpp` / `src/qwen4exp.cpp` | Qwen3.5 / Qwen4 qwen4exp 架构加载与前向 |
| `src/runner.cpp` | 推理主循环、MoE 路由与融合 kernel、CUDA Graph |
| `src/cpu_matvec.cpp` | CPU 量化 GEMV/反量化（MoE CPU 侧专家） |
| `src/quant_iq.cpp` | IQ4_XS / IQ4_NL 反量化 |
| `src/tokenizer.cpp` / `src/sampler.cpp` | 分词与采样 |
| `include/engine/kernels.h` | NVRTC 编译的 CUDA kernel 源码 |

---

## 支持的模型与格式（如实）

- GGUF（Q4_0/Q4_K/Q5_0/Q5_1/Q5_K/Q6_K/Q8_0/IQ4_XS/IQ4_NL，F32/F16/BF16）
- safetensors 目录：llama-like dense、DeepSeek-V2 MLA、Qwen3.5
- 实测模型：DeepSeek-Coder-V2-Lite-Q5_K_M、Huihui-Qwen3.6-35B-A3B-Q4_K_M、
  Qwen3.5-9B、Qwen4-35B-A3B（`trunk40-UD-IQ4_XS.gguf` + PLE 表 shard）

## 已知限制

- 无 HTTP 服务 / WebUI / 图形启动器（v0.1.15 已移除）。
- SSD 专家流式仍为占位接口（未实现）。
- Qwen4-35B-A3B 需配合 `--expert-pin-file`（见 `docs/reports/QWEN4EXP-HOT-PIN.md`）。
- 量化类型子集见 `engine info` 的校验错误信息。

---

## 测试与 CI

```
bash build.sh          # 构建 engine + 全部测试目标
build\test_xxx.exe     # 单个测试
```

CI 在 `.github/workflows/build.yml`：windows-latest 上全量构建 + PE subsystem 检查；
`release.yml` 在 tag 上打包 `engine.exe` + `engine.cfg.example` + `README.md`。

## 文档索引

- `docs/CONFIG.md` — 配置键
- `docs/reports/` — 性能/对拍/审查报告（`INDEX.md` 为索引）
- `docs/design/qwen4exp-port-spec.md` — Qwen4 qwen4exp 移植规格
- `docs/design/qwen4exp-loader-gaps.md` — Qwen4 加载缺口
- `docs/reports/QWEN4EXP-PORT.md` / `docs/reports/QWEN4EXP-HOT-PIN.md` — Qwen4 移植与 pin 报告
- `docs/BUILD-PORTABILITY.md`、`docs/CPU-INT8.md`、`docs/GRAPH-INVARIANTS.md`

## 许可与第三方

MIT（见 `LICENSE`）；第三方组件见 `THIRD-PARTY.md`。

