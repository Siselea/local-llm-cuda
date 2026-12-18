# GES — GPU Energy Super · 实现与实测报告

| 项 | 值 |
|---|---|
| 日期 | 2026-12-18（Asia/Shanghai） |
| 基线 | local-llm-cuda `ff4e169`（v0.1.14 之后） |
| 平台 | Windows x64 · NVIDIA RTX 3060 12 GB（SM 8.6，28 SM）· 驱动 621.47 · CUDA 12.9 |
| 需求原文 | `C:\Users\32040\Desktop\提示词.txt`（GES — GPU Energy Super，645 行） |
| 配套文档 | `docs/GES-PHASE0-AUDIT.md`（Phase 0 只读审计，419 行）· `docs/GES-ENERGY-DESIGN.md`（实现级设计，1498 行） |
| 旧 GES | `docs/GES-DESIGN.md` / `docs/GES-ROTATION-DESIGN.md` 是旧的 *Grouped Expert Splitting* 原型（已测负结果），与本报告同名但无关 |

## 0. 结论（先读这一节）

**GES（GPU Energy Super）已按提示词的架构落成可构建、可配置、可测试、默认关闭的实现；但在本机 RTX 3060 的实测中，它没有带来吞吐或能耗收益，反而更慢。** 因此默认 `ges_mode = off`，本报告把它作为一条**诚实的负结果 + 可观测性工具**交付，不宣传收益。

- 端到端 decode（3 次重复均值）：DeepSeek-Coder-V2-Lite-Q5_K_M 关闭 GES 43.84 ms/token；`performance` 46.34 ms/token（**+5.7%**）；`balanced`（动态反馈，无 NVML）46.61 ms/token（**+6.3%**）。
  Huihui-Qwen3.6-35B-A3B-Q4_K_M 关闭 GES 40.63 ms/token；`performance` 42.47 ms/token（**+4.5%**）；`balanced` 42.75 ms/token（**+5.2%**）。
- 所有 GES 配置的生成 token 序列与基线**逐 token 相同**（DeepSeek n=32、Huihui n=16 全等）。
- 打开 `ges_energy`（NVML 逐层功率采样）后额外约 **+12.6 ms/token（+27%）**：DeepSeek `energy` 模式 59.68 ms/token（单次全采样实测）；`balanced` 59.53 ms/token、`performance` 59.20 ms/token（采样会显著抢占 decode 的时间）。
- 微基准（`test_ges_kernel`，CUDA event）：非 GES 融合层 172.6 µs；GES 内核在**任何**受限 CTA 预算下都更慢——budget 32 → 186.7 µs、16 → 194.2 µs、8 → 224.3 µs、4 → 299.2 µs、1 → 906.0 µs（最多 5.2×）。满预算（budget == tiles）与基线同量级（175.8 µs，约 +2%）。
- 原因：单 token decode 时 top-k 个专家槽位工作量完全相同且为 **memory-bound 的 GEMV**；融合 kernel 的 `grid = 64 tiles × 8 槽位 = 512 CTA` 已足够填满 28 SM。削减某槽位的 CTA 预算不会把工作搬给空闲单元，只会把该槽位的行循环拉长；控制器在 balanced 模式下很快爬到上限。真正有再平衡空间的 prefill / 多 token（每专家 token 数不等）不在本次 MVP 的融合路径里。

```
一句话: GES 的机制（per-slot CTA 预算 + 反馈控制）实现了、验证了、测到了；在当前形状的单 token decode 上它只增开销，不增收益。
```

## 1. 范围与架构落点（提示词 PART 3 → 本仓库）

提示词描述的 GES 参考架构为 Core / Workload Profiler / Compute Estimator / Dynamic Resource Scheduler / Tensor Core Executor / Resource Reclaimer / Energy Monitor / Feedback Controller。本次落点：

| 提示词组件 | 本仓库落点 | 状态 |
|---|---|---|
| GES Core | `include/engine/ges.h`（258 行）+ `src/ges.cpp`（449 行）：纯逻辑，无 CUDA / NVML 依赖，可单元测试 | 已实现 · `test_ges_core` 73 checks |
| Workload Profiler | `ges::Profiler`（`record(layer, expert, tokens, hidden, inter, quant_bits, hw, slot_budget, time_ms, …)`、`top_expert()`）；runner 每层记录活跃专家槽位 | 已实现 |
| Compute Estimator | `ges::estimate_work(tokens, hidden, inter, quant_bits, …)`：算术强度、tiles（`ceil(inter/8)`）、字节量、时间/能耗估计 | 已实现 |
| Dynamic Resource Scheduler | `ges::Scheduler::schedule(LayerWorkload)`：把「每层总信用 C（CTA 数，按 gate/up 的 tiles 计）」分给活跃槽位，带优先级/aging、最小 1 CTA、clamp、unused / reclaimed 统计；`policy_credit()` 给策略池默认值（`SM × 每 SM CTA 上限 = 28×8 = 224`）；`end_layer()` 做层末账本更新 | 已实现 |
| Tensor Core Executor | `include/engine/kernels.h` 新增 `moe_gateup_silu_ges` / `moe_down_scatter_ges`（各 +64 行）：融合 gate/up/SiLU 与 down+scatter 的 per-slot **CTA 预算**变体。预算只决定该槽位这一层用多少 CTA、每个 CTA 用 grid-stride 多走几行；**每一行输出仍精确算一次，不跳算、不降精度、不改 top-k** | 已实现 · `test_ges_kernel` 45 checks |
| Resource Reclaimer | 无物理资源回收：CTA 预算不是 SM 独占。`Scheduler::end_layer` 统计未用/被压的信用（`reclaimed`、`unused`），信用按层重新分配，不跨层累积 | 按设计省略（见限制） |
| Energy Monitor | `include/engine/ges_energy.h`（216 行）+ `src/ges_energy.cpp`（878 行）：`nvml.dll` 动态加载；`NvmlMonitor` 采样功率/温度/SM 利用率/显存；`EnergyIntegrator` 梯形积分；`EnergyAccumulator` 出 `EnergySnapshot`；`energy_sample_json` / `energy_snapshot_json` | 已实现 · `test_ges_energy` 426 checks |
| Feedback Controller | `ges::FeedbackController`：对「总 CTA 信用」做带 EMA 平滑、迟滞、冷却的爬山式反馈；Balanced 目标 = 每层 event 时间（ms），Energy 目标 = 每层能耗（ms × W）；限制在 `[lo,hi]` | 已实现 |
| 三模式 | `ges_mode`: `off`（默认，逐位等于基线） / `performance`（满预算、无控制器） / `balanced`（ms/layer 反馈） / `energy`（J/layer 反馈 + NVML，不可用时回退 Balanced 语义） | 已实现 |
| 静态分配（A/B 中的 B） | `ges_credit > 0` 钉死总信用并关闭控制器；或 `balanced` + `ges_feedback=false` 用策略池默认 | 已实现 |
| CUDA Graph / 设备路由 / prefill | 未覆盖：GES 仅作用在 **host-routed 融合 decode** 分支（`n_tokens == 1`、全部专家在 GPU、`dev_route=false`、`deterministic=off`）；其它路径原样走旧内核 | 明确不在 MVP 内 |

### 1.1 为什么只改融合 decode kernel

旧 GES 的原型负结果（`GES-DESIGN.md` / `GES-ROTATION-DESIGN.md`，HEAD 已提交）已经证明：逐专家独立 kernel、逐专家 GEMV 链、SM 物理划分都显著慢于现役融合 kernel（融合层 ~178.6 µs vs 独立内核 424.1 µs / 层）。因此本次唯一物理落点是给现役融合 kernel 增加 per-slot CTA 预算参数与 grid-stride 行循环，**不新建 per-expert stream / context / kernel**。

## 2. 配置项（`src/config.cpp` 新增 29 行；均为 `[config]` 键，环境变量 / CLI 同名映射）

| 键 | 默认 | 含义 |
|---|---|---|
| `ges_mode` | `off` | `off`（基线）· `performance` · `balanced` · `energy` |
| `ges_credit` | `0` | 静态总信用（CTA 数，按 gate/up tiles 计）。0 = 策略默认 / 控制器；>0 钉死预算并关闭控制器（扫参、Static 对照用） |
| `ges_feedback` | `true` | balanced/energy 下是否让控制器调节总信用；false = 静态策略池（区分 Static 与 Dynamic） |
| `ges_energy` | `false` | 是否读 NVML 功率/能量（energy 模式强制开）；默认关，因为 NVML 逐层采样实测约 1 ms/层；不可用时 GES 继续调度并报 N/A |
| `ges_report` | `""` | JSON 报告输出路径（含 mode/layers/slots/ctas_issued/ctas_credit/ms/gate_up_ms/down_ms/scheduler/controller/energy 等）；同时 stderr 打印 `[ges]` 摘要（`ENGINE_DBG_GES=1` 时更详细） |

示例（DeepSeek 动态对照）：

```ini
# engine/build/ges_test/ds_balanced.ini 之类；或直接传给 --config
deterministic = off
dev_route = false
ges_mode = balanced
ges_feedback = true
ges_energy = false
ges_report = build/ges_test/ds_balanced.json
```

`ges_mode` 非 off 且 `deterministic=on` 时，runner 会打印一次 `[ges] deterministic=on selects the det down kernel (no CTA budget) - GES stays inactive; set deterministic=off to enable it` 并保持旧内核路径（确定性 down kernel 无预算参数）。

## 3. 改动文件清单（路径 / 原行为 / 新行为 / 原因 / 测试与验证）

| 文件 | 原行为 | 新行为 | 原因 | 测试 / 验证 |
|---|---|---|---|---|
| `include/engine/ges.h`（新增，258 行） | — | GES 纯逻辑 API：`Mode`/`parse_mode`、`Hardware`（含 `cta_capacity()`）、`estimate_work`、`Scheduler`（`schedule`/`policy_credit`/`set_credit_override`/`end_layer`/`Stats`）、`FeedbackController`、`Profiler`、`EnergyAccumulator` 的前置声明、JSON 统计 | 把调度/估算/反馈做成可单测的纯逻辑 | `test_ges_core` |
| `src/ges.cpp`（新增，449 行） | — | 上述逻辑实现：按槽位分配预算、静态池、反馈爬山、profiler、JSON | 同上 | `test_ges_core` **73 checks PASS** |
| `include/engine/ges_energy.h`（216 行）+ `src/ges_energy.cpp`（878 行）（新增） | — | NVML 动态加载与采样；梯形积分；accumulator/snapshot；JSON | 提供「能耗反馈」与 J/token 观测 | `test_ges_energy` **426 checks PASS**（含 live 采样：RTX 3060 / nvml 13.621.47 / 空闲 ~18.9 W） |
| `include/engine/kernels.h`（+64 行，均在 `kMoeFused` 末尾追加） | 原有 `moe_gateup_silu` / `moe_down_scatter`（无预算参数），每次 MoE 层 2 个 kernel | 新增 `moe_gateup_silu_ges`（参数尾部 + `int* slot_budget`, `int tiles`）与 `moe_down_scatter_ges`（+ `int* slot_budget`, `int max_budget`）。gate/up：`blockIdx.y`=槽位，x 方向 `blockIdx.x < budget[slot]` 后 grid-stride `tile += budget[slot]`；down：warp-per-row，`row = blockIdx.x*nwarp + warp; row += budget*nwarp`（因为 qrow_t 是 32-lane warp 归约）。预算 0/负 → 槽位不动；预算 > tiles → clamp | 在唯一的物理落点给每槽位可调 CTA 预算 | `test_ges_kernel` **ALL PASS 45/45**（bitwise parity for gate/up over 9 budgets + mixed + nullptr + clamp；down Q4_K/Q6_K rel_l2 ≤ 7.3e-8；per-slot probe budget [1,1,1,1,1,1,1,0] 只算 slot 0–6、slot 7 未动；NaN/边界） |
| `include/engine/runner.h`（+37 行） | — | 新增 GES 状态成员（`ges_mode_`、`ges_sched_`、`ges_ctrl_`、`ges_prof_`、`ges_energy_acc_`、`ges_nvml_`、3 个 CUDA event、2 个预算 buffer、计数器）与 `ges_init()` / `ges_write_report()`；`k_moegateup_ges_` / `k_modeown_ges_` | 承载集成状态 | 由 `test_ges_core` / 端到端 run 覆盖 |
| `src/runner.cpp`（+240/−1 行） | `run_moe` 在 host 路由融合 decode 里直接 `launch(k_moegateup_, …)` 与 `launch(k_modeown_, …)` | `ges_init()`（首次进入时读配置、判 kernel 是否存在、建 `Hardware`/`Scheduler`）；当 `ges_mode≠off` 且非 det-down 且 `nact ≤ slots_per_launch` 时：`Scheduler::schedule` → 上传 `int32` 每槽位门/上预算数组（down 预算按 `round(b* tiles_dn/tiles_gu)` 派生并 clamp 到 `[1,tiles_dn]`）→ 用 `moe_gateup_silu_ges` / `moe_down_scatter_ges` 启动 → 记录 CUDA event（`ges_ev0_/1_/2_`）时间 → 采样 NVML 功率（若开）→ `ges_prof_.record` → `Scheduler::end_layer` → `FeedbackController::observe`（balanced 用 `layer_ms`，energy 用 `layer_ms*power_w`）；析构时 `ges_write_report()` 写 JSON。新路径外代码未改；`ges_mode=off` 时一行都不进 | 把 GES 接到真实推理路径，且默认完全惰性 | 全量 `bash build.sh` 成功；`off` 路径输出与 v0.1.14 一致；tiny fixture 与两个真模型 Gen 与基线逐 token 相同 |
| `src/config.cpp`（+29 行） | 无 GES 配置 | 新增 5 个键（见 §2） | 可配置 / 可关闭 | `build/engine.exe info` / 配置解析沿用既有机制 |
| `build.sh`（+5/−1） | SRC 无 GES 源；无 GES 测试目标 | SRC 增加 `src/ges.cpp src/ges_energy.cpp`；追加构建 `test_ges_core.exe`、`test_ges_energy.exe`、`test_ges_kernel.exe` | 构建接线 | 全量 `bash build.sh` 成功（1 条既有 warning） |
| `tests/test_ges_core.cpp`（新增，424 行） | — | 73 checks：调度器公平/优先级/aging/clamp/unused/reclaimed、三模式、静态 override、控制器 EMA/迟滞/冷却/上下界、估算公式、JSON 合法性 | 纯逻辑回归 | `test_ges_core.exe` → 73 checks PASS |
| `tests/test_ges_energy.cpp`（新增，824 行） | — | 426 checks：`EnergyIntegrator` 梯形/非法输入、accumulator 窗口、JSON、NVML 假 DLL / live 采样 | 能源模块回归 | 426 passed |
| `tests/test_ges_kernel.cpp`（新增，707 行） | — | 45 checks：CUDA kernel 数值对拍 + 边界 + 预算探针；另含 CUDA event 微基准 | 内核正确性与性能 | ALL PASS 45/45 |
| `tools/ges_bench.py`（新增，878 行） | — | A/B/C/D 编排器（stdlib only）：生成变体配置、跑 engine、解析 `[time]`/`[ges]`、写 `results.json` + `report.md`；`--dry-run` 验证可用 | 复现实验 | 语法检查通过；`--dry-run` 成功生成 off/dynamic 两份配置与命令计划（本报告数字来自直接运行 + 外部采样器，不经此脚本） |
| `docs/GES-PHASE0-AUDIT.md`（新增，419 行） | — | Phase 0 只读审计：现状、热点、可行落点与优先级（P1 遥测 → P2 纯逻辑核心 → P3 有条件 per-slot 预算） | 架构决策留档 | 审计基于 HEAD `ff4e169` |
| `docs/GES-ENERGY-DESIGN.md`（新增，1498 行） | — | 实现级设计：组件、公式、调度算法、三模式、控制器、配置、集成点、测试计划、分阶段、风险、非目标 | 设计留档 | — |
| `docs/GES-ENERGY-REPORT.md`（本文件） | — | 实现与实测报告、交付清单映射、复现步骤、限制 | 交付 | — |

未改动的相关旧文件：`docs/GES-DESIGN.md`、`docs/GES-ROTATION-DESIGN.md`、`tests/test_ges_prototype.cpp`、`tests/test_ges_rotation.cpp`（旧 GES 原型与既有负结果，保留）。

## 4. 测试与验证结果

| 测试 | 结果 |
|---|---|
| `build/test_ges_core.exe` | **73 checks, 0 failures**（种子驱动，覆盖 Scheduler / Controller / Profiler / Estimator / JSON） |
| `build/test_ges_energy.exe` | **426 checks, 426 passed**（含本机 live NVML：RTX 3060，`C:\Windows\system32\nvml.dll`，nvml 13.621.47，driver 621.47，空闲功率 ~18.9 W，`total_energy_j` 可用） |
| `build/test_ges_kernel.exe` | **ALL PASS 45/45**（seed=20261218） |
| 全量 `bash build.sh` | 成功（`-Wall` 下仅 1 条既有 warning）；生成 `build/engine.exe` 与上述 3 个测试 exe |
| 回归（v0.1.14 已有能力） | `test_webui_select`、`test_cuda_precheck` 等既有测试目标仍构建；`ges_mode=off` 时 runner 走原路径，行为不变 |
| 数值一致性（端到端） | DeepSeek n=32、Huihui n=16：`off` / `performance` / `balanced` / `energy` 各配置生成的 token id 序列**逐 token 相同** |
| tiny fixture（hidden=64, inter=32, experts=4, top2） | `off` decode 0.99 ms/token；`balanced` 11.18 ms/token（在极小模型上 GES 固定开销占比大，属预期）；输出逐 token 一致；`ges_report` JSON 产出正常（14 layers / 28 slots / 309 CTAs / 1.459 ms） |

测试命令：

```bash
cd engine
PY=D:\p0\py312\python.exe bash build.sh
./build/test_ges_core.exe && ./build/test_ges_energy.exe && ./build/test_ges_kernel.exe
```

## 5. 基准测试

### 5.1 环境与方法

- GPU：NVIDIA GeForce RTX 3060，12288 MiB，28 SM，SM 8.6；驱动 621.47；CUDA 12.9（NVRTC 12.9.86）。
- 测量方式：`engine run <model> --ids … --n … --ctx 512 --config <ini> --no-interactive --yes`；取 stderr 的 `[time] prefill X ms, decode Y ms/token`。所有 GES 对比均设 `deterministic = off`、`dev_route = false`、`no_graph = true`（host 路由融合 decode 路径）。
- 重复：每个配置 **3 次**，表中为均值（括号内为 3 次范围）。
- 功率/能量：`tools/util_bin/measure_utilization.exe --wait-gpu-idle-sec 30 --interval-ms 20 -- <engine 命令>`，每 20 ms 采 NVML 功率/温度/利用率；`build/ges_test/analyze.py` 按 `[time]` 的 decode 时长反推 decode 窗口，加权算窗口内平均功率、能耗（J）、J/token、tok/J。这些是**单次**运行、窗口仅约 0.7–1.9 s 的指示性数据。
- 生成 token 与 `off` 完全相同（DeepSeek n=32 / Huihui n=16），保证比较的是同一计算。

### 5.2 内核级微基准（`test_ges_kernel`，CUDA event，Q4_K · 1 token · topk=8）

一层 = gate/up 融合 kernel + down+zero kernel；gate/up 预算 b，down 预算 `min(4b, 256)`：

| gate/up 预算 b（tiles=64 上限） | 层耗时（µs） | 相对 172.6 µs |
|---:|---:|---:|
| 基线（非 GES kernel） | 172.6（gate 111.6 + down 61.0） | 1.00× |
| 64（满） | 175.8 | 1.02× |
| 32 | 186.7 | 1.08× |
| 16 | 194.2 | 1.13× |
| 8 | 224.3 | 1.30× |
| 7 | 215.9 | 1.25× |
| 4 | 299.2 | 1.73× |
| 2 | 480.8 | 2.79× |
| 1 | 906.0 | 5.25× |

（gate/up 与 down 用同一数字预算时同趋势，1 → 1213.0 µs。数据为中位数，7 次重复 × 200 层。）

**没有任何 budget 层比基线快。** 只有满预算接近基线（内核变体多一次预算数组读取与判断，~+2%）。

### 5.3 端到端 decode 延迟（3 次重复，均值）

DeepSeek-Coder-V2-Lite-Instruct-Q5_K_M（26 MoE 层，64 专家 top-6，inter 1408，hidden 2048；GPU 常驻 11/26 层；prompt ids 1,2,3,4；n=32；ctx 512）：

| 配置 | ges 设置 | decode ms/token | 相对 A | tok/s |
|---|---|---:|---:|---:|
| A 基线 | `off` | **43.84**（43.73–43.95） | 1.00× | 22.8 |
| B 静态 | `balanced`, `feedback=false`, `energy=false` | 47.77（单次） | 1.09× | 20.9 |
| C 动态（时间反馈） | `balanced`, `feedback=true`, `energy=false` | **46.61**（46.36–46.77） | **1.063×** | 21.5 |
| D 能耗反馈 | `energy`, `feedback=true`, `energy=true` | 59.68（单次） | 1.36× | 16.8 |
| — Performance 满预算（无采样） | `performance`, `energy=false` | **46.34**（46.16–46.47） | 1.057× | 21.6 |
| — Performance + 功率采样 | `performance`, `energy=true` | 59.20（单次） | 1.35× | 16.9 |
| — Balanced + 功率采样 | `balanced`, `energy=true` | 59.53（单次采样）/ 60.11（采样器窗口） | 1.36× | 16.8 |

Huihui-Qwen3.6-35B-A3B-Q4_K_M（40 MoE 层，256 专家 top-8，inter 512；GPU 常驻 10/40；ids `760,6511,314,9338,369,11751,11,264`；n=16）：

| 配置 | decode ms/token | 相对 A | tok/s |
|---|---:|---:|---:|
| A `off` | **40.63**（40.29–40.86） | 1.00× | 24.6 |
| Performance（`energy=false`） | **42.47**（41.93–42.83） | 1.045× | 23.5 |
| Balanced（`energy=false`） | **42.75**（42.31–43.51） | 1.052× | 23.4 |

tiny fixture（hidden 64 / inter 32 / 4 专家）`off` 0.99 ms/token vs `balanced` 11.18 ms/token —— GES 的逐层 event 同步与预算上传在极小层上占比极大，这不是性能结论，只作功能回归。

（`tests/test_ges_core`/`test_ges_kernel` 亦有小规模合成形状的数值与耗时；正式数字以上表为准。）

### 5.4 功率 / 能耗（单次运行 + 20 ms NVML 采样，decode 窗口）

DeepSeek（窗口 ~1.45 s，n=32）：

| 配置 | decode ms/tok | 平均功率 W | decode 能量 J | J/token | tok/J | 平均 / 最高 °C | 平均 SM 利用率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A `off` | 45.22 | 36.71 | 52.9 | 1.65 | 0.605 | 41.5 / 43 | 39.1% |
| Performance（energy=false） | 46.63 | 37.47 | 55.5 | 1.73 | 0.577 | 46.2 / 48 | 36.4% |
| Performance（energy=true） | 59.20 | 38.55 | 72.9 | 2.28 | 0.439 | 43.5 / 44 | 29.9% |
| Balanced（energy=true） | 60.11 | 39.01 | 74.5 | 2.33 | 0.429 | 42.3 / 43 | 27.1% |
| Energy 模式 | 59.68 | 39.82 | 76.0 | 2.38 | 0.421 | 45.9 / 47 | 26.5% |

Huihui（窗口 ~0.68 s，n=16）：

| 配置 | decode ms/tok | 平均功率 W | decode 能量 J | J/token | tok/J | 平均 / 最高 °C | 平均 SM 利用率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A `off` | 41.32 | 34.84 | 23.0 | 1.44 | 0.696 | 46.8 / 48 | 24.8% |
| Performance | 43.09 | 39.65 | 26.9 | 1.68 | 0.595 | 48.4 / 50 | 30.3% |
| Balanced | 42.74 | 35.03 | 23.8 | 1.49 | 0.672 | 47.5 / 48 | 31.2% |

注：单次运行、窗口短、GPU 功率含空闲底噪；不同次运行的温度/功率波动明显（如 DeepSeek off 在另一次采样的温度 41.5→46.2 °C），**这些数字只说明「GES 没有可测的能耗优势」，不应作为精确的能效基准**。多次重复 + 更长窗口是后续工作。

### 5.5 观测/开销分解（DeepSeek · `performance` 满预算、无 NVML）

- 341 个 GES 层（31 个 decode step × 11 GPU 层），`[ges]` 汇总：`ctas_issued = 883872`（= 341 × (6×176 gate/up tiles + 6×256 down tiles) = 341 × 2592），`ctas_credit = 360096`（= 341 × 6×176）；平均层耗时 `0.619 ms`（event 计时，含同步；同一次 balanced 报告）。
- 相对 A 的增量：`performance` +2.50 ms/token（+5.7%），其中主要是**逐层 CUDA event 同步**（`ges_ev2_.synchronize()`）与每层预算数组上传/调度计算；`balanced` 动态再加 ~0.3 ms/token。
- 打开 NVML 逐层采样：再 +12.6–13 ms/token（+27%）；NVML 单次采样在本机约 1 ms 量级，逐层（11 层/token）累积。
- 控制器行为（`ges_report`）：`balanced` 默认起始信用 224 CTA、上限 1056（= 6 槽位 × 176 gate/up tiles），`average slot budget` 长期贴近上限（静态 37.3 → 动态 ~67 → 上限 176；`energy` 模式略低），说明 controller 对「减少预算省时」的探测没找到任何下降方向，最终信用的增长抵消不了同步开销。

## 6. 负结果的解释

1. **每槽工作相同且受带宽约束**：n=1 decode、top-k 激活的每个专家槽位都做同样的 GEMV 行数。GES 的分配只能改变「有多少 CTA 去拉这些行」，不能把行搬给别的专家/单元；CTA 预算低于满值时，grid-stride 循环让每 CTA 串行处理更多行 → 微基准全面变慢（§5.2）。
2. **满预算已经有足够并行度**：微基准形状下 gate/up 64 tiles × 8 槽位 = 512 CTA（真机 DeepSeek 为 176 tiles × 6 槽位 = 1056），相对 28 SM 足以覆盖；减预算只是在减少并行。
3. **固定开销**：逐层 event 记录 + 同步、预算上传、schedule 计算，在 1 token decode 里每层只有几十到几百 µs 的工作量，同步开销按层累加，+5–6% 的量级恰好与此吻合。
4. **NVML 采样昂贵**：逐层 `nvmlDeviceGetPowerUsage` 约 1 ms 级调用，对 0.6 ms 的 GES 层相当于翻倍；因此 `ges_energy` 默认 false，energy 模式才强制打开，并已在 config 描述中注明。
5. **高估的部分**：提示词中「按专家动态分配、提升利用率、降低能耗」的可测量收益需要「每专家工作量异质」的负载（prefill/多 token；专家热度长期偏斜），在本次范围（host 路由融合 decode，1 token）下**没有这种自由度**。这已被 Phase 0 审计（§P3/P3b）与本次实测双重确认。

## 7. 已知限制与风险

- **适用面窄**：只在 host-routed 融合 decode 分支（`n_tokens==1`、全部专家 GPU 常驻、`dev_route=false`、`deterministic=off`）生效。设备路由（默认在专家全 GPU 常驻的模型上开启）、CUDA graph、prefill、多 token、CPU offload 层、Q5_1 等专家类型均**不覆盖**（走原路径，功能不受影响）。因此在大模型（如 Huihui 35B，GPU 只常驻 10/40 层）上 GES 仅作用于 10 层。
- **CTA 预算 ≠ SM/Tensor Core 独占**：GPU 调度器仍可把 CTA 分配到任意 SM；没有物理隔离、没有 Green Context、没有 per-expert context/stream（这些在旧 GES 负结果后已被设计层排除）。本实现的「资源归 GES 管理」仅指逻辑预算与账本。
- **没有物理资源回收**：`reclaimed` 只是被压缩的信用计数；未用信用按层退出，不跨层累积、不回收权重。
- **反馈噪声**：逐层 event 时间受 GPU 频率/同步影响，控制器用 EMA + 迟滞 + cooldown 平滑；在噪声下单 token 的 metric 不可靠，实测它大多只在「向上爬」。
- **NVML 依赖**：`nvml.dll` 不存在/加载失败时，energy 模式回退 Balanced 语义并打印原因；不保证所有驱动版本都有 `total_energy_j`（本机无该接口，`has_total_energy` 为 false，用功率×时间梯形积分）。
- **Windows x64 独占**：NVML 动态加载、PE 校验、CUDA 模块加载沿用仓库 Windows 路径；Linux 无构建支持也不在范围。
- **数值**：GES 不改变输出语义（生成 token 与 baseline 完全一致），但采用了新内核变体 `*_ges` 的浮点累加顺序与原 kernel 相同（预算只是控制 grid-stride 顺序，归约顺序不变）；`test_ges_kernel` 验证 gate/up bitwise 相同、down rel_l2 ≤ 7.3e-8。端到端 `off` vs GES token 相同已核对两模型。
- **不能外推**：以上只覆盖这两个模型、RTX 3060、3 次重复/单次采样。不同 GPU 的 SM 数/带宽/功耗曲线不同；**不承诺** 2–3× 加速或能耗下降（旧 GES 原型也未做到）。

## 8. GPU 兼容性

| 项 | 值 / 要求 |
|---|---|
| 测试 GPU | GeForce RTX 3060 12 GB（SM 8.6，28 SM，170 W 标称上限） |
| 驱动 / CUDA | 621.47 / CUDA 12.9（NVRTC 12.9.86，cuBLAS 12.9.2，cuBLASLt 12.9.2，cudart 12.9.79） |
| 对硬件的要求 | 现有引擎的 CUDA 12 基线；GES 新 kernel 只用标准 CUDA C（grid-stride / 共享内存 / warp 归约），无新架构专属指令；SM 数通过 `cuda::device_info()` 读取（`Hardware.sm_count`），CTA 容量 = sm_count × 8（可配置），不写死 28 |
| 其它 GPU | 未测试；任何支持现有引擎的 NVIDIA GPU 理论上可运行，但「预算 < 满值会更慢」的结论来自本卡 28 SM / 带宽受限的条件；SM 更多或带宽更低的卡趋势不确定 |
| 非 NVIDIA | 不支持（引擎本就是 NVIDIA CUDA） |
| NVML | 可选；Windows `nvml.dll`（本机 `C:\Windows\system32\nvml.dll`，nvml 13.621.47）；不可用时 energy 模式回退 Balanced |

## 9. Windows x64 构建与复现

```powershell
cd engine
# 全量构建（PY 指向带 ziglang 的 Python；本机 D:\p0\py312\python.exe）
$env:PY = 'D:\p0\py312\python.exe'
bash build.sh

# 三个 GES 测试
.\build\test_ges_core.exe
.\build\test_ges_energy.exe
.\build\test_ges_kernel.exe

# DeepSeek 端到端（示例：baseline / performance / balanced / energy）
.\build\engine.exe run D:\p0\models\DeepSeek-Coder-V2-Lite-Instruct-Q5_K_M.gguf `
  --ids 1,2,3,4 --n 32 --ctx 512 --config build\ges_test\ges_off.ini --no-interactive --yes
# 配置模板见 build\ges_test\*.ini（ges_off.ini 等，键见 §2）

# A/B/C/D 自动化（stdlib only；--dry-run 可先看计划）
D:\p0\py312\python.exe tools\ges_bench.py --model D:\p0\models\DeepSeek-Coder-V2-Lite-Instruct-Q5_K_M.gguf `
  --ids 1,2,3,4 --n 32 --repeats 3 --variants off,performance,static,dynamic,energy `
  --out build\ges_bench_ds
```

`test_ges_energy` 会做本机 live NVML 采样（只在 `nvml.dll` 存在时）；没有 NVIDIA GPU 的机器上这些用例按设计 skip/报告 N/A。

## 10. 与提示词 PART 11 最终交付清单的映射

| 提示词要求 | 交付物 / 位置 |
|---|---|
| GES 技术架构设计 | `docs/GES-ENERGY-DESIGN.md`（§0–14 + 附录） |
| 动态资源分配算法 | `ges::Scheduler`（`ges.h` §6 设计；`src/ges.cpp`）；`docs/GES-ENERGY-DESIGN.md` §6 |
| 资源生命周期设计 | 同上 §6/§7 + 本报告 §1（按层分配、层末归还/统计，不跨层累积） |
| CUDA 执行策略 | `docs/GES-ENERGY-DESIGN.md` §10；`kernels.h` `*_ges` 变体；本报告 §1/§5.2 |
| 完整源码修改 | 见 §3 文件表（git 工作树；commit message 见 `git log`） |
| 配置示例 | §2 + `build/ges_test/*.ini`（运行产物） |
| 自动化测试 | 3 个新测试目标 + `build.sh` 接线（§4） |
| 基准测试脚本 | `tools/ges_bench.py`（A/B/C/D 编排）；`build/ges_test/analyze.py`（功率窗口分析，未入库工具） |
| 基线 vs GES 实测结果 | §5.3–5.5（负结果） |
| GPU 兼容性报告 | §8 |
| Windows x64 构建说明 | §9 |
| 性能与能耗分析 | §5–§6 |
| 已知限制 / 风险 | §7 |
| 每个修改文件的 path/original/new/reason/test coverage/verification | §3 文件表 |
| Phase 0 审计 / Phase 1+ 实施记录 | `docs/GES-PHASE0-AUDIT.md`；`docs/GES-ENERGY-DESIGN.md` §12；本报告 |

## 11. 结论与建议

- **默认保持 `ges_mode = off`**（与现状一致）；不要在当前版本开启它追求性能。
- 若只是想要 **可观测性**（逐层 timing、CTA 计数、NVML 功率/J/token、JSON 报告），可以在测试环境开 `performance` 或 `balanced` 用 `ges_report`，代价约 +5–6% 延迟；`ges_energy=true` 另加 ~+27%。
- 真要找收益，下一步应该投向**异质工作负载**（prefill / 多 token 的 grouped GEMM，专家 token 数不等的预算重分配），那是 Phase 0 审计的 P3b 方向、不在本 MVP 中；或者把 GES 的逐层 event 同步改成 CUDA graph 内不可观测（会损失 GES 反馈，需另设计）。
- 对旧 GES（Grouped Expert Splitting）与本 GES（GPU Energy Super）的既有负结果应一起保留，避免重复投入。
