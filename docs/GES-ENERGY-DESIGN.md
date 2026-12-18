# GES — GPU Energy Super：实现级设计文档

| 项 | 值 |
|---|---|
| 文档路径 | `engine/docs/GES-ENERGY-DESIGN.md` |
| 版本 / 日期 | 0.1 设计稿，2026-12-18（Asia/Shanghai） |
| 代码基线 | `engine/` local-llm-cuda，HEAD `ff4e169` + GES 未提交工作树 |
| 状态 | 设计稿；已落盘但仍在演进的 WIP 代码在文中逐条标注，未实测的收益不做承诺 |
| 相关材料 | `engine/docs/GES-DESIGN.md`、`GES-ROTATION-DESIGN.md`（旧 GES 原型）；`GES-PHASE0-AUDIT.md`（Phase 0 审计）；`engine/include/engine/ges.h`、`ges_energy.h`、`kernels.h`；`engine/src/ges.cpp`、`ges_energy.cpp`、`runner.cpp`、`config.cpp`；`engine/tests/test_ges_core.cpp`、`test_ges_energy.cpp`、`test_ges_kernel.cpp`；需求原文 `C:\Users\32040\Desktop\提示词.txt` |

> 行号约定：本文引用的 `runner.cpp` / `kernels.h` 行号是 2026-12-18 约 19:30 的工作树快照（`runner.cpp` 6968 行）。lead 仍在并行修改 runner，行号会漂移；实现时以“文件 + 函数/符号名 + 代码片段”为准。
>
> 状态词：**[已落盘]** 文件已存在且本设计核对过代码；**[WIP]** lead 正在集成、未定稿或与本文目标有已知差异；**[目标]** 本设计要求、MVP 内应实现；**[未做 / 非目标]** 明确不在本次承诺范围。

---

## 0. 摘要（先读这一节）

1. **GES 现在的全称是 GPU Energy Super**，定位是“专家槽位（expert slot）级的逻辑 GPU 计算预算 + 可观测反馈控制”。它**不是**旧的 “Grouped Expert Splitting”，也不复活旧原型。
2. 旧原型的三条负结果把设计锁死在一个方向：**不按专家拆独立 kernel / 不建 per-expert CUDA context 或 stream / 不物理划分 SM**。现役融合 decode 路径（`moe_gateup_silu` + `moe_down_scatter`，每次 MoE 层 2 个 kernel）本身已经把多个专家槽位放进同一个 launch 的 `grid.y`；旧 GES 独立内核比它慢 2.38×（424.1 µs vs 178.6 µs/层），逐专家 GEMV 链慢 2.67×，轮换最多与基线持平（R8 469.1 µs vs 183.0 µs），prefill 下逐 token GEMM 慢 18.9×。
3. 本设计的物理落点只有一个：**在现有融合 decode kernel 上增加 per-slot CTA 预算参数 + grid-stride 行循环**（新变体 `moe_gateup_silu_ges`、`moe_down_scatter_ges`）。预算只决定“这个专家槽位这一层能用多少个 CTA、每个 CTA 用 grid-stride 多走几行”；**每一行输出仍然被精确计算一次，不跳算、不降精度、不改 top-k、不改权重**。一个 CTA 不等于一个 SM，更不等于 Tensor Core；GES **不承诺物理 Tensor Core 隔离**。
4. 信用（credit）单位是 **CTA 数**，以 gate/up 的 tiles 计总信用 C；down 的 tiles 不同，用第二个 Allocation 按 `C_down = round(C * tiles_down / tiles_gate)` 派生并 clamp（lead m00201 定稿）。每层重新分配；未用预算当层退回，**不缓存成下层的信用，更不回收权重**。
5. 三类模式：**Performance** = 满 tiles 的 GES 内核（`budget==tiles` 时循环恰好一次，算术与基线相同），不经控制器；**Balanced** = 策略池（默认 `SM×每SM CTA 上限 = 28×8 = 224` 个 CTA，8 槽位时为每槽 28）起步，由 Feedback Controller 按每 MoE 层 event 时间（ms/layer）在线调 C；**Energy** = 同样的控制器但目标为每层能耗（J/layer ≈ NVML 功率 × 层时长），NVML 不可用或失效时**回退为 Balanced 语义**并记录原因。`ges_credit>0` 钉死 C 并关闭控制器（扫参与 Static A/B 用）。
6. **n=1 decode 的 top-k 个槽位工作量完全相同**（每槽固定 inter/hidden 行），所以在本 MVP 范围内 GES 只能“限流/整形”，**不能把工作从忙专家搬到闲专家**；调度器里的 demand/priority/aging 在 n=1 时主要退化为等分，真正的再平衡价值要等预填充 / 多 token（同一专家多槽位、每专家 token 数不等）才有施展空间。**本文不声称 GES 会更快或更省电**；正确性、开销与 A/B 结果必须由 `tools/ges_bench.py`（[目标]，尚未存在）实测，未测就不填数。
7. 默认关闭：[已落盘] `ges_mode` 默认 `off`，并要求 off 路径不触发任何 GES device 工作、无额外同步，基线输出逐位不变。**Bench/使用目前有三个前置开关最容易漏**：① GES 只在 host-routed、非图捕获的融合 decode 分支（`can_fuse`）执行，而当前 `dev_route` 默认 `true` 会把 GPU 常驻层改走 device-route → 需要 `ENGINE_NO_DEV_ROUTE=1`（或 `--dev-route=false`）或模型含 Q5_1；② `deterministic` 默认 `auto` 等价 on，WIP 下直接使 GES 不激活（[目标] 改为 gate/up 用 GES、down 走 det 内核）；③ 需要 host 路由且 `n_tokens==1`、该层 `gpu_n==ne`、`!layer_graph_mode_`。
8. [WIP] 当前集成已能跑通“host 路由 + 非确定性 + 融合分支”的 GES，但**与本文目标仍有明确差距**：down 用逐槽位缩放而非第二个 Allocation；Balanced 无波次对齐；每个 GES 层调用 `ges_ev2_.synchronize()`（新 host 同步）且阻塞上传 budget；Energy 无 NVML 时静默改用 ms；WIP 的 det_down 直接禁用整个 GES；报告字段不足且与 `config.cpp` 的帮助文本（profiler top experts、J/token、per-layer trace、`ENGINE_DBG_GES`）不符。第 3.4 节有逐项对照表，第 12 节给出优先级。

---

## 1. 命名与历史：旧 GES 的负结果如何约束本设计

### 1.1 名称

- 旧：**GES = Grouped Expert Splitting**。原型把每个专家拆成独立分组/独立融合内核（`ges_fused_layer`，独立 NVRTC 内核），试图以“独占 SM + 减少 launch + 按专家轮换”换吞吐。
- 新：**GES = GPU Energy Super**。沿用缩写，但对象从“拆专家”改为“给现有融合内核的专家槽位发逻辑 CTA 预算 + 遥测 + 反馈”。`engine/include/engine/ges.h` 的文件头已经明确写了这一点。
- 本文及后续文档提到“旧 GES”一律指 Grouped Expert Splitting 原型，提到“GES”指本设计。

### 1.2 旧原型及前置实验的负结果（来自 `GES-DESIGN.md`、`GES-ROTATION-DESIGN.md`、`GES-PHASE0-AUDIT.md`）

| 实验 | 数字 | 结论 |
|---|---|---|
| 现役融合对（基线 C：gate/up + down，2 kernels） | 178.6 µs/层 | 已经是快速路径；逐专家 launch 被它吸收掉 |
| 逐专家 GEMV 链（旧 A） | 476.4 µs/层，约 2.67× 于 C | 拆专家只会更慢 |
| 旧 GES 独立融合内核 | 424.1 µs/层，2.38× 于 C；即使 `ctas=7` 仍 199.8 µs | 单专家独立 kernel 在 12 GB / 28 SM 上占不满、访存不合并、launch 固定开销无法摊薄 |
| 按波次轮换专家 | R8 = 469.1 µs（对 C 183.0 µs 无优势）；R4 2.05×、R2 3.39×、R1 6.94× 更慢 | “轮换”限流不等于节能，只会拉长延迟 |
| Prefill `n=256` 逐 token GEMM | 5352.2 µs/batch vs 旧 GES per-token 101,113.4 µs，18.9× 更慢 | 多 token 场景必须用 grouped/batched GEMM，不走逐 token 路径 |
| 35B 级模型在 12 GB 卡上 | 旧记录 31/40 层 CPU offload，仅约 8 层全 GPU | `gpu_n==ne` 的层才可能进入融合 GES；大部分层根本不适用 |
| 主机到设备带宽 | 3.9–6.4 GB/s；540 MiB/token 需 88–144 ms | 任何“回收权重再重新上传”的方案不可行；回收预算≠回收权重 |

这些数字是旧原型/历史环境的测量，**不是本设计的性能预测**；引用只为约束设计空间。

### 1.3 Phase 0 审计补充的关键事实（`GES-PHASE0-AUDIT.md`，2026-12-18，HEAD ff4e169）

- **n=1 decode 的工作量形状是均匀的**：top-k 个 `(token, expert)` 槽位，每个槽位都做相同的 `inter` 行 gate/up 与 `hidden` 行 down。预算改变的是“一个槽位用几个 CTA 走完全部行”，而**不是**“把行从一个专家搬到另一个专家”。所以本 MVP 的调度器在单 token decode 上主要是**全局节流器**；priority/demand/aging 只会在一个专家的槽位数或不同专家的行数不同（多 token、变长 expert_inter）时体现差异。
- 现役融合路径的耗时由权重量与发射形状决定，decode n=1 属于带宽/延迟受限，**减少 CTA 数不会减少要读的权重字节**，可能只会降低并行度、拉长层时间；Energy 模式想省电主要靠“更少的并行度 → 更低的瞬时功率/更少的尾部并行”，收益方向与延迟存在天然矛盾，必须实测。
- 旧原型实验还显示，**独立 per-expert kernel 没有赢过把同一层多个专家塞进同一个 grid.y 的融合内核**，因此“每个专家一个 kernel / 一个 CUDA context / 一个 stream / 一组独占 SM”的路线不进入本设计。
- 审计指出的红线（与需求 PART 10 一致）：不假造实现/数据；不把普通 CTA 分配说成物理 Tensor Core 隔离；不改权重/量化/路由；不跳过计算；不在 CUDA Graph 捕获期做 host 同步；新增 GPU 工作若无实测收益不得保留；默认 off。

### 1.4 旧结论 → 本设计的硬约束

| 旧结论 | 本设计的对应约束 |
|---|---|
| 单专家独立 kernel 更慢 | 不新开 per-expert kernel；只在现役融合内核上做 **per-slot CTA 预算 + grid-stride 行循环** |
| 波次轮换无收益、R<8 更慢 | 不做“只跑一部分专家”；只调整每个专家槽位的 CTA 数，且必须覆盖该槽位全部输出行 |
| prefill 逐 token GEMM 慢 18.9× | MVP 只支持 `n_tokens==1` 的融合 decode；prefill / 多 token 非目标（下一阶段另做 grouped） |
| 35B 模型多数层 offload | 只处理 `gpu_n==ne` 且 host 路由的层；不搬运权重；`cpu_begin<ne` 的层继续走原路径 |
| H2D 很慢 | 每层只上传很小的预算数组（≤数据量几十字节）；不回收/重传权重；不为了 GES 做权重 D2H/H2D |
| 融合对已吸收 launch 开销 | GES 不是“少 launch”方案；它要付调度/上传/计时开销，因此**默认关闭**，且必须测开销 |

---

## 2. 目标、非目标与诚实边界

### 2.1 本 MVP 的目标

1. 在 **host 路由、`n_tokens==1`、整层专家在 GPU（`gpu_n==ne`）、非层图模式** 的融合 MoE decode 路径上，提供 per-slot CTA 预算调度与两个 GES 内核变体。
2. 纯逻辑 Core（估算、Profiler、Scheduler、Feedback Controller）可单测、确定性、无 CUDA/NVML 依赖；`ges_energy` 单独封装 NVML 动态加载与积分。
3. 三模式（Performance / Balanced / Energy）与 A/B/C/D 对比配置有明确、可复现的语义；所有关键决策可观测（启动日志、限频层日志、JSON 报告）。
4. 默认 `ges_mode=off`：不走 GES 内核、不加 GES 同步、不改调用顺序；基线输出逐位一致。
5. 明确失败路径：NVML 缺失/失败、非法模式、缺 kernel、非法 workload、预算越界都要么安全回退要么禁用，并留下记录；绝不启动“部分预算”的 kernel。
6. 为 A/B/C/D 提供可信的测试与 benchmark 计划；先正确性、再开销、最后才谈收益。

### 2.2 非目标（本次不做，也不应被文档暗示已做）

- **不做物理 Tensor Core 隔离**、不做 SM 独占/分区、不做 per-expert CUDA context/stream、不做 per-expert kernel launch。
- **不跳过/近似任何计算**：不跳行、不降精度、不改 quantization type、不改 top-k/路由、不改权重格式/布局。
- **不调整 GPU 时钟/功耗墙/VBIOS**，不做 clock warming 策略（需求 PART 6 提到的 clock-warming 评估留待后续，不在本 MVP）。
- **不支持 prefill / `n_tokens>1` / device-route / CUDA Graph 捕获期** 的 GES；不改这些既有路径的行为。
- **不回收或搬运模型权重**；“跨层回收”只回收预算额度（计数器），不 free 专家权重、不触发 offload/prefetch 策略。
- **不声称性能/能效提升**；没有 `tools/ges_bench.py` 的实测结果前，文档、注释、提交信息都不得写“提速 X%”“省电 Y%”。
- **不把 NVML 的 `sm_util`、温度、功率当成 Tensor Core 利用率或能效的充分证据**；NVML 没有提供本设计所需的 TC 利用率/显存带宽字段时，报告里明确写 N/A，而不是猜。

### 2.3 PART 3.5“Tensor Core Executor”的诚实落点

需求 PART 3.5 要求支持 FP16/BF16/INT8 MMA、grouped GEMM、fused expert GEMM、quantized GEMM/GEMV、CUDA Core fallback 等。本 MVP **不新建** Tensor Core 执行后端，只复用现有量化 GEMV/融合内核：

- **GES 不改变“用哪种计算单元”**：Q4_K/Q5_K/Q6_K/Q8_0/Q5_1 仍按现有 dequant-GEMV 路径执行；不给这些内核加 MMA 路径，不新增 FP16/BF16/INT8 Tensor Core 路径。
- “自适应执行策略”在 MVP 中仅指 **CTA 数量（预算）与调度**；不是硬件单元选择。
- CTA 预算是**逻辑信用**：SM 仍由硬件调度器分配；“`cta_capacity = sm_count × max_ctas_per_sm`”只是一个策略账本上限，不是物理预留。**不得**写“预算把 SM/Tensor Core 留给某专家”。

### 2.4 15 条工程铁律对照（需求 PART 10）

| # | 铁律 | 本文落实方式 |
|---|---|---|
| 1 | 不造假实现/占位函数冒充完成 | 所有接口标注 [已落盘]/[WIP]/[目标]；未实现项写清 |
| 2 | 不编造 benchmark | 本文只给计划；旧数字注明是历史审计数字 |
| 3 | 不声称物理 Tensor Core 隔离 | §1、§2.2、§2.3、§14 多次明确 |
| 4 | 不改权重/量化格式 | 无权重写路径；busy 仅改 CTA 数与 kernel 预算参数 |
| 5 | 不破坏既有模式 | off 等价、Graph/device-route/prefill/CPU 层完全不动 |
| 6 | 不删既有特性掩盖回退 | 新内核变体追加，旧 kernel 保留；GES 默认 off |
| 7 | 不引入不安全同步 | 捕获期不启 GES；[目标] 去掉每层新同步；只在已有 sync 后读 event |
| 8 | 不无实测地增加耗能 GPU 工作 | 默认 off；仅当需要计时/能量反馈时计 event/NVML；A/B 必须先测开销 |
| 9 | 不假定每个专家都受益 Tensor Core | 本设计根本不改计算单元选择 |
| 10 | 每个重要调度决策可观测 | 日志 + JSON（scheduler/controller/energy/profiler）+ warnings/fallback |
| 11 | 每个新组件有测试 | 第 11 节：core、energy、kernel parity、集成、负向 |
| 12 | 兼容现有构建 | 保持 Windows x64 / NVRTC 运行时编译 / 现有 ziglang 或 build.sh 流程；新源码加入现有构建 |
| 13 | 文档化新配置 | 第 9 节逐键说明，含默认值与语义 |
| 14 | 异步执行下账目正确 | 预算在 kernel 前上传；event 在 stream 完成后才读；[目标] 无额外同步；所有 counter 来自实际 launch 参数 |
| 15 | 未通过正确性/性能/稳定性测试不得宣称 production-ready | 本文是设计稿，不是 production 声明 |

---

## 3. 架构

### 3.1 总图（ASCII）

```
engine 进程（Windows x64）
┌──────────────────────────────────────────────────────────────────────────────────────┐
│ main.cpp / config.cpp (CLI + env + config file: ges_mode, ges_credit, ges_feedback, │
│                                       ges_energy, ges_report)                        │
│        config                                                                        │
│          ▼                                                                           │
│ runner.cpp  DenseRunner  （单推理线程持有全部 GES 状态；MVP 不另起线程）                │
│                                                                                      │
│   run_moe(layer, n_tokens, ...)  [host 路由 & 非图 & fused 分支]                      │
│     ├─ route（host softmax/top-k）→ all_idx[]（token 索引）/ all_w[] / exp_off[]      │
│     ├─ build slot_expert[s] for s∈[exp_off[e], exp_off[e+1]) → e                      │
│     ├─ GES gate: mode!=Off && !det_down(WIP) && nact<=slots_per_launch ...            │
│     │     ┌──────────────── pure CPU logic (ges.h / ges.cpp) ────────────────┐        │
│     │     │  Profiler（每专家 calls/tokens/flops/bytes/time_ms）               │       │
│     │     │  Estimator（estimate_work → flops/bytes/AI/tiles/bound）           │       │
│     │     │  Scheduler（policy_credit / schedule / end_layer / aging）         │       │
│     │     │  FeedbackController（observe(metric) → total 信用）               │       │
│     │     └───────────────────────────────────────────────────────────────────┘       │
│     │           │ A = Scheduler.schedule(wl, tiles=tiles_gu, override=C_gu)             │
│     │           │ B = Scheduler.schedule(wl, tiles=tiles_dn, override=C_dn)  [目标]     │
│     │           ▼                                                                      │
│     │     gateup_budget[slot]（host → device, pinned/async [目标]）                       │
│     │     down_budget[slot]  （host → device）                                          │
│     │           │                                                                      │
│     │     launch moe_gateup_silu_ges(grid=(max gate budget, chunk), block=256)          │
│     │     launch moe_down_scatter_ges(grid=(max down budget, chunk), block=256)         │
│     │     （deterministic 时 down 走既有 k_modeown_det_，不传预算 [目标]）                │
│     │     记录 cuEvent（不同步）→ 延迟到安全 sync 点读取                                 │
│     │           │                                                                      │
│     │     ┌─────┴──────────── ges_energy.h（唯一 NVML 封装，动态 LoadLibraryW）─┐        │
│     │     │ NvmlMonitor（power/temp/sm_util/mem_util/mem_used/total_energy可选）│        │
│     │     │ EnergyIntegrator / EnergyAccumulator（trapezoid → 总能量，J）      │        │
│     │     │ energy_*_json（供报告）                                            │        │
│     │     └──────────────────────────────────────────────────────────────────┘        │
│     │           │ power / energy samples (Energy mode 或 ges_energy=true)              │
│     │           ▼                                                                      │
│     │     FeedbackController.observe(ms 或 J/layer)  → 下一次 C；end_layer 更新 aging     │
│     │     Profiler 按 credit 比例分摊 layer_ms（近似）；Scheduler stats / 控制器 stats    │
│     ▼                                                                                  │
│  xout（含 atomicAdd）→ shared expert / residual → 后续层 → logits                        │
│  forward_impl 末尾：logits download + stream_sync（3598）或 blocking download → 此时读 event │
│  shutdown：ges_write_report() 写 JSON（仅 ges_report 非空且 ges_layers_>0）             │
└──────────────────────────────────────────────────────────────────────────────────────┘
```

### 3.2 模块边界与文件职责

| 模块 / 文件 | 职责 | 明确不做 | 状态 |
|---|---|---|---|
| `include/engine/ges.h`、`src/ges.cpp` | 纯逻辑 Core：`Mode` 解析、`estimate_work`、`Profiler`、`Scheduler`（信用、aging、reclaim 统计）、`FeedbackController`、小型 JSON 字符串 | 无 CUDA、无 NVML、无 config、无文件 I/O、无线程 | [已落盘] 258 行头 / 449 行实现 |
| `include/engine/ges_energy.h`、`src/ges_energy.cpp` | NVML 动态加载（`LoadLibraryW`+`GetProcAddress`，无 nvml.h / import lib）；`NvmlMonitor`；`EnergyIntegrator`/`EnergyAccumulator`；energy JSON | 不控制时钟/功耗墙；不采样 Tensor Core 利用率/显存带宽（NVML 这些口不在本封装）；不跨线程共享一个 monitor | [已落盘]（仅头文件细读，实现未逐步核） |
| `include/engine/kernels.h` | 在 `kMoeFused` 末尾追加 `moe_gateup_silu_ges`、`moe_down_scatter_ges`；旧 6 个 GES 无关 kernel 不动 | 不新增 per-expert kernel；不改旧 kernel 语义 | [已落盘] 工作树 +64 行 |
| `include/engine/runner.h` | 增加 kernel handle、GES 成员、`ges_init()`/`ges_write_report()` 声明 | 不把 GES 状态塞进全局单例 | [WIP] |
| `src/runner.cpp` | 唯一集成点：惰性初始化、host 路由 workload 构造、调度、host→device 预算、launch、计时、NVML、controller、profiler、日志、报告 | 不在 `run_layer` 图路径、device-route、prefill、CPU 层里改行为 | [WIP] |
| `src/config.cpp` | 新增 5 个配置键（见 §9） | 不解析 GES 逻辑语义 | [WIP，已落盘] |
| `src/main.cpp` | 无需 GES 专用代码；`run`/`serve` 共用 DenseRunner | 不新增命令 | [已落盘，不变] |
| `tests/test_ges_core.cpp` | Core 单测 15 组 73 检查（[已通过] 见 §11） | — | [已落盘] |
| `tests/test_ges_energy.cpp` | EnergyIntegrator / EnergyAccumulator / JSON / NVML 缺失路径 | — | [已落盘，设计时未运行] |
| `tests/test_ges_kernel.cpp` | 两内核的 parity + micro bench（含 Q4_K_M 混合、混合预算、clamp、0 预算） | — | [已落盘，设计时未运行] |
| `tools/ges_bench.py` | A/B/C/D 编排、解析 `run` 输出/日志/JSON、统计方差、生成报告骨架（`results.json` / `runs.csv` / `report.md`）；仅标准库 | 不修改 runner、不提交 git；只做 run 编排，不替代独立 GPU 采样；等 lead 集成稳定后再运行 | [已落盘，未运行] |
| `engine/docs/GES-PHASE0-AUDIT.md` | Phase 0 只读审计（旧数字、硬件、模型、红线） | — | [已落盘] |

### 3.3 一次 MoE 层的数据流（目标版本；host 路由 decode）

1. `route[t]`：host softmax/top-k/renorm 得到每个 token 的 `(expert, weight)` 对（runner 既有逻辑）。
2. 构造 `all_idx[n_slots]`（**token 索引**，不是 expert id！）、`all_w[n_slots]`、`exp_off[ne+1]`：外层按 expert 遍历，内层按 token 遍历，把 `pr2.first==e` 的 token 索引追加进 `all_idx`；`exp_off[e+1]=all_idx.size()`。这是 kernel 的 `slot` 顺序（先 expert 后 token）。
3. 构造 `slot_expert[s]`：`s ∈ [exp_off[e], exp_off[e+1]) → e`。**这是整个 GES 调度与 aging 的身份依据，绝不能拿 `all_idx[s]` 充当 expert id。**（lead m00201 特别确认；WIP 已按此修正，runner.cpp:4450-4469。）
4. `nact = all_idx.size()`；host 路由、单 token 时 `nact = topk`（活跃 expert 数 = topk，每专家 1 个槽位）。
5. 计算 `tiles_gu = ceil(expert_inter_/8)`、`tiles_dn = ceil(hidden_/8)`；`quant_bits` 估算固定用 4（见 §5 的局限）。
6. 取**实际使用的 C**：
   - Performance：C_gu = nact × tiles_gu（不论其它配置）；
   - 否则 `ges_credit_cfg>0`：C_gu = 该值（clamp 到 [nact, nact×tiles_gu]；不 wave-align、不走控制器）；
   - 否则 Balanced/Energy initial = `policy_credit(nact, tiles_gu)`；`ges_feedback=true` 时由 controller 给出的 total；`false` 时 static policy；Balanced 在非 pin 时做波次对齐（§6.4，[目标]）。
7. `A = Scheduler.schedule(wl_gate, tiles=tiles_gu, override=C_gu)`；`C_dn = clamp(round(C_gu × tiles_dn / tiles_gu), nact, nact×tiles_dn)`；`B = Scheduler.schedule(wl_down, tiles=tiles_dn, override=C_dn)`。**B 共用同一 `slot_expert`/`n_experts`/`n_slots`/priority 与当前 aging 状态**，但 `end_layer` 只对 A 调一次（§6.2）。[目标]（`det_down` 时不计算/不调用 B、不派生 C_dn，见 §10.3。）
8. 把 `A.slot_budget[]`、`B.slot_budget[]` 上传到两个 device buffer `gateup_budget / down_budget`。每个 slot 预算必须 ∈ [1, tiles]。
9. 启动 `moe_gateup_silu_ges`：`grid=(max_i A.slot_budget[i] over chunk, chunk, 1)`、`block=(256,1,1)`。kernel 中 `slot=blockIdx.y`，若 `blockIdx.x >= budget[slot]` 直接 return；否则按 `t += budget` 跨 tile 循环覆盖 `slot` 的全部 `ceil(inter/8)` 个 tile（每 tile 8 行，warp 负责行）。
10. 启动 `moe_down_scatter_ges`（非 det）：`grid=(max_i B.slot_budget[i] over chunk, chunk, 1)`、`block=(256,1,1)`；`slot=blockIdx.y`，若 `blockIdx.x >= budget[slot]` 直接 return；`row = blockIdx.x*8 + warp; row += budget*8` 循环覆盖所有 hidden 行；warp_reduce 后 `atomicAdd(xout[token*hidden+row], w*down_dot)`。若 `deterministic_`：down 走既有 `k_modeown_det_`（无预算），gate 仍可走 GES [目标，见 §10.6]。
11. 记录 CUDA event：gate 前 `ev_start`，gate 后 `ev_gu`，down 后 `ev_dn`；**不在层内 synchronize**。把该层的 `layer/slot_expert/allocations/credit/det` 放进 pending 记录，等安全同步点再读 elapsed 并喂 Controller/Profiler。
12. 层结束后 `Scheduler.end_layer(wl_gate, A)` 更新 aging 与统计；`Profiler.record` 记录每活跃 expert；Controller 在延迟回收点 `observe(ms 或 J)`；下层的 C 可能变化。到下一个 GES 层前，未用的预算已随上一层的 `credit_unused` 归还（不结转到下一层）。
13. 到 token 末尾（`forward_impl` 的 logits sync 之后）或下一次 host 路由 download 的 sync 之后，统一读取已完成 event 的 elapsed，更新观测；**这些点本来就要等 GPU，不增加额外序列化**。

### 3.4 当前落盘实现 vs 本设计目标（务必先看这张表）

| 项目 | 当前 WIP 快照 | 本设计目标（优先级） |
|---|---|---|
| 内核变体 | `moe_gateup_silu_ges` / `moe_down_scatter_ges` 已追加 `kernels.h` | 保留；补全 kernel parity 覆盖（§11.2） |
| gate/up 预算 | `A = schedule(wl, tiles=tiles_gu, override=C)` | 同 |
| down 预算 | 逐 slot `clamp(llround(A.slot_budget[i] × tiles_dn/tiles_gu),1,tiles_dn)`，**不是**第二个 Allocation | **P0：改为 B = schedule(wl, tiles=tiles_dn, override=C_dn)**；单独 buffer（lead m00201 已定） |
| Controller 单位 | runner 实际按“每 GES 层”喂 ms 或 J | 同；`ges.h` 注释仍写 per-token，需改注释；`ControllerConfig` 名称不变 |
| Balanced 波次对齐 | 无 | **P1：非 pin 的 Balanced 用 `wave_align_credit(..., sm_count)` 对齐到 SM 波次整数倍**（§6.4）；初始 224 已天然对齐 |
| 初始化/模式 | 首层惰性 `ges_init`；未知模式 → Off；缺 kernel → Off；HW：sm=实测, max_ctas_per_sm=8 硬编码, dram=360 | P1：occupancy 查询或至少文档化 8 是“名义值”；[未做] 动态 B300 泛化 |
| det 模式 | `det_down` 时整个 GES 不激活（日志一次）；只有非 det 才跑 GES | **P0：与 lead m00201 对齐——gate/up 仍用 GES（每行独立→逐位安全），down 走 k_modeown_det_；credit 只作用于 gate** |
| 计时 | `ges_ev0..2` 三个成员；每 GES 层 `ev2.record(); ev2.synchronize()` → **新增每层 host 同步** | **P0：按需启用**（静态 B 与无需报告的 Performance 不应记 event/同步；WIP 无条件同步会污染 B）；**P1：Balanced 去层内同步**——按层保存 event/ring，在既有 sync 点（路由 download sync / token 末 logits sync）延迟读取；Energy 在 MVP 保留层尾同步取功率样本；见 §10.4 |
| 预算上传 | 每层两次阻塞 `Buffer.upload`（cuMemcpyHtoD → WDDM 可能 flush） | **P1：pinned staging + upload_async（同 stream）、双/三缓冲**，或至少每次只 upload 一次合并两块 |
| 能量采样 | 每 GES 层后（sync 之后）`sample()`；只有 `power_w` 参与 Energy metric；`ges_energy_j_` 未用 | P0：NVML 失败→Energy 退化 Balanced 并记录 `fallback`；P1：能量累加写入报告；采样窗口边界/不确定性说明 |
| Energy 无 NVML | `open` 失败时只打一行 warn；之后静默用 layer_ms 反馈；报告仍写 `"mode":"energy"` | **P0：effective_mode=balanced、warning 落日志+报告；不可静默** |
| Profiler | 只按 credit 比例估算 `ms_e`、`tokens=slots_e`、`quant_bits=4`；未命名 expert 列表 | P1：报告 profiler 摘要；用真实 token 数（单 token 下=slots_e，但语义要写清）；`expert_priority` 未接入 |
| 报告内容 | 单行 JSON：mode/layers/slots/ctas_issued/ctas_credit/ms/gate_up_ms/down_ms/last_credit/last_power_w/scheduler/controller/energy | P1：见 §9.4 schema；补 requested/effective mode、fallback、config、coverage、warnings、down 信用、averages、top experts、可选 per-layer trace |
| `config.cpp` 帮助 | 声称报告含 profiler top experts、energy J/token、per-layer budget trace、`ENGINE_DBG_GES` | 目前**未实现**；要么实现，要么把帮助文本改到与实际一致（P0 文档一致性） |
| `ges_credit`、`ges_feedback` | 按配置工作；Performance 无视；`ges_credit>0` 钉死 C，controller 不 observe | 同；pin 时不 wave-align |
| 启动时不可见 | GES 未进入 `can_fuse`（device-route/图/det WIP 等）时，`ges_init` 根本不会被调用，无任何日志/报告 | P1：在 runner 启动时解析 config 并报告 requested/effective 原因；bench 必须检查 `[ges]` 日志 |
| 报告退出 | `DenseRunner` shutdown 调用；serve 是否必达未验证 | P1：`serve` 停机路径验证；bench 仅用 `run` 子命令 |
| 默认 off | `ges_mode=off`：不启动 GES kernel/不加同步；但 WIP 在每层仍调用一次 `ges_init` 并构造空 `ges_wl/alloc/vector`（会一次性读 config 后 Off） | P1：把解析移出热路径/空向量构造用 `if(mode!=Off)` 圈起来；off 输出逐位不变（当前已不变，只是有少量 host 开销） |
| bench | 不存在 | P1：`tools/ges_bench.py`（本设计由 ges-design 接手时只新增该文件，不碰 runner） |

> 结论：**当前 WIP 可以拿来做“host 路由 + deterministic=off + Performance/Balanced 静态”的冒烟正确性验证，但性能数字会被无差别的每层 host 同步（尤其静态 B）、阻塞 H2D 上传、det 禁 GES 三项污染；在 §12 的 P0 项完成前，不应把任何 A/B 数字写进结论。**

---

## 4. C++ API 草案

### 4.1 `include/engine/ges.h`（纯逻辑 Core，[已落盘]）

下面照录公共接口（省略私有成员注释，签名与字段名与代码一致）。新增函数标注 [目标]。

```cpp
namespace ges {

enum class Mode { Off = 0, Performance = 1, Balanced = 2, Energy = 3 };
const char* mode_name(Mode m);
bool parse_mode(const std::string& text, Mode* out);
// 接受（大小写不敏感）: off|0|false ; performance|perf ; balanced|balance ; energy|eco

struct Hardware {
  int sm_count = 28;
  int max_ctas_per_sm = 8;      // Balanced pool 假设的每 SM CTA 槽位（名义值）
  double dram_bw_gbps = 360.0;  // 估算用
  double fp16_tflops = 0.0;     // 0 = unknown（当前估算器不用）
  double fp32_gflops = 0.0;     // 0 = unknown（决定 ridge）
  double power_limit_w = 170.0;
  int64_t cta_capacity() const { return (int64_t)sm_count * max_ctas_per_sm; }
};

struct Estimate {
  long long tokens = 0; int hidden = 0; int inter = 0; int quant_bits = 4;
  double flops = 0.0;         // 6*hidden*inter*tokens
  double weight_bytes = 0.0;  // 3*hidden*inter*quant_bits/8（每次专家评估，不随 tokens 线性放大）
  double act_bytes = 0.0;     // tokens * 4 * (2*hidden + inter)
  double bytes = 0.0;         // weight_bytes + act_bytes
  double ai = 0.0;            // flops / bytes
  bool memory_bound = true;   // ai < ridge（无 fp32_gflops 时 ridge=8.0）
  int tiles = 0;              // ceil(inter/8)
};
Estimate estimate_work(long long tokens, int hidden, int inter, int quant_bits,
                       const Hardware& hw);

struct ExpertRecord {         // 每个 expert 的聚合记录（跨层）
  int expert = 0;
  long long calls = 0;        // 被调度的次数（每层一次 = 1）
  long long tokens = 0;       // 传入的 token 数之和（WIP 里是 slots_e，见 §5.3）
  double flops = 0.0, bytes = 0.0;
  double budget_ctas = 0.0;   // 每次 record 的 slot_budget * nslots 累加
  double time_ms = 0.0;       // 归属时间（WIP 是近似分摊值）
  int last_tokens = 0;
  int last_budget = 0;
};
class Profiler {
 public:
  Profiler() = default;
  explicit Profiler(int n_experts);
  void reset(int n_experts);
  int n_experts() const;
  void record(int layer, int expert, long long tokens, int hidden, int inter,
              int quant_bits, const Hardware& hw, int slot_budget = 0,
              double ms = 0.0, int slots = 0);
  const ExpertRecord& record_of(int expert) const;
  const std::vector<ExpertRecord>& records() const;
  long long total_calls() const; long long total_tokens() const;
  double total_flops() const; double total_bytes() const;
  int top_expert() const;
};

struct LayerWorkload {
  int layer = 0;
  int n_experts = 0;                // 该层全部专家数（ne；Qwen3.6-35B=256）
  int n_slots = 0;                  // token-expert 对的数量（n=1 时 = topk）
  const int* slot_expert = nullptr; // [n_slots] 由 exp_off 构造的专家 id（不是 all_idx！）
  const double* expert_priority = nullptr; // [n_experts] 或 nullptr；0/NaN/负=静音（只影响额外信用，不影响保底）
  int hidden = 0; int inter = 0; int quant_bits = 4;
  int tiles = 0;                    // 0 → ceil(inter/8)；down 需显式传 tiles=ceil(hidden/8)
};
struct Allocation {
  std::vector<int> slot_budget;    // [n_slots]，1..tiles
  std::vector<int> expert_budget;  // [n_experts]，每专家总 CTA（0 = 不活跃）
  std::vector<int> expert_slots;   // [n_experts]，每专家活跃槽位数（= demand）
  int credit_total = 0;            // 本层发放的总信用（clamp 后的 C）
  int total_ctas = 0;              // sum(slot_budget)
  int credit_unused = 0;           // 因每专家 cap 放不下的信用（上限约束）
  int tiles = 0;
};
struct SchedulerConfig {
  Mode mode = Mode::Performance;   // 注意：默认是 Performance，runner 必须 configure
  Hardware hw;
  double aging_gain = 0.25;
  int max_age = 8;
  int credit_cap = 0;              // >0 覆盖 capacity（用于静态池）；0 = 用 hw.cta_capacity()
};
class Scheduler {
 public:
  Scheduler() = default;
  explicit Scheduler(const SchedulerConfig&);
  void configure(const SchedulerConfig&);
  const SchedulerConfig& config() const;
  Mode mode() const; void set_mode(Mode);       // set_mode 不自动重设 controller
  void reset();
  void set_credit_override(int total_ctas);     // 0 = 清除；>0 = 下次 schedule 的总 C（会被 clamp）
  int credit_override() const;
  Allocation schedule(const LayerWorkload& wl) const;  // const：不改 ledger，可重复调用
  void end_layer(const LayerWorkload& wl, const Allocation& alloc);  // 更新 aging/stats，每层只调一次
  int policy_credit(int n_slots, int tiles) const;
  struct Stats {
    uint64_t layers=0, slots=0, ctas=0, credits=0, unused=0, clamped_layers=0, reclaimed=0;
    double avg_slot_budget = 0.0;
  };
  const Stats& stats() const; void reset_stats();
  const std::vector<double>& ages() const;
};

struct ControllerConfig {
  double step = 0.125;       // 每次调整的乘法步长 12.5%
  double hysteresis = 0.02;  // 判断“变好/变坏”的相对阈值 2%
  double ema_alpha = 0.25;   // EMA 平滑系数
  int cooldown = 8;          // 两次调整之间至少观察的样本数
  int warmup = 4;            // 首次调整前的样本数
  int patience = 6;          // 无显著信号时，多少样本后强制继续探一步
};
class FeedbackController {
 public:
  FeedbackController() = default;
  explicit FeedbackController(const ControllerConfig&);
  void configure(const ControllerConfig&);
  void begin(int lo, int hi, int initial_total);  // lo/hi 为 C 的上下界；reset 全部状态
  void reset();
  int observe(double metric);  // metric 越小越好（ms/layer 或 J/layer）；非法值被忽略；返回下一个 total()
  int total() const; int lo() const; int hi() const; int direction() const; // -1/0/+1
  double ema() const; int adjustments() const; bool active() const;
};

std::string scheduler_stats_json(const Scheduler&);
std::string controller_stats_json(const FeedbackController&);

// ---- 本设计新增（[目标]，P1；不改变已有接口） ----
// 把总信用对齐到 wave_quantum 的整数倍（波次对齐，见 §6.4）：
int wave_align_credit(int credit, int n_slots, int tiles, int wave_quantum);
// 可选：std::string profiler_stats_json(const Profiler&);（当前无，报告用 runner 自行格式化）

}  // namespace ges
```

**使用顺序（必须遵守）**

```cpp
ges::LayerWorkload wl{};
wl.layer = layer; wl.n_experts = ne; wl.n_slots = nact;
wl.slot_expert = slot_expert.data();
wl.hidden = hidden_; wl.inter = expert_inter_; wl.quant_bits = 4;
wl.tiles = tiles_gu;                          // gate/up 用
// --- A: gate/up ---
ges_sched_.set_credit_override(C_gu);
ges::Allocation A = ges_sched_.schedule(wl);
// --- B: down（同一 wl 对象，改 tiles；不改 slot_expert） ---
ges::LayerWorkload wl_dn = wl; wl_dn.tiles = tiles_dn;
ges_sched_.set_credit_override(C_dn);
ges::Allocation B = ges_sched_.schedule(wl_dn);
ges_sched_.set_credit_override(0);            // 必须清掉！否则下层的 policy 会误用残留 override
// 提交/结束：只在 gate 的 A 上 end_layer（见 §6.2）
```

注意：

- `schedule()` 是 `const`，不更新 aging；`end_layer()` 才更新。**不要用 `schedule()` 的结果去推断 aging 已更新**。
- `set_credit_override(0)` 必须每次显式清掉。WIP 是一次 override 后 reset；改成两套预算后，忘记清零会把 `C_dn` 当成下一层的 gate 信用。
- `configure()` 会清空 ages/override/stats，`set_mode()` 不会；运行时不要中途 `set_mode` 切换模式（MVP 配置在启动时固定）。
- `SchedulerConfig.mode` 默认是 `Performance`（头文件默认构造），所以 `ges_init` 必须在任何 `schedule` 前 `configure(sc)`；`parse_mode` 失败必须显式置 Off。

### 4.2 `include/engine/ges_energy.h`（[已落盘]，唯一 NVML 封装）

```cpp
namespace ges {
struct EnergySample {
  bool ok = false;
  uint64_t timestamp_us = 0;   // steady_clock 单调微秒
  double power_w = 0.0;        // mW → W
  double temp_c = 0.0;
  double sm_util_pct = 0.0;    // NVML 的 GPU/SM 利用率 0..100
  double mem_util_pct = 0.0;
  double mem_used_mb = 0.0; double mem_total_mb = 0.0;
  double total_energy_j = 0.0; bool has_total_energy = false; // 可选硬件累计能量计数器
  std::string error;
};
uint64_t energy_now_us();

class NvmlMonitor {                     // 不可拷贝；同一实例不可多线程同时 open/sample/close
 public:
  NvmlMonitor(); ~NvmlMonitor();
  bool open(int device_index = 0) noexcept;  // 失败不抛：available()==false，error() 有原因
  void close() noexcept;
  bool available() const noexcept;
  bool sample(EnergySample& out) noexcept;    // power/temp/util/memory 必需；失败 ok=false 并填 error
  const std::string& error() const noexcept;
  const std::string& device_name() const noexcept; int device_index() const noexcept;
  const std::string& driver_version() const noexcept; const std::string& nvml_version() const noexcept;
  const std::string& dll_path() const noexcept;
  bool has_total_energy() const noexcept; const std::string& total_energy_error() const noexcept;
  static void set_dll_path_override(const std::string& path) noexcept;
};
// DLL 查找优先级：set_dll_path_override > GES_NVML_DLL 环境变量 > <System32>\nvml.dll >
// "nvml.dll" (Windows 搜索路径) > %ProgramFiles%\NVIDIA Corporation\NVSMI\nvml.dll。
// 显式 override 是权威的：它失败时不再试默认候选。NVML 以进程级引用计数 init/shutdown。

class EnergyIntegrator {                 // 纯逻辑，无需 GPU
 public:
  bool add(double power_w, uint64_t timestamp_us); // 梯形积分；拒绝 NaN/负功率/回退时间戳/溢出
  double energy_j() const; double last_power_w() const;
  uint64_t sample_count() const; uint64_t rejected_count() const; bool has_last() const;
  double energy_j_held_at(uint64_t timestamp_us) const; // 把最后值外推到 ts（不改状态）
  void reset();
};
struct GesEnergySnapshot { bool available=false; uint64_t sample_count=0; double energy_j=0,
  avg_power_w=0, peak_power_w=0, last_power_w=0, duration_s=0; };
class EnergyAccumulator {                // 只接受 ok 的样本；累计积分/平均/峰值
 public:
  bool add(const EnergySample& sample); bool add(double power_w, uint64_t timestamp_us);
  void reset(); const GesEnergySnapshot& snapshot() const; const EnergyIntegrator& integrator() const;
};
std::string energy_sample_json(const EnergySample&);
std::string energy_snapshot_json(const GesEnergySnapshot&);
}  // namespace ges
```

说明：

- NVML 调用（`nvmlDeviceGetPowerUsage` 等）**没有 CUDA 设备索引到 NVML 索引的可靠映射**；WIP 固定 `open(0)`，当进程用到的 CUDA 设备不是 0 时会采到别的卡。P1 需从 CUDA 设备信息/PCI Bus ID 映射，或在启动日志写明“NVML device 0”；MVP 单卡场景可接受但必须记录。
- 能量采样是**板卡功率外推**：`nvmlDeviceGetTotalEnergyConsumption` 若可用也是累计计数器；本设计不把两者混用为“精确端到端能耗”。§8.4 给出失败与不确定度处理。
- 未封装的指标：显存带宽（NVML 无直接口）、Tensor Core 利用率、队列长度、clock。需求 PART 3.7 中这些项在本 MVP 报告里写 `null`/N/A，不伪造。
- `EnergyAccumulator` 快照只有 `available/sample_count/energy_j/avg_power_w/peak_power_w/last_power_w/duration_s`。报告中的 `energy` 对象就是它的 JSON；**这是 GES 采样窗口内的能量，不是整模型 J/token**。端到端 J/token 由 bench 工具用独立功率采样 × 整段 decode 墙钟计算。

### 4.3 建议新增的 runner 内部类型（非公共 API；[目标]）

```cpp
// 建议放在 runner.h 的私有区（或 runner.cpp 匿名 namespace）
struct GesPendingLayer {
  int layer = 0;
  int n_slots = 0;
  bool det_down = false;
  ges::Allocation gate, down;      // A, B（保存以用于 profiler/报告）
  int credit_gate = 0, credit_down = 0;
  int total_ctas_gate = 0, total_ctas_down = 0;
  // 该层 starting credit 等（用于报告/公平性追踪，可选）
};
```

- 由于 n=1 decode 每层只有一次 gate/up 与一次 down（`nact=topk ≤8`，`slots_per_launch=65535` 或 det 时的 chunk 计算），chunk 循环通常只跑一次；但代码应保留 chunk 语义：grid.y=chunk，`slot_budget` 指针偏移 `slot0*4`；`C`/Allocation 以整个 n_slots 为单位。MVP 的单 token 路径里不会出现跨 chunk 的同一 expert；将来多 token 时 **B 需要按 chunk 还是整层预算**要另行设计（当前先整层分配再按 chunk 上限取 max）。
- 不把 `GesPendingLayer` 放进 `ges.h`（保持 Core 纯逻辑、与 CUDA 解耦）。

### 4.4 线程、热路径与生命周期约定

| 项 | 约定 |
|---|---|
| 线程 | DenseRunner 的推理线程独占 Scheduler / Controller / Profiler / NvmlMonitor / events；MVP 不开 agent 线程。Core 类型非线程安全，多线程复用需外部锁（优先每线程独立实例） |
| NVML | 同一 NvmlMonitor 不能并发 `open/sample/close`；不需要每 GPU 一个 monitor；不把 monitor 放静态全局。`open` 在首个 GES 层初始化（或 P1 启动时）一次；关闭在 DenseRunner 析构/`ges.close` |
| 热路径分配 | `schedule()` 内部每个 `std::vector` 都是新分配（n_experts 最大 256，n_slots 8，MVP 可接受）；Profiler/Controller 无堆分配；日志限频（前 3 层 + 每 50 层）；**禁止**每层 `std::string` 拼接大 JSON/`fprintf` 刷屏；报告只在 shutdown 写 |
| Event | `cuda::Event` 默认构造为空，`record()` 首次才 `cuEventCreate`；不能在捕获期首次创建。`elapsed_ms()` 只调用 `cuEventElapsedTime`，**不等待**；必须在流已同步、事件完成后调用。当前 runner 只有 3 个 event，不足以为每层延迟保存，需 per-layer/ring event。 |
| 预算 buffer | `cuda::Buffer` 大小按 n_slots×4；n_slots 在单 token 下恒为 topk，不随层变化（除非模型有动态 topk，未支持）。上传后不可在 kernel 消费前改写；`upload_async` 的源必须在拷贝完成前保持有效。 |
| 设备切换 | `NvmlMonitor` 的 device index 与 CUDA device 绑定；多卡环境未验证，MVP 仅保证单卡默认路径 |
| 失败状态 | `ges_inited_` 只表示“已尝试初始化”；Off/缺 kernel/未知模式均应留原因；任何 `schedule` 失败都只跳过该层 GES，不半启动，不污染 next-layer 状态 |

---

## 5. 估算公式、tiles 与数值例子

### 5.1 `estimate_work` 公式（与 `src/ges.cpp:41-72` 一致）

对一次专家评估（`tokens` = 该专家的 token 槽位数；WIP 对单 token 解码为 `slots_e=1`）：

```
FLOPs        = 3 × 2 × hidden × inter × tokens
             = 6 × hidden × inter × tokens
weight_bytes = 3 × hidden × inter × quant_bits / 8
act_bytes    = tokens × 4 × (2 × hidden + inter)
bytes        = weight_bytes + act_bytes
AI           = FLOPs / bytes
ridge        = (hw.fp32_gflops > 0 && hw.dram_bw_gbps > 0) ? hw.fp32_gflops / hw.dram_bw_gbps : 8.0
memory_bound = AI < ridge
tiles        = ceil(inter / 8)             // gate/up 的行 tile 数（8 行/tile）
```

- `tokens<=0 || hidden<=0 || inter<=0` 的退化路径：`flops=0, act_bytes=0, bytes=weight_bytes`，`ai=0`，`memory_bound=true`，`tiles` 按正的 `inter` 算（否则 0）。
- `fp16_tflops` 当前**不参与** bound 计算（只是预留字段）；不要把 `fp16_tflops` 当 Tensor Core 预算依据。
- `ridge = 8.0` 只是“GDDR6 常见约 8 FLOP/B”这个注释里的粗略回退值；当 `fp32_gflops` 为 0（WIP 未填）时所有 `AI≥8` 的情况都会被归为 compute-bound，这与 3060 实际 fp32 峰值/带宽比（约 12.7 TFLOP/s÷360 GB/s≈35 FLOP/B）不一致。**bound 分类只是估算器的启发式字段，MVP 不拿它做调度决策**，只写日志/报告，并在报告标注 ridge 的来源（8 或实测参数）。
- 单位：`fp32_gflops` 用 GFLOP/s、带宽用 GB/s 时，ridge 单位正好是 FLOP/byte。

### 5.2 CTA tiles、预算取整与 wave 对齐

- gate/up 的满预算 tiles：`T_gu = ceil(inter / 8)`。一个 CTA（256 线程 = 8 warps）处理一个 tile = 8 行；warp 负责一行，`row = tile*8 + warp`，`row >= inter` 的行不写。
- down 的满预算 tiles：`T_dn = ceil(hidden / 8)`。一个 CTA 8 warps，每 warp 处理一行，`row = blockIdx.x*8 + warp`；一个 warp 的 32 个 lane 沿 `inter` 做 `qrow` 点积 + warp reduce；`budget=b` 时 `row += b*8`。
- 预算 `b` 为整数，**必须** `1 ≤ b ≤ T`（队列宽度至少 1；否则某槽位完全没人干活）。`b = 0` 在内核里表现为“所有 block 提前 return、该槽位不写”，只允许测试里使用，runner 绝不能发 0。
- 调度器解中每个槽位预算来自整数化后的 expert budget；`credit_total C ∈ [n_slots, n_slots×T]`。C 的下界保证每个槽位（因此每活跃专家）至少 1 个 CTA。
- **取整规则（确定性）**：
  - 权重 water-fill 用 double；整数化 `floor(extra + 1e-9)`，剩余按小数部分降序分配；小数相同按 expert index 升序（`std::stable_sort` + 显式比较）→ 确定性。
  - `C_dn = clamp(llround(C_gu × T_dn / T_gu), n_slots, n_slots×T_dn)`：`std::llround`（.5 远离零），C_dn 至少 n_slots。
  - Controller 步长 `std::lround(total × (1 ± step))`；若取整后没变，`next += dir` 强制至少变 1，再 clamp。
  - `wave_align_credit`（新）用 `k = (c + q/2)/q`（.5 向上取整到更大信用），clamp 到 `[ceil(lo/q), floor(hi/q)]` 内可用的整数倍；若区间内没有 q 的倍数则返回 clamp 后的 c（不破坏下界）。`q = sm_count`。
- **波次对齐的含义**：`q = sm_count = 28` 时，C 为 28 的倍数的好处是名义上每个 SM 分到相等的 CTA 数（例如 224 → 每 SM 8 个 CTA；252 → 每 SM 9 个）。它**不是**硬件 wave 的严格定义（硬件调度取决于占用率、寄存器、访存延迟）；`cta_capacity=28×8=224` 也只是策略池的**名义**一波。sm_86 上 256 线程块受 1536 线程/SM 限制通常最多 6 个 CTA/SM，真正“满占用一波”是约 168，需要用 `cuOccupancyMaxActiveBlocksPerMultiprocessor` 查询后填 `max_ctas_per_sm`（P1；当前 WIP 硬编码 8 并在注释/报告里应写明这是名义值）。**不要**在文档里把 224 称为硬件的 occupancy 上限。
- 256 线程/CTA、`nwarp=8` 是上述 tiles 公式的前提；改 blockDim 必须同时改 tiles 公式与内核的 `nwarp` 逻辑（不建议 MVP 改）。

### 5.3 数值例子（仅公式推演，不是性能预测）

公共硬件默认：`sm_count=28, max_ctas_per_sm=8 → C_capacity=224`，`dram_bw=360 GB/s`，`fp32_gflops=0` → ridge 8。`quant_bits=4`。

**例 A：Qwen3.6-35B-A3B（Q4_K_M；hidden=2048, inter=512, topk=8, ne=256；旧记录 40 层，31 层 offload → 仅 gpu_n==ne 的层可进 GES）**

| 量 | 单槽位（tokens=1） | 8 个活跃槽位（若按全层合计，仅展示公式） |
|---|---|---|
| FLOPs | 6×2048×512 = 6,291,456 | 50,331,648 |
| weight_bytes（4 bit 名义） | 3×2048×512×4/8 = 1,572,864 B（1.5 MiB） | 同左 × 8（不同专家各 1.5 MiB） |
| act_bytes | 4×(4096+512) = 18,432 B | 147,456 B |
| bytes | 1,591,296 B | 1,720,320 B |
| AI | ≈3.95 FLOP/B < 8 → memory_bound | ≈29.3 → 按 fallback ridge 8 会判 compute_bound（用 fp32 12.7 TFLOP/s 则 ridge≈35.3，仍 memory_bound）→ 说明 bound 字段不可靠 |
| tiles | T_gu=ceil(512/8)=64；T_dn=ceil(2048/8)=256 | 同 |
| 满预算 C_gu / C_dn | 1 槽 64 / 256 | 8 槽 512 / 2048 |
| Balanced 初始 C（policy pool） | — | C_gu=min(224,512)=224 → 每槽 28；C_dn=round(224×256/64)=896 → 每槽 112 |

> 注意：GGUF Q4_K 实际每权重约 4.5 bit（256 权重块 144 B 含 scale），按 4 bit 名义估算低估权重字节约 11%。示例的 `1.5 MiB` 与审计里 `3×589,824 B=1.69 MiB`（Q4_K 实际块大小）不一致是正常现象；估算器只用于相对比较与报告，**不是精确 DRAM 流量计数器**。

**例 B：DeepSeek-Coder-V2-Lite（Q5_K_M；hidden=2048, inter=1408, 64 experts, topk=6, shared=2）**

- T_gu = ceil(1408/8) = 176；T_dn = 256；单槽 FLOPs = 6×2048×1408 = 17,301,504；weight = 3×2048×1408×0.5 = 4,325,376 B；act = 4×(4096+1408)=22,016 B；bytes≈4.347 MB；AI≈3.98。
- 单 token 6 个槽位：C_gu_full=6×176=1056；C_gu_balanced_initial=min(224,1056)=224（6 个槽位按均分得到 38,38,37,37,37,37，取决于整数余数分配）；C_dn=clamp(round(224×256/176),6,1536)=round(325.818)=326（每槽约 54，按余数分配）。
- 该模型的 `dev_route` 因含 Q5_1 自动关闭 → host 路由；是否全层 GPU 常驻需用 `engine plan` / 实际日志验证（12 GB 卡上 11.85 GB 权重 + KV 很可能部分 offload，因此 GES 可能只覆盖部分层）。

**例 C：预算极小（控制器下探极限）**

- n_slots=8, T_gu=64：`lo=8`，即每槽 1 个 CTA。此时 8 个 CTA 分到 28 SM 的卡上→ 大部分 SM 空闲，层延迟大概率显著上升（这是 n=1 的“限流”，不是均衡）。所以 Controller 的 `lo=n_slots` 只是安全下限，不是推荐工作点；Energy 模式下若控制器一路下探到 lo，很可能换来“低功率但更慢、总 J/token 反而上升”。必须实测 J/layer 与层时延。可考虑在后续用 `credit_cap`/配置抬高 static 下限（未在 MVP 配置中出现，不擅自加键）。

### 5.4 估算器的用途与局限（必须写进报告/文档）

1. **用途**：Profiler 记录 experts 的 FLOPs/bytes、报告 top experts；估算器给出 tiles；`memory_bound` 作粗略提示；不直接参与 credit 分配（调度 demand 用的是槽位数，不是 FLOPs）。
2. **局限**：
   - 4-bit 名义字节 ≠ 实际 GGUF 量化块字节（Q4_K≈4.5 bpw；Q6_K≈6.56 bpw；Q5_K≈5.5 bpw；Q8_0≈8.5 bpw；Q5_1≈6 bpw）；Q5_1 与 Q6_K 等类型在 WIP 里仍按 `quant_bits=4` 记录。若要把 bytes 作正经指标，应按 `q_experts` 实际类型/张量字节数计算（P1，不在本次）。
   - `weight_bytes` 是“每个专家评估一次”的权重；多槽位同专家（prefill）时，当前逐槽位内核会**每个槽位重新读同样权重**，模型却只计一次 → 高估 AI；MVP `n_tokens==1` 时每专家最多 1 槽，影响小。
   - `act_bytes` 只是粗略（2×hidden + inter）×4×tokens；没有计 atomicAdd 写冲突、gact 读回、shared/expert 分支、cache 命中。
   - `memory_bound` 在没有 fp32 峰值时用 ridge=8 是错误风险区；**不要**拿它做性能结论。
   - `ExpertRecord.tokens` 在 WIP 传 `slots_e`（活跃槽位数），不是 token 数（单 token 下二者数值相等但语义不同）；`last_tokens` 同理。`quant_bits` 硬编码 4。`time_ms` 是按 credit 比例 `layer_ms × eb / total_ctas` 分摊的**估算**，不是按专家单独计时（没有 per-expert kernel 就没有 per-expert 时间）。
- Profiler 记录每个活跃 expert 每层一条；`--ges-report` 如要列 256 个专家，需裁剪/聚合（WIP 无 profiler 输出）。

---

## 6. Compute Credit 调度算法（Scheduler）

### 6.1 信用的来源与单位

- **单位**：CTA 数。所有 `credit`、`budget` 变量都是“每层最多可发射多少个工作 CTA”，不是 SM 数、不是瓦数、不是百分比。
- **模式系数（诚实说明）**：实现里没有连续的 `α_mode` 可调参数；模式对总信用的作用是离散的——Off 不启用（α=0）；Balanced/Energy 取名义容量池 `min(C_capacity, full)`（相对容量池 α=1.0）；Performance 绕过容量池直接取 `full = n_slots × T`（相当于 α 大到 cap 不生效）。它与 `credit_cap`（覆盖容量池，默认 0）是两个独立输入，不能混为“调容量”。
- **容量池**：`cta_capacity = Hardware.sm_count × Hardware.max_ctas_per_sm`，默认 `28 × 8 = 224`。`SchedulerConfig.credit_cap>0` 时用它覆盖容量池（静态池 A/B 扫描用）。这是策略账本上的名义容量，**不是硬件 occupancy 保证**（§5.2 已说明 sm_86 上 256 线程块通常约 6 CTA/SM）；把 8 换成 occupancy 查询结果是 P1。
- **tiles**：gate/up 的满预算 `T_gu = ceil(inter/8)`；down 的满预算 `T_dn = ceil(hidden/8)`。同一层两个 tiles 不同，所以有两个 Allocation。
- **总信用 C**：`C ∈ [n_slots, n_slots×T]`。下界保证每个槽位至少 1 个 CTA；上界保证每槽位不超过满 tiles。
- **`policy_credit(n_slots, tiles)`（[已落盘]）**

  ```
  full = n_slots × tiles
  if mode ∈ {Off, Performance}: return full
  cap = (credit_cap > 0 ? credit_cap : hw.cta_capacity())
  cap = clamp(cap, n_slots, full)
  return cap
  ```

  因此默认 Balanced/Energy 初始总信用 = `min(224, n_slots×T)`（下限 `n_slots`）。8 槽、T_gu=64 时为 224；6 槽、T_gu=176 时也是 224。`Off` 在 runner 里有独立早退，不靠 `policy_credit`。
- **`ges_credit>0` 钉死**：`C_gu = clamp(ges_credit, n_slots, n_slots×T_gu)`；不 wave-align；不 observe；`ges_feedback` 无效。若 `ges_credit` 小于 `n_slots` 会被抬到 `n_slots`（核心里 `schedule()` 的 clamp）。
- **两套预算（lead m00201 定稿，[目标] P0）**：

  ```
  C_gu = 当前使用的 gate/up 总信用（aligned 之后的值）
  C_dn = clamp( llround(C_gu × T_dn / T_gu), n_slots, n_slots × T_dn )
  A = Scheduler.schedule(wl with tiles=T_gu, override=C_gu)
  B = Scheduler.schedule(wl with tiles=T_dn, override=C_dn)
  ```

  - 两者共享同一 `slot_expert[]`、`n_experts`、`n_slots`、`expert_priority`、估算器参数、当前 `ages[]`（只读）。**`A` 与 `B` 各自独立守恒、独立整数化、独立按需求/优先级/aging 加权**；不是把 A 的每槽预算按比例缩放（WIP 是缩放，P0 要改）。
  - `C_dn` 是 C_gu 的单调函数（比值 `r = T_dn/T_gu`）：C_gu 在合法区间内增 → C_dn 非降；`C_gu = n_slots`（极低）→ `C_dn` 至少 `n_slots`；`C_gu = n_slots×T_gu`（满）→ `C_dn = n_slots×T_dn`。例：8 槽 T_gu=64 T_dn=256：C_gu=224→C_dn=896（每槽 112）；C_gu=512→C_dn=2048；C_gu=8→C_dn≥8。
  - **`end_layer` 只对 A 调一次**。`Scheduler` 的 ages 与统计（layers/slots/ctas/credits/unused/clamped_layers/reclaimed）只记录 gate/up 账本；down 的 `credit_unused`、`total_ctas` 由 runner 单独累计并报告（WIP 的 `ctas_issued` 已是 gate+down，但 `ctas_credit` 仅 gate，目标要拆开）。若误对 B 再调一次 `end_layer`：层计数翻倍、aging 每层推进两次、`prev_credit` 被 C_dn 覆盖（下次 reclaimed 会把 under/over 交错计算）——这是要避免的 bug。
  - 两套预算需要**两个 device buffer**（`gateup_budget`、`down_budget`，各 `n_slots×4` 字节）；不能原地复用同一 buffer 给两个 kernels，因为 down 启动时 gate 可能仍在读自己的预算数组（同一 stream 顺序执行虽安全，但为清晰、为将来并发的健壮性仍分开）。
  - MVP 的 `n_tokens==1` 下 `n_slots = topk`（≤8），C_dn/C_gu 的比值使两个 kernel 的“每槽工作量/预算”大致成比例（gate 满 64，down 满 256，比值 4）。

### 6.2 `Scheduler::schedule(wl)` 的精确步骤（[已落盘]，`src/ges.cpp:159-286`）

输入：`wl.n_slots = n`、`wl.n_experts = E`（0 时取 `max(slot_expert)+1`）、`wl.slot_expert[0..n)`、`wl.tiles = T`（0 时取 `ceil(inter/8)`）、`wl.expert_priority`（可空）、`wl.quant_bits/hidden/inter`（估算用）。

```
1. 校验：n>0、slot_expert 非空、T>0；e=slot_expert[s] ∈ [0,E)；否则返回空 Allocation
   （runner 侧必须把空 Allocation 当作“跳过 GES，走该层原路径”，不能发 grid.x=0 的 kernel）。
2. demand[e] = # { s : slot_expert[s] == e }；expert_slots = demand。
3. C = (credit_override > 0 ? credit_override : policy_credit(n, T))；C = clamp(C, n, n×T)。
4. 保底：每个槽位 1 个 CTA → extra[e]=0，每专家预算 base[e]=demand[e]；剩余 R = C − n 个“额外 CTA”。
5. 权重：w[e] = demand[e] × p[e] × (1 + aging_gain × age[e])；
   p[e] = (expert_priority ? expert_priority[e] : 1)；p 为 NaN/≤0 → p=0（该专家只拿保底，不拿额外）。
   上限：cap[e] = demand[e] × (T−1)（每专家总预算 ≤ demand[e]×T；单槽位 ≤ T）。
6. 注水（最多 16 轮，所有未封顶专家按 w 比例分剩余 R）：
     for iter in 0..15:
       rem = R − Σ extra[e]；若 rem ≤ 1e-9 break
       W = Σ w[e] (仅 extra[e] < cap[e] 的 e)；若 W ≤ 0 break
       for e with w>0 and extra<cap:
           add = rem * w[e] / W
           add = min(add, cap[e] − extra[e])       // 封顶
           extra[e] += add
   若全部封顶仍有剩余：credit_unused = C − (n + Σ extra)。
7. 整数化：x[e] = floor(extra[e] + 1e-9)；按 frac(extra[e]) 降序、同 frac 按 expert index 升序做 stable_sort，
   然后按该顺序把 `R − Σ x[e]` 个 1 逐个分给 x[e]+1 ≤ cap[e] 的专家，直到分完或所有人都到 cap。
8. expert_budget[e] = demand[e] + x[e]；total = Σ expert_budget；credit_unused = C − total（可能为 0）。
9. 展开到槽位：对每个活跃专家 e（按 e 升序、槽位在其 [exp_off[e],exp_off[e+1]) 内的顺序）：
     base_s = expert_budget[e] / demand[e]；rem_s = expert_budget[e] % demand[e]；
     该专家的第 i 个槽位（i=0..demand[e]-1）预算 = base_s + (i < rem_s ? 1 : 0)。
   这样同专家内最多差 1 个 CTA；单 token 时每专家 1 槽，直接等于 expert_budget。
10. 返回 { slot_budget[n], expert_budget[E], expert_slots[E], credit_total=C, total_ctas=total,
    credit_unused, tiles=T }。
```

要点：

- **权重只在“额外 CTA”上生效**；保底每专家 `demand[e]` 不受 priority/aging 削减（`p=0` 也保留保底），这是防饿死的底线。
- `T=1` 时 `cap=0`，只能每槽 1，`credit_unused = C−n`（上限约束导致，属于正常）。
- 浮点比较/排序是确定性的且不依赖容器地址（显式用 expert index 打破平局）。
- **估算器的 FLOPs/bytes 不参与这里**：调度 demand 是槽位数，priority 是可选外部输入；MVP 的 runner 不设置 `expert_priority`（恒 nullptr → 1）。这是设计边界，不要写成“按 FLOPs 分配”。
- `schedule()` 是 const、不写 ages/stats/override；重复调用同输入同状态的结果逐位相同。**“active（活跃）专家”= demand>0 的专家**；E 可以大于 demand 的数量（Qwen3.6-35B 是 256 里活跃 8）。

### 6.3 层结束：aging、回收与统计（`src/ges.cpp:288-337`）

```
fair[e] = C × demand[e] / n                     // 本层按槽位数比例的平均份额
if demand[e] == 0: age[e] = 0
else if expert_budget[e] + 0.5 < fair[e]: age[e] += 1     // 明显低于份额：饥饿 → 老化加分
else if expert_budget[e] > fair[e] + 0.5: age[e] -= 1     // 明显高于份额：降温
age[e] = clamp(age[e], 0, max_age)
stats.layers += 1；slots += n；ctas += C 的 n_slots 总和（= total）；credits += C；
unused += credit_unused；if credit_unused > 0: clamped_layers += 1
if C < prev_credit: reclaimed += prev_credit − C
prev_credit = C
avg_slot_budget = ctas / slots
```

- 例：8 槽等权，C=225 → 剩余 217 个额外 CTA 均分 27 余 1，一个专家 29、其余 27；`fair=28.125` → 29 > fair+0.5 的 age−1，27 的 age+1；下一轮的水位权重 `1+0.25×age` 让 27 的专家优先拿到余数。C=224 时每槽 28，age 不变。Qwen 8 槽 224 是整数，调度器在默认池下确实退化为等分；aging 只在非整除或 cap 边界时可见。
- **“回收”的含义**：`credit_unused = C − Σ slot_budget` 是本层因每专家 cap 放不下而没发出去的信用；它**不结转**到下一层——下一层的 C 由模式/控制器/覆盖值重新决定。`reclaimed` 只是在 `C` 比上层的 `C` 小时记录差额（用于报告“控制器收缩了预算”），不是把额度存到以后。**任何情况下都不回收权重/显存/专家数据**。
- **没有跨层信用账户**。如果下一层仍没用完，一样丢弃并重新统计。`credit_unused` 多说明全层都在 cap（如很多专家只有 1 槽位且 C 接近满），不是错误。
- **持久状态**：`ages[]`、`prev_credit`、`stats` 跨层持续累计；`Profiler`/`Controller` 同理。MVP 不按请求 reset（DenseRunner 生命周期内累计；见 §12 风险：serve 下跨请求状态延续）。run 子命令单次进程可视为从零开始。

### 6.4 Balanced 的波次对齐（[目标]，P1；当前 WIP 未实现）

```cpp
// q = sm_count；lo = n_slots，hi = n_slots * T_gu。仅对“非 pin 的 Balanced 应用值”调用。
int wave_align_credit(int c, int n_slots, int tiles, int q) {
  int lo = n_slots, hi = n_slots * tiles;
  c = std::clamp(c, lo, hi);
  if (q <= 0) return c;
  int kmin = (lo + q - 1) / q;          // ceil(lo/q)
  int kmax = hi / q;                    // floor(hi/q)
  if (kmax < kmin) return c;            // 区间内没有 q 的倍数，不对齐（合法边界）
  int k = (c + q / 2) / q;              // 四舍五入到最近的 q 倍数（.5 向上）
  k = std::clamp(k, kmin, kmax);
  return k * q;
}
```

- 作用点：**定 C_gu 的最后一步**（controller `.total()`、policy 初值之后；`ges_credit` pin 与 Performance 不调用）。然后用对齐后的 `C_gu` 派生 `C_dn`。
- 例：8 槽 T_gu=64，q=28：lo=8→kmin=1，hi=512→kmax=18 → 可用值 {28,56,…,504}；初值 224=8×28 不变。Controller 若报 250 → 252。hi 的 512 本身不是 28 的倍数，Balanced 最大对齐工作点为 504；满预算 512 只由 Performance/pin 使用。
- **为什么**：名义上把总 CTA 数对齐到 SM 数的整数倍（每 SM 一样多的 CTA），避免最后一波只有部分 SM 忙；在 C 由控制器连续变化时减少“多 1 个 CTA 反而更慢”的锯齿。**它不是严格的硬件 wave**（occupancy 才是）；对齐只改信用整数值，不保证性能。`cta_capacity` 默认 224 已含 8×28，也是对齐的。
- `lo` 会被抬到至少 `ceil(n_slots/q)·q`（例如 8 槽时的 28），因此“每槽位 1 个 CTA”的极端下界在 Balanced 不可达；这是为了不让 28 SM 的卡只用 8 个 CTA 空转。`ges_credit` pin=8 仍可直达 8（绕过对齐）。**Energy 不做对齐**（需要更细的步长，且它由能耗反馈驱动）；Performance 满预算也不对齐。
- 对齐不放宽 `[n_slots, n_slots×T_gu]`；对齐后的值仍 ≥ 每槽 1、≤ 每槽 T。报告同时记录 `controller.total()` 与 `credit_applied`（aligned）以区分。

### 6.5 可单测的调度性质（验收清单）

| # | 性质 | 测试断言 |
|---|---|---|
| P1 | **守恒** | 对任意合法 C、任意 slot_expert：`Σ slot_budget == total_ctas == C − credit_unused`；`Σ expert_budget == total_ctas`；`credit_unused ≥ 0` |
| P2 | **上界** | 每槽 `1 ≤ b ≤ T`；每专家 `expert_budget ≤ demand[e]×T`；`total_ctas ≤ C ≤ n_slots×T`；空 workload 返回空；非法 expert id 返回空 |
| P3 | **保底** | C≥n 时每个活跃槽位至少 1；`expert_priority[e]=0/NaN/负数` 不使 `expert_budget[e] < demand[e]` |
| P4 | **按需求比例** | 无 cap、等权：`extra[e]/demand[e]` 在专家间相等（差 ≤1 个整数余数）；`C` 增大时每专家预算非降（在 cap 内） |
| P5 | **优先级只在额外部分生效** | `p_high=4, p_low=1` 时高优先专家先拿额外；低优先仍得保底；总和不超 C |
| P6 | **aging** | 连续多轮中某活跃专家明显低于 fair，则其 age 增加、后续获得额外 CTA；明显高于 fair 的 age 减少；age ∈ [0,max_age]；inactive age=0 |
| P7 | **防饿死（软 aging + 硬保底）** | **硬保证**只有每槽位 1 个 CTA（总 `demand[e]` 个）：priority/aging 都不能削减保底。aging 是**软的**：`age` 封顶 `max_age=8`，权重因子封顶 `1 + 0.25×8 = 3×`，可被任意大的固定 priority 压倒，因此**不声称**“任意 priority 下任何活跃专家有限轮内必得额外 CTA”。单测只断言：低份额专家 age 递增、在高份额专家 age 递减、aging 增大低份额专家的后续份额、age∈[0,max_age]、inactive=0、保底永不减少 |
| P8 | **确定性 / 幂等** | 同一 `(C, slot_expert, ages, priority)` 调用 `schedule()` 两次：逐元素相同；调用 `schedule()` 后 `ages/stats/override` 不变；不同 `slot_expert` 排列顺序（在 expert 分组内）不改变 expert_budget（槽位展开顺序按 exp_off 位次） |
| P9 | **cap / unused 统计** | C 超过 Σ demand[e]×T 或 T=1 时，多余部分进入 credit_unused，clamped_layers++；其余专家仍按权重分到 cap 上限 |
| P10 | **回收统计** | 对 C 序列 [C1,C2,…]，`reclaimed == Σ max(0, C_{t-1}−C_t)`；没有跨层信用结转（下一层从 fresh C 开始） |
| P11 | **end_layer 只影响 aging** | 对 A 调一次 end_layer 后 ages 更新符合 6.3；调两次会双更新（测试应把“双调”标为调用方错误而不是期望行为） |
| P12 | **两套预算** | 对 C_gu 的扫描（含 non-multiple）：`C_dn == clamp(llround(C_gu×T_dn/T_gu), n, n×T_dn)`；C_dn∈[n, n×T_dn]；C_gu 增大 C_dn 非降；B 的 `slot_budget` 每槽 ∈[1,T_dn]；B 的 `Σ == C_dn − unused`；`end_layer` 只对 A 调后 `layers` 不双计 |
| P13 | **波次对齐** | 合法区间内有 q 倍数时结果∈[lo,hi] 且是 q 倍数，并且在四舍五入意义下离 c 最近；区间内无倍数时结果=clamp(c)；c 在 [lo,hi] 外先 clamp；q=0/负 返回 c；pin/Performance 路径不调用对齐（测试确保 runner 分支不调用） |
| P14 | **模式** | Off/Performance → `policy_credit==full`；Balanced/Energy → `min(cap,full)` 并夹在 [n,full]；override>0 覆盖 policy 并被 clamp；override 残留会被测试捕获（runner 每层清零） |
| P15 | **失效安全** | `n_slots<=0`、`slot_expert==nullptr`、`tiles<=0`、expert id 越界、`n_experts` 不匹配等均返回空 Allocation，不越界写 |

[已落盘] `tests/test_ges_core.cpp` 已覆盖其中大部分：`scheduler_performance_full`（8 槽满 512）、`scheduler_balanced_pool`（224 → 每槽 28；小模型 2 槽满 128）、`scheduler_conservation`（override 0/5/6/7/12/40/80/100000 扫描）、`scheduler_demand_proportional`（5:3 需求，override 64）、`scheduler_priority_and_aging`（priority 4:1，override 4 → 1 与 3，验证 aging）、`scheduler_min_floor`（override 1 → 每槽 1）、`scheduler_reclaim_stats`（16→8）、`scheduler_invalid_inputs`；`controller_bounds_invalid`、`controller_converges`、`controller_energy_direction`、`stats_json`。**尚缺**：P12 两套预算、P13 wave_align、显式 cap/unused 的独立断言（部分包含在 conservation 里）、end_layer 单次约束——要在 P0/P1 补。当前测试运行方式与结果见 §11.1。

---

## 7. 三模式语义与 A/B/C/D 配置映射

### 7.1 模式语义（requested 与 effective）

| | Off | Performance | Balanced | Energy |
|---|---|---|---|---|
| 总信用来源 | 无 | `C_gu = n_slots×T_gu`（满），`C_dn = n_slots×T_dn` | 初值 `policy_credit`（默认 224）；非 pin 时每次应用前 wave-align（[目标]） | 同 Balanced；控制器 metric 用 J/layer |
| 控制器 | 不启用 | 不启用 | `ges_feedback=true` 时启用，ms/layer | `ges_feedback=true` 且 NVML 可用时启用，J/layer；否则退化 Balanced |
| NVML | 不打开 | 可选（`ges_energy=true` 时采样用于报告，不影响预算） | 可选（`ges_energy=true` 采样用于报告/诊断，不参与控制） | 必须；`ges_energy=false` 也视为不可用 → Balanced |
| `ges_credit>0` | 无效（不启用 GES） | 忽略（仍满预算） | 钉死 C（不做 wave-align、不 observe） | 同 Balanced（钉死；不 observe）；NVML 若开启仍可采样报告 |
| `ges_feedback=false` | — | — | 静态 policy 或 pin；无事件/无 observe | 静态 policy 或 pin；无反馈（即使 NVML 可用）；`effective` 仍报 energy 但属“energy-static” |
| 内核 | 旧 `moe_gateup_silu` + 旧 down（det 时 `k_modeown_det_`） | GES gate（满预算）；down：非 det → GES 满预算，det → `k_modeown_det_`（[目标]） | GES gate（预算 A）；down：非 det → GES（预算 B），det → `k_modeown_det_`（[目标]） | 同 Balanced |
| 计时/同步 | 无 | 默认不记 event；仅当需要报告层时耗时或 `ges_energy=true` 时按需记录（[目标]；WIP 无条件记并同步） | 需要反馈时：控制器需要 ms → 用 event；静态 `ges_feedback=false`：不需要事件/同步（[目标]） | 需要 event + NVML 采样；MVP 层尾同步（见 §10.4） |
| 报 `effective_mode` | —（若 requested=off 且报告路径空） | performance | balanced | energy；若 NVML 失败/`ges_energy=false`：**balanced** + fallback 原因 |

说明：

- **Performance 不是“关闭 GES”**：它使用 GES 内核的满预算形态（`budget==tiles`，循环只走一次），用于与基线逐位对照并验证内核变体不改变算术；Off 才是不走 GES。
- **Balanced 静态**（`ges_feedback=false`）就是需求里的 “GES Static Allocation”：C 固定为 policy（或 `ges_credit`）；**应该不产生任何反馈计时开销**，这是 A/B 的公平要求（WIP 对所有 GES 层都 event+sync，导致 B 也背计时开销，需在目标中按需启用）。
- **Energy 与 Balanced 的控制器结构完全相同**，唯一区别是 `observe(metric)` 的输入：Balanced 传 `layer_ms`，Energy 传 `J = power_w × layer_ms`（单位毫秒/焦耳；controller 只看“越小越好”）。控制器不知道也不关心 metric 种类；hysteresis 是相对变化。
- 退化/回退必须体现在日志与报告中；**不得**在 `requested_mode=energy` 时报告 `mode=energy` 却不说明 NVML 没用上（ref）。WIP 当前正是“silent 用 ms 但报告 energy”，要修。
- `ges_energy=true` 在 Balanced/Performance 下只做采样与报告，不改变预算决策；在 Off 下不应打开 NVML（否则会引入需求禁止的“无实测收益的新 GPU/系统工作”）。WIP 的 `ges_init` 在 Off 早退，满足。
- **`deterministic` 与模式的交互**（[目标]，lead m00201）：`deterministic_mode()==true` 时 down 必须走 `k_modeown_det_`（原子加改为确定性归约），因此 down **不能**有 per-slot 预算。gate/up 没有跨 CTA 归约，每行只写一次 → 可以（也应该）在 det 下继续用 GES 的预算；此时 C 只作用于 gate/up，C_dn 不适用。WIP 当前一看到 det 就整层禁用 GES，这与目标不符；P0 要改为 “gate GES + down det”。`deterministic` 默认 `auto` 等价 on（`deterministic_mode()` 对除 `0/off/false/no/none` 之外的字符串都返回 true），所以**默认配置下 WIP 的 GES 永不激活**。
- 激活前提（所有模式）：`ges_mode≠off`、进入 host-routed 融合 decode `can_fuse` 分支、`n_tokens==1`、`gpu_n==ne`、`!layer_graph_mode_`、`L.q_experts` 非空、`all_idx` 非空、type 为支持的量化、`nact>0`、tiles>0、`nact≤slots_per_launch`、kernel handle 非空、`schedule()` 返回合法 Allocation；det 模式另见上。任一不满足→该层不动，继续用既有路径，日志/报告记录原因（[目标]：启动汇总 + 首层 reason）。

### 7.2 需求四配置 A/B/C/D 的映射

**A — Existing Baseline**

```powershell
$env:ENGINE_NO_DEV_ROUTE = "1"        # 必须在同一 host-routed 路径下与 B/C/D 比较
$env:ENGINE_DETERMINISTIC = "off"     # 固定非确定性内核；det 正确性另测（见 §11）
$env:ENGINE_NO_GRAPH = "1"
engine.exe run <model> --ids 1,2,3 --n 32 --no-graph --deterministic=off --ges-mode=off
```

（若只测绝对默认，A 也可以完全不加 `--deterministic=off`，但这样它与 B/C/D 的 down 内核不同、不可比；benchmark 的 A 必须是同路径同 determinant 设置下的 off。默认路径是 device-route 时 `can_fuse=false`，A 仍是有效的“默认基线”，但它不是 B/C/D 的对照；要在报告里分“A_default”与“A_host_baseline”。）

**B — GES Static Allocation**

```powershell
$env:ENGINE_NO_DEV_ROUTE = "1"; $env:ENGINE_DETERMINISTIC = "off"; $env:ENGINE_NO_GRAPH = "1"
engine.exe run <model> --ids 1,2,3 --n 32 --no-graph --deterministic=off `
  --ges-mode=balanced --ges-feedback=false --ges-energy=false --ges-report=out\B.json
```

`C_gu = min(224, T_gu×n_slots)`（Balanced 的静态 policy；非 pin 的 Balanced 也会过 `wave_align_credit`，224 已是 28×8 的倍数所以结果不变）。`--ges-credit=N` 可替换成钉死值（属于“Static Allocation”参数扫描，不是另一个 A–D 类别）。此配置**不应**有 event/sync/NVML 开销（目标；WIP 仍有）。

**C — GES Dynamic Allocation**

```powershell
engine.exe run <model> ... --deterministic=off --no-graph `
  --ges-mode=balanced --ges-feedback=true --ges-energy=false --ges-report=out\C.json
```

控制器用每 MoE 层 `ms/layer` 反馈；初值 224；wave-align（目标）；无 NVML（`--ges-energy=false` 关闭采样，减少 D 之外的变量）。

**D — GES Dynamic Allocation with Energy Feedback**

```powershell
$env:GES_NVML_DLL = "C:\Windows\System32\nvml.dll"   # 可选，显式指定
engine.exe run <model> ... --deterministic=off --no-graph `
  --ges-mode=energy --ges-feedback=true --ges-energy=true --ges-report=out\D.json
```

控制器用每层 `J ≈ P × layer_ms`；NVML 缺失→effective balanced + fallback。`ges_report` 写入 D 的 JSON（含 energy 快照）。

共同约束：A/B/C/D 同模型、同量化文件、同 prompt token ids、同 `--n`、同 ctx/线程/GPU、同驱动/功耗墙/温度环境、同 `dev_route` 与 `deterministic` 与 `no-graph` 设置；预热后再计；**先验证 A/B/C 的 token 输出一致**（det on 时应逐位，见 §11），再看性能。A 的 `--ges-mode=off` 是必须的；`--ges-report` 对 A 无输出文件（`ges_layers_==0`），属预期。

---

## 8. Feedback Controller

### 8.1 输入、输出与状态

- **输入**：一个标量 `metric > 0`，越小越好。runner 喂：
  - Balanced：`layer_ms = gate_up_ms + down_ms`（只含该层 GES 的 MoE 两段 kernel，event 计时；不含 attention/残差/路由）。
  - Energy：`layer_ms × power_w`（WIP：层尾采样功率；§8.4 讨论边界）；单位 J。
- **输出**：`total()`（gate/up 总信用期望值，整数）；runner 负责 clamp 到 `[n_slots×wave?]`、wave-align（Balanced 非 pin）、派生 C_dn、每槽位展开（Scheduler）。
- **状态**（[已落盘] 实现是隐式的，无 enum）：`total, lo, hi, dir∈{−1,0,+1}, ema, probe_ema, has_probe, warmup_left, cooldown_left, stale, adjustments, active`。`begin(lo,hi,initial)` 重置除配置外的所有状态；`configure()` 仅存配置。
- 控制器**不**知道 Mode、NVML、波次、n_slots 的语义；`begin()` 的 lo/hi 由 runner 给（lo=n_slots，hi=n_slots×T_gu）。它也不做 per-expert 分配——那是 Scheduler 的事。**两层反馈不要混用**。

### 8.2 状态机（把隐式计数写成显式状态便于实现/测试）

| 状态 | 进入条件 | 行为 | 退出 |
|---|---|---|---|
| `Disabled` | 构造后未 `begin`，或 `lo>hi`/非法 | `observe()` 直接返回 `total()`；不算样本 | `begin(lo,hi,init)` → `Warmup`（warmup>0）或 `Probe`（试方向） |
| `Warmup` | `begin` 时 `warmup=cfg.warmup>0` | 每个合法样本更新 EMA，计数减 1；不调步 | 计数到 0 → `Probe` |
| `Probe` | 已见第一段 EMA，尚未做第一次调整 | 首次 `step()`：`dir=0` 时 `dir = (total<hi ? +1 : −1)`；应用步长；记录 `probe_ema=ema`、`has_probe=true`、`cooldown=cfg.cooldown`、`stale=0`、`adjustments++`；方向不变 | `Cooldown` |
| `Cooldown` | 刚调整过 | 每个合法样本更新 EMA；`cooldown_left` 递减；不调步 | 计数到 0 → `Evaluate` |
| `Evaluate` | 冷却结束，有 probe 基准 | `improvement=(probe_ema − ema)/probe_ema`（正 = 指标下降 = 变好） | 见下 |
| `Step-Hold` | `|improvement| ≤ hysteresis` | `stale++`；若 `stale ≥ max(1,patience)` 则按当前 `dir` 再走一步（强制继续探），否则保持并留在本状态；每次 Evaluate 之后下一个合法样本仍评估（`cooldown` 为 0 时） | 见下 |
| `Reversed` | `improvement < −hysteresis`（越过阈值变差） | `dir = −dir`，按新方向走一步 | `Cooldown` |

说明：`step()` 的顺序（[已落盘]）：`next = lround(total*(1+dir*stepd))`；`stepd = cfg.step>0 ? cfg.step : 0.125`；若 `next==total` 则 `next += dir`；clamp 到 `[lo,hi]`；若 `total>=hi && dir>0` 则 `dir=−1`，若 `total<=lo && dir<0` 则 `dir=+1`（在边界翻转）；`probe_ema=ema; has_probe=true; cooldown=cfg.cooldown; stale=0; adjustments++`。所以到达上界/下界后**要等下一次 Evaluate** 才真正反向（中间有一次边界步进）；这是轻微的无用调整，可接受，但在测试里要按此精确断言，别假设“到界即反向”。

实际实现中，第一次 `observe()` 到“已过 warmup 且 `!has_probe`”就执行 `Probe` 的首次 `step()`，并不是一个单独返回的“采样”；上表是等价的状态语义。`stale` 只在“有 probe 且通过冷却/预热”的合法样本上递增；`observe()` 的非法样本（非有限、≤0）不推进任何计数。

### 8.3 EMA、步长、冷却、滞回、上下探

- **EMA**：`α = (0<cfg.ema_alpha≤1) ? cfg.ema_alpha : 0.25`；首样本 `ema=metric`，之后 `ema=(1−α)×ema+α×metric`。EMA **跨 probe 不重置**；`probe_ema` 只是“本次调整刚结束时 EMA 的快照”。
- **步长**：默认 `step=0.125` → 每次乘 0.875（下探）或 1.125（上探），四舍五入到整数；因为至少改 1，`total` 在 `[lo,hi]` 内严格单调移动（除非被 clamp 在界上）。8 槽 224 下：224→252→283…（Balanced 再 wave-align 到 252→252、283→280 等）；下探 224→196→172→151→132→116→102→89→78→68→60→53→46→40→35→31→28（wave-align 后）。
- **冷却**：默认 `cooldown=8` 个合法观测/调整；保证一次变化后有足够样本反映到 EMA。
- **预热**：默认 `warmup=4` 个合法观测先建立 EMA（对层间噪声/首层冷启动不敏感）。
- **滞回**：默认 `hysteresis=0.02`（相对）。`improvement > 0.02` → 同向继续走；`< −0.02` → 先反向再走；否则视为无信号，走 `patience`。
- **耐心/上下探**：默认 `patience=6` 个“无显著信号”的评估周期后强制按当前方向再走一步，避免卡死。`dir` 初值：`total<hi` 时 +1（上探更大预算），否则 −1（向下探）；方向在每次 `step()` 时按边界翻转。因此控制器会在区间内来回扫，不是单向下降。
- **观测样本**：只把“本次 GES 层真正执行且已取得有效 metric”的层喂入；跳过/回退/无 event 的层不算样本（runner 的样本计数与 controller 的入参次数一致）。WIP 里检测 `ges_credit_cfg_<=0 && ges_feedback_ && mode!=Performance` 才 observe；Energy 下 `power_w>0` 才用 J，否则用 layer_ms（silent 退化，P0 要改成 fallback 记录）。

### 8.4 能量反馈的语义边界与确定性

- `J/layer ≈ P × Δt_layer`：`P` 来自 `nvmlDeviceGetPowerUsage`（mW→W，整卡板功率，含其它进程/显存/CPU-GPU 接口），`Δt` 来自 CUDA event elapsed（ms→s）。**这是“板卡功率点的乘积”，不是对该层真实能耗的积分**；NVML 采样周期、层间空闲、时钟波动都会误差。报告里必须把它标为 estimated，不写成实测功耗积分。
- 采样点（WIP）：在 `ev2.synchronize()` 之后、下一层 launch 之前取一次 `sample()`（若 `ges_energy_ && nvml_ok`）；用当时的 `power_w` 乘本层 `layer_ms`。它错过层的上升瞬态，且把尾段功率当成整层平均；温度/风扇/其它负载变化会让该值漂移。
- 可选的校正：层前/层后各采一次（仍不能精确积分，但可取均值）；若 `has_total_energy`（`nvmlDeviceGetTotalEnergyConsumption`）可用，用“层前/层后累计能量差”替代 `P×t`，但需要设备支持且在层边界读取（又需要同步/或由延迟 drain 读，窗口会混入后续工作）。**这是后续工作，不在 MVP 保证内**；MVP 用 `P×t` 并明确标注。
- NVML 采样是 host API 调用（数十 µs 量级，取决于驱动），放在每 GES 层会加 host 时间；只在 `energy` 模式或 `ges_energy=true` 时开启。采样失败（`sample().ok==false`）计数并连续失败后降级；不能因采样失败而改变已提交的内核预算。
- 确定性提醒：Energy 模式的 metric 依赖实时功率/温度 → **同一个 prompt 两次运行可能走不同的 C 序列与不同 token**；这是与 GES 反馈共生的。要做可复现的正确性对照，用 Off/Performance/Balanced-static 或 `ges_credit` pin，不要用 Energy/Dynamic 当 bitwise 基准。

### 8.5 失败、回退与告警

| 情形 | 行为（[目标]，P0） | 记录 |
|---|---|---|
| NVML 库缺失 / `LoadLibrary` 失败 / `nvmlInit` 失败 | Energy 请求 → `effective_mode=balanced`；控制输入改用 ms/layer（如果 feedback 仍启用）；不崩、不阻塞 GES | warning：`[ges] NVML unavailable (<error>) - energy feedback falls back to balanced (layer time)`；报告中 `requested_mode=energy, effective_mode=balanced, fallback="nvml_unavailable: ..."` |
| `ges_energy=false` 且 mode=energy | 同 NVML 不可用（视为无能量观测）；effective balanced | 同上，原因 `energy_monitor_disabled` |
| NVML 打开成功、后续 `sample()` 连续失败（建议阈值 N=3，可配置常量而非新键） | 第一次失败打 warn，清除 power；达到阈值后同“不可用”回退；控制器保留当前 total、不 reset（避免瞬移） | 报告 `nvml_errors`/`fallback` |
| metric 非有限/≤0 | `observe()` 忽略（返回当前 total）；runner 不要把它计入控制样本 | 日志限频；unit test |
| `lo>hi` / 非法 bounds | `begin` 夹紧：`lo=max(1,lo), hi=max(lo,hi)`；若 `hi<lo` 不会发生（被抬到 lo）；`active()` 反映 `lo>0 && hi>=lo`。runner 自身先保证 `lo≤hi` | 初始化日志 |
| `schedule()` 返回空/尺寸不符/无有效预算 | **该层整体不走 GES**（gate 与 down 都用原路径；不能 gate 用 GES、down 用旧 or vice versa 造成不完整/错误输出），清掉本层 pending；不 observe、不 end_layer；记录一次限频 warn | `[ges] schedule() returned no allocation - GES skipped` + 失败原因 |
| GES kernel handle 为空 / NVRTC 编译失败 | 启动初始化时 `ges_mode` 置 Off（或“GES disabled”）；所有层走原路径；已有旧内核不受影响 | `[ges] disabled: kernel unavailable: <name>` + 报告（若有） |
| 未知 `ges_mode` 字符串 | 视为 off + 明确报错 | `[ges] unknown mode '<x>' - GES disabled` |
| 报告路径不可写 | `open` 失败→日志警告，不崩；数据仍在 stderr 摘要 | `[ges] cannot write report '<path>': <err>` |
| 预算数组上传失败（CUDA error） | 不启动 GES 内核；同步错误上报（现有 CUDA 检查路径）；该层回退原路径或终止——与现有 runner 的错误处理一致，**不能**用旧 budget 继续跑 | 由现有 CUDA error 处理记录 |
| CUDA Graph 捕获中调用 GES | 结构上禁止（`can_fuse` 要求 `!layer_graph_mode_`）；若未来绕过，`ges_init`/event 创建/同步都是非法操作，必须在代码里显式 `if (cuda::capturing_active())` 拒绝并警告 | 不期望出现；单测/负向覆盖 |

回退的状态连续性：NVML 失效发生在第 k 层后，控制器继续以 ms 为 metric（`effective=balanced`），`total` 保持不变到下次 observe，**不**重新 `begin()`；`lo/hi` 不变。`adjustments` 继续增加（ms 反馈的调整也计入）。报告 `fallback` 是 sticky（一旦回退，保持到进程结束）；`requested_mode` 保留 energy。

### 8.6 观测项清单（需求 PART 3.8 对照）

| 观测项 | 本 MVP 能否得到 | 来源/说明 |
|---|---|---|
| workload 大小（tokens、slots、专家数、tiles） | 能 | runner 的 `n_tokens/nact/ne`；每层 |
| 层耗时 | 能（GES 两段） | CUDA event elapsed；不含 attention/路由；WIP 每次同步读 |
| gate/up、down 分量耗时 | 能 | 两个 event 区间（ev_start→ev_gu；ev_gu→ev_dn） |
| 队列等待 / outstanding CTA | 否 | 无 CUDA profiler/硬件计数器接口；报告 N/A |
| 显存带宽 | 否（不直接） | NVML 封装无带宽口；只能用估算 `bytes/time` 作粗指标并标 estimated |
| 带宽（host↔device） | 否 | 无计数器；H2D 字节数可记账但非实测带宽 |
| GPU 功率、温度、SM 利用率、显存利用率、显存占用 | 能 | NVML（若可用）；Energy/`ges_energy=true` 时采样 |
| Tensor Core 利用率 | 否 | 本设计不承诺；NVML 该封装未读取 TC 指标 → N/A |
| 每 token 能量/J、tokens/J | **GES 层级不能单独得到** | runner 侧仅有 GES 层窗口的 `P×t`；端到端 J/token 由 bench 工具用独立功率采样 × decode 墙钟时间计算，并报告采样窗口；报告里的 `energy` 对象只是 GES 窗口采样 |
| 频率 | 否 | NVML 封装未读 clock；不控制时钟 |
| 专家级时间/counters | 仅估算 | 无 per-expert kernel，`Profiler` 的 ms 是按信用比例分摊；`calls/tokens/flops/bytes/budget` 为记账值 |
| 调度本身耗时 | 可加但当前无 | `schedule()` + 上传 + event 的 host 开销可由 bench 的对照/埋点估计；报告不伪装成实测 |

---

## 9. 配置键、CLI、日志与 JSON 报告

### 9.1 配置键（[WIP，已落盘] `src/config.cpp:209-235`）

| 键 | 环境变量 | CLI | 类型 / 默认 | 说明 |
|---|---|---|---|---|
| `ges_mode` | `GES_MODE` | `--ges-mode=<v>` | String / `off` | `off`（默认；基线逐位）\| `performance`（满预算，控制器关）\| `balanced`（ms 反馈；`ges_energy` 仅采样不控制）\| `energy`（J 反馈；NVML 不可用→balanced）。大小写不敏感？`parse_mode` 本身做 lower；runner 传原串。未知→off+日志。 |
| `ges_credit` | `GES_CREDIT` | `--ges-credit=<n>` | Int，0..1048576 / `0` | >0：钉死 gate/up 每层总 C（每槽保底 1、上限满预算；down 由 C×T_dn/T_gu 派生）；关闭反馈；不 wave-align。0=策略/反馈。范围外的 CLI 值被现有 Int 配置解析拒绝/夹紧（沿用 Config 语义）。 |
| `ges_feedback` | `GES_FEEDBACK` | `--ges-feedback=<bool>` | Bool / `true` | 仅 Balanced/Energy 有效；false=静态 policy（或无 pin 的固定值），控制器不 observe；用于区分 B/C。 |
| `ges_energy` | `GES_ENERGY` | `--ges-energy=<bool>` | Bool / `true` | 是否启用 NVML 功率/能量采样（Energy 反馈与报告）。NVML 不可用不会使 GES 失效，只使 Energy 退化并报 N/A。Off 模式不打开。 |
| `ges_report` | `GES_REPORT` | `--ges-report=<path>` | String / `""` | JSON 报告路径；空=不写文件（摘要仍写 stderr）。WIP：仅 `ges_layers_>0` 时写。目标：加 schema/warnings/coverage 等。 |

配置优先级/解析完全复用 `config.cpp` 的现有机制（默认 < config 文件 < 环境变量 < CLI；以 `--print-config` 输出的最终值为准；`--print-config` 会显示这 5 个键及其默认值）。`deterministic` 的 CLI 是 **`--deterministic=off`** 形式（该键 `cli_takes_value=false`，`--deterministic off` 不会把 `off` 当值），环境变量 `ENGINE_DETERMINISTIC=off` 也可。`dev_route` 的 env 是**反向**的：`ENGINE_NO_DEV_ROUTE=1`（或 `--dev-route=false`）关闭 device-route；不要用 `ENGINE_DEV_ROUTE=0` 来关闭它。`no_graph` 的 env 是 `ENGINE_NO_GRAPH=1`。

> 配置帮助文本（`ges_mode`/`ges_energy`/`ges_report` 的说明）目前承诺了 “profiler top experts、J/token、per-layer budget trace、`ENGINE_DBG_GES=1`”，这些**在 WIP 报告代码中不存在**。P0 必须二选一：实现它们，或把帮助文本缩回已实现的字段。文档不能既引用帮助文本又声称这些字段已可用。

### 9.2 CLI 与调用

- `engine.exe run <model> --ids <comma-ids> [--n N] [--ctx C] ...`：GES 对 `run` 的 **decode 阶段**有效；prefill 阶段 `n_tokens>1` 不走。`--n` 含 prompt 的 token 总数（`n_gen=--n−prompt_len`；`--n` 小于 prompt 长度时可能不生成；decode 时间只在 `n_gen>1` 时由 main 打印）。benchmark 时选 `--n` 足够大（如 prompt 8 + 生成 32 → `--n 40` 视 CLI 语义；以实际 `prompt :`/`gen :` 输出核对）。
- `engine.exe serve <model> ...`：请求内的 decode 走同一 `run_moe`，理论上受 GES 影响；**报告在 DenseRunner shutdown 写**，serve 的优雅停机是否必然触发 WIP 未验证；benchmark MVP 只用 `run`。serve 下 GES 状态跨请求持续（ages/controller/统计不 reset）。
- `--print-config`：启动前检查 5 键、`dev_route`、`deterministic`、`no_graph` 的实际生效值。建议 bench 把它一并存档。
- 无新增子命令/无新 exe；GES 不引入新构建目标（源码加入现有 `engine` 构建：`ges.cpp`、`ges_energy.cpp`、kernel 字符串已在 `kernels.h`；若构建脚本未列 `src/ges.cpp`/`ges_energy.cpp`，需按现有源文件清单模式加入——这是构建集成的待确认项，本次未改构建文件）。

### 9.3 日志格式（当前 WIP 快照，均为 stderr；目标再补充）

| 事件 | 当前/目标格式 |
|---|---|
| 初始化 | `[ges] mode=%s sm=%d cta_capacity=%lld credit=%d feedback=%d energy=%d report=%s`（WIP `ges_init` 1688-1726；未知模式/缺 kernel 的提前返回可能没有这行/有 disabled 行） |
| 确定性 | WIP：`[ges] deterministic=on selects the det down kernel (no CTA budget) - GES stays inactive; set deterministic=off to enable it`；[目标] 改为 `[ges] deterministic=on: gate/up GES budgets enabled, down uses deterministic kernel` |
| NVML | WIP：`[ges] NVML unavailable (%s) - energy sampling off`；[目标] 加 `energy feedback falls back to balanced (layer time)` 与 warning 存储 |
| 层摘要 | `[ges] layer %d credit=%d ctas=%d gu=%.3fms dn=%.3fms total=%.3fms power=%.1fW`；WIP 仅前 3 层及每 50 层打印；[目标] 可加 `C_dn`、`ctas_dn`、`effective`、失败/回退标记；避免每层刷屏 |
| 调度失败/回退 | `[ges] schedule() returned no allocation - GES skipped`；[目标] 补 reason/次数，同一类只打一次或限频 |
| 报告写入 | `[ges] report %s: layers=%lld avg_layer=%.3fms <json>`（WIP 1729-1752 在写文件后用 `fprintf(stderr, ...)` 打整行 JSON；大 JSON 不应默认打印全文，P1 改为摘要 + 文件） |
| 不支持/被跳过 | [目标] `[ges] requested=energy effective=balanced fallback=nvml_unavailable`；`[ges] skip: device-route (all_idx empty)`、`[ges] skip: deterministic-down(WIP)`、`[ges] skip: graph mode`、`[ges] skip: gpu_n<ne`、`[ges] skip: n_tokens>1` 等（首层一次，不让用户以为已生效） |

日志限频规则：启动/状态变化/回退总是打印一次；逐层信息仅前 3 层 + 每 50 层；循环外做字符串格式化；不在每条专家循环里打日志。`ENGINE_DBG_GES` 若要在 P1 实现，必须真的接上逐层 trace，否则从帮助文本删除。

### 9.4 JSON 报告格式

**当前 WIP（[已落盘]，`runner.cpp:1729-1752`）** 是单行 JSON，字段如下（`scheduler`/`controller` 直接来自 `scheduler_stats_json`/`controller_stats_json`）：

```json
{"mode":"balanced","layers":3,"slots":24,"ctas_issued":672,"ctas_credit":672,"ms":1.234,
 "gate_up_ms":0.700,"down_ms":0.534,"last_credit":224,"last_power_w":0.0,
 "scheduler":{"layers":3,"slots":24,"ctas":672,"credits":672,"unused":0,"clamped_layers":0,
              "reclaimed":0,"avg_slot_budget":28.000,"mode":"balanced"},
 "controller":{"total":224,"lo":8,"hi":512,"direction":0,"ema":0.0000,"adjustments":0},
 "energy":{"available":false,"sample_count":0,"energy_j":0,"avg_power_w":0,"peak_power_w":0,
           "last_power_w":0,"duration_s":0}}
```

（上面的数字只是结构与量级示意，不是实测结果；WIP 的 `ctas_credit` 仅 gate、`ctas_issued` 为 gate+down，两套预算改造后要拆字段。）

**目标 schema（[目标]，P1，向后兼容超集；建议 `schema:1`）**：

```json
{
  "schema": 1,
  "timestamp": "2026-12-18T19:40:00+08:00",
  "requested_mode": "energy",
  "effective_mode": "balanced",
  "fallback": {"active": true, "reason": "nvml_unavailable", "detail": "<error>", "layer": 7},
  "config": {"ges_mode": "energy", "ges_credit": 0, "ges_feedback": true, "ges_energy": true,
             "ges_report": "out\\D.json", "deterministic": "off", "dev_route": false, "no_graph": true},
  "coverage": {"ges_layers": 38, "layers_before_first": 1, "total_moe_layers_seen": 80,
               "gpu_resident_layers": 80, "skipped": {"device_route":0, "gpu_partial":0, "graph":0,
               "deterministic_down":0, "schedule_failed":0}},
  "workload": {"hidden": 2048, "expert_inter": 512, "n_experts": 256, "n_slots": 8,
               "tiles_gate_up": 64, "tiles_down": 256, "quant_bits_est": 4},
  "credits": {"gate_up": {"issued": 896, "used": 8512, "unused": 0, "avg_used": 224.0},
              "down": {"issued": 3584, "used": 34048, "unused": 0, "avg_used": 896.0}},
  "ctas": {"gate_up_issued": 8512, "down_issued": 34048, "total_issued": 42560},
  "timing_ms": {"total": 46.7, "gate_up": 26.5, "down": 20.2, "avg_gate_up": 0.697,
                "avg_down": 0.532, "avg_total": 1.228, "sample_count": 38},
  "last_credit": 224,
  "controller": {"total": 224, "lo": 8, "hi": 512, "direction": 0, "ema": 0.0,
                 "adjustments": 0, "observations": 0, "aligned_total": 224},
  "scheduler": {"layers": 38, "slots": 304, "ctas": 8512, "credits": 8512, "unused": 0,
                "clamped_layers": 0, "reclaimed": 0, "avg_slot_budget": 28.0, "mode": "balanced",
                "scope": "gate_up"},
  "energy": {"available": true, "sample_count": 38, "energy_j": 12.3, "avg_power_w": 112.4,
             "peak_power_w": 160.0, "last_power_w": 108.0, "duration_s": 0.110},
  "profiler": {"top": [{"expert": 37, "calls": 4, "tokens": 4, "flops": 25165824, "bytes": 6365184,
                         "budget_ctas": 112, "time_ms": 0.49, "last_tokens": 1, "last_budget": 28}]},
  "warnings": ["NVML unavailable ...", "..."],
  "layers": [{"layer": 3, "n_slots": 8, "credit_gate": 224, "credit_down": 896,
              "ctas_gate": 224, "ctas_down": 896, "gu_ms": 0.70, "dn_ms": 0.53,
              "power_w": 111.2, "energy_j": 0.137, "effective_mode": "balanced"}]
}
```

（以上仍是示意，特别是 `layers` 的数值不是结果。字段是否实现要在 P1 逐项落地或从 schema 删除。）

规则：

- 所有浮点用 `%.4g` 或 `%.6f`，禁止输出 `nan`/`inf`（序列化前检查 `std::isfinite`，否则写 `null` 并记 warning）；JSON 字符串要转义路径中的反斜杠与引号；报告单行或缩进均可，但必须可被 `json.loads` 解析。
- 必须区分 `requested_mode` 与 `effective_mode`；`fallback` sticky 并有原因；没有 NVML 时 `energy.available=false`，**绝不能**把 `P×t` 的 0 当真实能耗。
- `timing_ms.total` 只累计 GES 层；必须同时给 `coverage`，否则 80 层里只覆盖 8 层时的 `avg_total` 会被误解为整模型层耗时。`profiler.top` 只列 top N（如 8）并带 `quant_bits_est=4` 声明，不声称是真实 FLOPs。
- `scheduler` 只是 gate/up 账本（`scope:"gate_up"`）；down 的 issued/unused 在 `credits.down`。
- 逐层 trace 默认不写（文件大、含每层时间）；建议 `ENGINE_DBG_GES=1` 或 `ges_trace=true`（新键需走配置流程，未在本次 5 键中）启用，最多前 N 层 + 限频；**若本期不实现，就把帮助文本里的 per-layer trace 删掉**。
- 写文件：仅 `!ges_report_.empty() && ges_layers_>0`；目录不存在/无权限时打 warning 不崩；在 `DenseRunner::shutdown` 同步写一次；serve 必须在停机路径执行（验证）。
- 报告是诊断数据，不是“性能结论”；任何对外比较应引用 bench 的 CSV/报告，而不是仅引用 GES 自己的 JSON。

---

## 10. 集成点：runner、kernels、构建

### 10.1 入口：融合 decode 分支（`can_fuse`）

`src/runner.cpp` 的 `run_moe`（约 4350 行起）里，`can_fuse` 的快照（4434-4435）：

```cpp
bool fused_env = !no_moe_fused_;
bool can_fuse = fused_env && !layer_graph_mode_ && n_tokens == 1 && gpu_n == ne
                && !L.q_experts.empty() && !all_idx.empty();
if (can_fuse) { ... }
```

GES 只放在这个分支内，且是它的**子集条件**（比 can_fuse 更严格），不改 `can_fuse` 本身（改了会影响基线/device-route）。

**进入分支后**：

1. 依次检查 type map（Q4_K=0, Q5_K=1, Q6_K=2, Q8_0=3, Q5_1=4）和 `type_g/type_u/type_d`；任一不在 map 里 → 该层不能 GES（继续原有 `if` 链/fallback）。
2. `nact = all_idx.size()`；`ne = L.n_expert`（该层专家总数，不是 topk）。
3. 构造 `slot_expert[]`（§10.2）。
4. 若 `ges_mode_ == Off`（且已解析）→ 直接走原路径。**不要让 Off 走到任何分配/上传/内核选择逻辑。**
5. 若 `ges_mode_ != Off`：按 §10.3 计算两套预算并选择内核；若任何条件不满足 → 走原路径。
6. 原本的 fused gate/up 与 down launch 必须仍然存在：只是 GES 有效时用 GES 的 launch 替换对应那一对（或 det 下的 down 用原 det launch）。**保持 chunk 循环语义**；WIP 已保证 `nact <= slots_per_launch` 时只有一个 chunk。改成两套预算后仍要求这个条件，否则用原路径并记 skip（后续多 chunk 预算是 P2）。

**与 `dev_route` 的关键关系（最易踩的坑）**：[已落盘] `dev_route` 默认 `"true"`（`config.cpp:202`，`--print-config` 已核实）；`run_moe` 里 `use_dev` 为真时走 device-route 会**不构建 `all_idx`（host 路由向量）**，`can_fuse` 因 `all_idx.empty()` 为 false，GES 分支根本不进入，也不会有 `ges_init` 日志/报告。当前 audit 文本里的 “host routing default / device-route opt-in” 与实际配置不符（或已过时）。因此：

- GPU 常驻层要跑 GES，必须让该层走 host 路由：`ENGINE_NO_DEV_ROUTE=1`（或 `--dev-route=false`，或配置 `dev_route=false`），或布局含 Q5_1（源码 `dev_route_default_` 对 Q5_1 自动置 false）。
- host 路由会恢复每层 router logits 的 D2H + host sync，基线（A_host）本身比 device-route 慢；所以 GES 的“相对于默认 engine 的收益”需要先抵消这条路径差——**不要**拿 device-route 基线（A_default）直接与 B/C/D 比。Benchmark 必须固定同一路由。
- 在 bench 之前跑 `engine.exe --print-config` 并存档；在日志里确认 `[ges] mode=…` 出现；如果一条 `[ges] layer` 都没有，说明没进 GES（不是“省电了”）。

### 10.2 slot 顺序与工作负载构造（必须按 `exp_off`）

host 路由的输出（`all_idx` 是 **token 索引**，`all_w` 是权重，`exp_off` 是专家偏移）形如：

```
all_idx = [ tokenA, tokenB,  tokenC,  tokenD, ... ]   // 每个元素是 token 下标，不是 expert id
all_w   = [ wA,     wB,      wC,      wD, ... ]
exp_off = [0, 0, 2, 3, 3, ..., nact]                  // 长度 ne+1；exp_off[e]..exp_off[e+1) 是专家 e 的槽位区间
           ↑ 例：专家 2 有 2 个槽位（tokenA、tokenB），专家 3 有 1 个（tokenC）
```

（真实排列取决于 top-k 路由；上表只是解释布局。单 token 时每个专家至多 1 个槽位，nact = topk。）

```cpp
std::vector<int> slot_expert(nact);
for (int e = 0; e < ne; ++e) {
  if (exp_off[e] < 0 || exp_off[e+1] > nact || exp_off[e+1] < exp_off[e]) { /* 数据不变量检查，skip GES */ }
  for (int s = exp_off[e]; s < exp_off[e+1]; ++s) slot_expert[s] = e;
}
```

`LayerWorkload` 的 `slot_expert` 指这个数组，**绝不能**传 `all_idx.data()`（token 索引会被当成 expert id：可能越界；即使不越界也会把“同 token 的不同专家”错当同一个专家，aging/demand 全错）。`all_idx` 只用于内核的 `idx[slot]`（读 `x[token*hidden]`、写 `xout[token*hidden]`）。`exp_off` 也是把 slot 归到专家的唯一依据；不要在 GES 侧重算路由/top-k。

```cpp
ges::LayerWorkload wl{};
wl.layer = layer; wl.n_experts = ne; wl.n_slots = nact;
wl.slot_expert = slot_expert.data();
wl.expert_priority = nullptr;               // MVP 不接优先级
wl.hidden = hidden_; wl.inter = expert_inter_; wl.quant_bits = 4;
wl.tiles = tiles_gu;                        // A
// ...
wl.tiles = tiles_dn;                        // B（同一 slot_expert、same n_slots）
```

其中 `n_experts = ne`；每专家需求 `demand[e] = exp_off[e+1] − exp_off[e]`（n=1 时每个专家 0/1 个槽位，`n_slots = topk`）。GES 自身不重算路由，也不把 `all_idx` 当 expert id。

### 10.3 每层的信用与两套预算（目标伪代码）

```cpp
// ---- 只在 ges_mode_ != Off 且进入 eligible 的 fused 分支时 ----
if (!ges_inited_) ges_init();               // 解析 config、取硬件、打开 NVML（按条件）、打印一次
if (!ges_possible_for_this_layer) { log_skip_once(reason); /* 走原路径 */ return/continue; }
const int n = nact, Tgu = tiles_gu, Tdn = tiles_dn;
const int lo = n, hi = n * Tgu;

// 控制器只在“会用反馈”时 begin；静态 B / pin / Performance 不建控制器状态（报告 controller=null）。
if (ges_use_feedback_ && !ges_ctrl_inited_) {
  ges::NvmlMonitor* mon = nullptr;           // Energy 时尝试 open；失败置 fallback
  int initial = ges_credit_cfg_ > 0 ? clamp(ges_credit_cfg_, lo, hi)
                                    : ges_sched_.policy_credit(n, Tgu);
  ges_ctrl_.begin(lo, hi, initial);
  ges_ctrl_inited_ = true;
  // 若 requested==Energy 且 (open 失败 || !ges_energy_) →
  //   effective_mode_ = Balanced; fallback_reason_ = ...; warning 记录一次。
}

int Cgu;
if (ges_mode_ == Performance) {
  Cgu = n * Tgu;                              // 满预算，不经控制器
} else if (ges_credit_cfg_ > 0) {
  Cgu = ges_credit_cfg_;                      // pin：原值（会被 clamp；不 wave-align）
} else if (ges_use_feedback_ && ges_feedback_) {
  Cgu = ges_ctrl_.total();
} else {
  Cgu = ges_sched_.policy_credit(n, Tgu);     // 静态 B（或 Energy+feedback=false）
}
if (ges_mode_ == Balanced && ges_credit_cfg_ <= 0) {
  Cgu = ges::wave_align_credit(Cgu, n, Tgu, hw.sm_count);   // [目标 P1] only Balanced, not pin
}
Cgu = std::clamp(Cgu, n, n * Tgu);
const bool det_down = deterministic_ && k_modeown_det_ != nullptr;
const int Cdn = det_down ? 0
                        : std::clamp((int)std::llround((double)Cgu * Tdn / Tgu), n, n * Tdn);

// A（gate/up）：总信用 Cgu 的唯一账本
ges_sched_.set_credit_override(Cgu);
ges::Allocation A = ges_sched_.schedule(wl_gu);
// B（down，仅非 det）：同一 wl，只改 tiles。
// det_down 时不要调用 B 的 schedule、不派生 Cdn、不上传 down_budget。
ges::Allocation B;
if (!det_down) {
  ges_sched_.set_credit_override(Cdn);
  B = ges_sched_.schedule(wl_dn);
}
ges_sched_.set_credit_override(0);            // 必须清掉（无论是否 det）
if (A.slot_budget.size() != n || A.total_ctas <= 0 || A.credit_total != Cgu ||
    (!det_down && (B.slot_budget.size() != n || B.total_ctas <= 0 || B.credit_total != Cdn))) {
  log_skip_once("schedule() returned invalid allocation");
  // 该层整体回退原路径；不 profiler、不 end_layer、不 observe
}
// 上传 A.slot_budget，以及（仅 !det_down）B.slot_budget
// det_down = deterministic_ && k_modeown_det_ != nullptr
//   若 deterministic_ && !k_modeown_det_：按既有 runner 行为（无法给 down 预算）——建议不启用本层 GES，记 skip
// gate: moe_gateup_silu_ges(grid=(max(A.slot_budget), n), block=256,
//                           args 含 &A.slot_budget_dev, &Tgu)
// down: if (det_down) 用原 k_modeown_det_（原 grid=((hidden+7)/8, chunk_on_nact), block=256）
//       else moe_down_scatter_ges(grid=(max(B.slot_budget), n), block=256,
//                                 args 含 &B.slot_budget_dev, &Tdn)
// events / NVML（§10.4）
// 成功发射并记录后：
ges_sched_.end_layer(wl_gu, A);               // 只对 A，一次！
// profiler: 每活跃 expert 1 条（按 A 的 budget，ms 近似分摊）
// observe: 在拿到 metric 时（§10.4）；Cdn 不喂 controller。
```

补充约束：

- **`ges_use_feedback_` 的定义**：`(ges_mode_ == Balanced || (ges_mode_ == Energy && effective_mode_ == Energy)) && ges_feedback_ && ges_credit_cfg_ <= 0`。静态 B、pin、Performance 为 false；Energy 因 NVML 不可用/`ges_energy=false` 回退为 Balanced 后仍为 true（metric 改用 layer_ms），所以控制器继续调 C。上述伪代码里 `ges_use_feedback_ && ges_feedback_` 的写法即以它为前提。
- **det_down 时的信用账本**：`det_down = deterministic_ && k_modeown_det_ != nullptr` 时 down 只能走 `k_modeown_det_`（无预算），因此不计算 C_dn、不调用 B 的 `schedule()`、不上传 `down_budget_`；Cgu 是唯一总信用，`end_layer` 只对 A。若 `deterministic_` 为真却没有 `k_modeown_det_` handle，按 kernel 不可用处理，整层 skip 回退（不要发带预算的 down）。
- `A.credit_total` 必须等于传入的 Cgu（`schedule()` 已 clamp）；如果不等（除非法/异常）就回退。`B.credit_total` 同理（仅 `!det_down`）。
- `A.total_ctas` 是**有效工作 CTA 数**（Σ 槽位预算）；实际 launch 的 CTA 槽位数是 `n_slots × max_budget`，因为 `grid.x = max(b)`，预算小于 max 的槽位用 `if (blockIdx.x >= budget[slot]) return;` 提前退出。例如 Cgu=225（8 槽）：预算 29,28×7 → 有效 225、启动槽 8×29=232，7 个 CTA 槽空转返回。报告/统计里请分开：`work_ctas (Σbudget)` 与 `launched_cta_slots (n×maxb)`；不能把后者叫“有效工作”。WIP 的 `ctas_issued` 是前者（gate+down），名字不精确。
- 需要 `nact <= slots_per_launch`（单 chunk）；det_down 时 `slots_per_launch` 在 WIP 里是 `max(topk, (moe_slots_per_launch(topk)/topk)*topk)`，若该值 < nact 则回退。GES gate 与（det）down 的 grid.y 都是 chunk（此路径 = nact）。不要在一个 layer 中一部分 chunk 用 GES、另一部分用基线。
- **只有 `schedule()` 成功且两个/一个 kernel 都准备好时才发 GES launch**；任何情况下不能发“预算数组未上传/全 0/越界”的 kernel。若 A 成功、B 之后失败的中间态：不能先发 gate；全部检查完再发。
- `set_credit_override(0)` 的清理在两次 `schedule` 之后、任何提前 `continue` 之前也要保证（用 RAII guard 或统一出口）。否则下层的 `policy_credit` 会被残留值劫持。这是最隐蔽的状态泄漏。
- `end_layer` 必须在**实际执行的 GES 层**成功后调用；被 skip 的层不调用。WIP 的逻辑是先 schedule，失败则 fallthrough（没调 end_layer）——目标保持这一点；如果 deferred 计时，end_layer 可以在发射后立即调，但 controller 的 observe 得等 metric；`ages` 的更新不依赖 metric，只依赖 A。若 profiler/报告的 ms 延迟到 drain 再填，则需要 pending 结构或把 `record` 也延后。

### 10.4 计时、同步、NVML 读取与反馈（修正后的两档方案）

**硬约束**：CUDA Graph 捕获期间不能有 host 同步、不能有 NVML 调用/首次创建 event/buffer。GES 只从 `can_fuse` 进入，而 `can_fuse` 已要求 `!layer_graph_mode_`；`layer_graph_auto_` 路径也在图模式下不进入 fused 分支。**不要**为了“多测点”把 GES 塞进图路径；`cuda::capturing_active()` 断言/保护只在防御性编程里用。

**档 A（MVP 默认，WIP 形态）：层尾同步**

```cpp
ges_ev0_.record();                    // stream 上：gate 之前
launch gate ges kernel;
ges_ev1_.record();                    // gate 之后、down 之前
launch down (ges or det);
ges_ev2_.record();                    // down 之后
ges_ev2_.synchronize();               // host 等这一步全部完成（仅当确实需要 metric）
double gu_ms = ges_ev0_.elapsed_ms(ges_ev1_);
double dn_ms = ges_ev1_.elapsed_ms(ges_ev2_);
double layer_ms = gu_ms + dn_ms;
EnergySample es; bool energy_ok = (nvml_ok_ && ges_nvml_.sample(es) && es.ok);
```

- 安全、简单；`elapsed_ms` 只在 `ev2` 完成后调用（cuda::Event 的 `elapsed_ms` 不等待，必须先 sync）。
- 代价：host 在每 GES 层等 GPU 完成，再发后面的 attention/下一层；GPU 队列会被周期性排空。**不要把带这种同步的 C/B 数字当成无开销的 GES 算法效果**；它是 Dynamic/Energy 模式的真实开销，需在报告中单列。
- **按需启用**：`ges_use_feedback_`（Balanced/Energy 且 `ges_feedback=true`）才需要 ms；Energy 需要 NVML 样本；`ges_report` 若要层耗时也需 event。**Performance 与静态 Balanced（`ges_feedback=false`）不需要 feedback metric → 不记 event、不 sync**（WIP 无条件做，P0 改成按需）。若 `ges_report` 非空，报告层耗时可以作为额外可选开销——bench 中要么关闭报告，要么各配置都开并同样计入。
- NVML 只在 `ges_energy_ && nvml_ok_ && (mode == Energy || ges_report 非空 || 诊断需要)` 时开/采样；Off 不打开。Energy 的 metric：`layer_ms/1000.0 * es.power_w`（J/layer）。
- 观测/回退：`sample()` 失败或 `power_w<=0` 不能当有效 metric（NaN/Inf/0 由 controller `observe` 丢弃）；Energy 无有效功率 → 触发 fallback 到 Balanced 语义（effective_mode=balanced，metric 改 layer_ms），见 §8.5。**不能**像 WIP 那样静默把 layer_ms 当 energy 还用 `"mode":"energy"` 报告。
- 典型 WIP 数据流（改造成目标后）：首次 GES 层 `begin(lo,hi,initial)` → 用当前 total → 发两 kernel → sync → elapsed/power → `observe(metric)` → 下次层用新 total；`end_layer(A)` 可在 sync 之后紧接（不影响 metric）。

**档 B（P1 优化，仅 Balanced 的 ms 反馈/报告）：延迟 drain**

把 3 个成员 event 换成按层/环形的一批 `cuda::Event`（每层 `ev_start/ev_gu/ev_dn`；层数上限由 loop 决定；至少 8 个，或按最大层数预分配；懒创建在首个 GES 层，捕获期不会走到），把 `(layer, A, B, credit, det, event_index)` 放进 runner 的 `pending` 列表，**层内不调用 synchronize**。在既有 host 同步点之后 drain：

- 下一个 host 路由层的 router logits `cuda::stream_sync()` 之后（`runner.cpp` 约 4091-4092；host 路由本来每层都有这个 sync；WIP 位置可能随 lead 编辑而变化）；
- token 末尾 `forward_impl` 的 logits download + `cuda::stream_sync()` 之后（约 3596-3599），或 blocking download 之后；drain 所有剩余 pending；
- 其它代码已有 stream_sync 的地方（例如某些检测/采样路径）——不要新加 sync 只为 drain；没有合适 sync 的路径就退化到档 A 或 token 末读取。

drain 时对该批已完成 event 调 `elapsed_ms`（此时 GPU 已完成它们；`stream_sync` 不额外增加）；ms 是精确的 kernel 区间耗时。controller 更新延后到此刻：**下一次 GES 层才用新信用**（最多晚一层；层边界是自然的周期）。`end_layer(A)` 可立即做（发射成功后），但 profiler 的 ms / report 的层耗时需在 drain 时补；controller 的 `observations` 与 metric 同步。**Energy 在档 B 下没有层本地的功率点**：除非用 `has_total_energy` 的累计能量差（窗口会包含层后到 drain 之间的其它工作，不准），否则 Energy 保留档 A。不要在没有方案的情况下把 Energy 切到延迟采样然后假装 J/layer 精确。

**为什么 MVP 接受档 A**：需求只禁止“CUDA graph 捕获期 host 同步”，正常 decode 的层尾同步不违反安全边界；Energy 需要在层结束后立刻取功率，MVP 没有可靠的窗口积分方案；档 B 是纯优化，需额外的 event 生命周期与 pending 管理。**但档 B 是调 Balanced 动态开销的必要后续**：否则 C 相对 B 的差值至少混入了“每层多一次 sync + 等待”的固定成本。报告必须写清 `timing_mode: "layer_sync" | "deferred"`。

### 10.5 kernel 契约、签名与 grid（`kernels.h`，[已落盘]）

两个内核位于 `kMoeFused` 字符串末尾（新增约 64 行），**仅在**旧 kernel 文本之后追加，不改旧 kernel。核心代码（简化自实际实现）：

```cpp
// moe_gateup_silu_ges：每 CTA 负责一个 tile 的 8 行（warp 一行）；blockIdx.y 是 slot。
template <typename qrow_t>
__device__ ... // 实际为嵌入的模板文本；签名（运行时的 kernel arg 结构）：
// (void* const* gp, void* const* up, const int* idx, const float* x, float* gact,
//  int hidden, int inter, int type_g, int type_u, const int* slot_budget, int tiles)
int slot = blockIdx.y;
int budget = slot_budget ? slot_budget[slot] : tiles;
if (budget > tiles) budget = tiles;
if (budget <= 0 || blockIdx.x >= budget) return;
int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
const float* xr = x + (long long)idx[slot] * hidden;
for (int t = blockIdx.x; t < tiles; t += budget) {
  int row = t * 8 + warp;
  if (row < inter) {
    float g = qrow_(type_g, gptrs[slot], row, xr, hidden, lane);
    float u = qrow_(type_u, uptrs[slot], row, xr, hidden, lane);
    if (lane == 0) gact[slot * inter + row] = (g / (1.0f + expf(-g))) * u;
  }
}

// moe_down_scatter_ges：blockIdx.y 是 slot；每 warp 负责一行 hidden；预算 stride = budget*nwarp。
// 签名参数：(dp, idx, wts, gact, xout, hidden, inter, type_d, slot_budget, max_budget)
int slot = blockIdx.y;
int budget = slot_budget ? slot_budget[slot] : max_budget;
if (budget > max_budget) budget = max_budget;
if (budget <= 0 || blockIdx.x >= budget) return;
int nwarp = blockDim.x >> 5;           // 256 线程 → 8
int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
const float* ar = gact + (long long)slot * inter;
for (int row = blockIdx.x * nwarp + warp; row < hidden; row += budget * nwarp) {
  float v = warp_reduce(qrow_(type_d, dptrs[slot], row, ar, inter, lane));
  if (lane == 0) atomicAdd(xout + (long long)idx[slot] * hidden + row, wts[slot] * v);
}
```

- 完整类型分派（Q4_K/Q5_K/Q6_K/Q8_0/Q5_1）走与基线相同的 `qrow_t` 算术/反量化路径；`type_g/type_u/type_d` 是宿主传入的 int。**不要再造一套 dequant**，否则无法保证 parity。
- `slot_budget` 是指向**设备**内存的 `const int*`；`nullptr` 时按满预算（测试用）。`tiles`（gate）与 `max_budget`（down）分别是该 kernel 的满预算值。
- 预算 0：两个内核都在 `blockIdx.x >= budget` 处直接返回（`budget<=0` 也一样）→ 该 slot 没有任何输出（**只用于测试**，runner 禁止）。
- grid（`cuda::launch` 的现有约定为 `(grid.x, grid.y, grid.z, block.x, block.y, block.z, shared, args)`）：

  | kernel | grid.x | grid.y | block | 备注 |
  |---|---|---|---|---|
  | 基线 `moe_gateup_silu` | `T_gu` | `chunk` | 256 | `chunk` = 每次 launch 的 slot 数（单 token 下 nact） |
  | `moe_gateup_silu_ges` | `max_slot A.slot_budget` | `nact`（单 chunk） | 256 | budget ≤ T_gu；`blockIdx.x >= budget[slot]` 的块提前退出 |
  | 基线 `moe_down_scatter` | `T_dn` | `chunk` | 256 | 非 det |
  | `moe_down_scatter_ges` | `max_slot B.slot_budget` | `nact`（单 chunk） | 256 | 非 det；det 时不用此内核 |
  | `moe_down_scatter_det` | `T_dn` | `chunk/topk` 或既有值 | 256 | 既有确定性 down，不传预算 |

- `chunk` 的选择沿用 WIP 既有计算（`det_down` 时 `max(topk, (moe_slots_per_launch(topk)/topk)*topk)`，否则 `moe_slots_per_launch(1)`）；GES 条件要求 `nact <= slots_per_launch` 单 chunk。两个 GES kernel 的 `idx` 是 `all_idx`（token 索引），不是 `slot_expert`；`gact` 以 slot 为行布局（`slot*inter`）。
- **正确性核心**：对 `1 ≤ budget ≤ T`，`t = blockIdx.x + k·budget` 恰好枚举 `0..T−1` 每个 tile 一次（gate）；down 的 `row = b·nwarp + warp + k·budget·nwarp` 对每个 row<hidden 恰好出现一次（因为 `row mod (budget·nwarp)` 唯一确定起点 b·nwarp+warp；`hidden ≤ T_dn·nwarp`）。因此没有数据竞争、无漏行；gate 每个 gact 行被唯一一个 CTA 写一次；down 每行仍被所有包含它的 slot 各 atomicAdd 一次（与预算无关）。`budget=0` 是唯一的“跳过全部行”的非法生产状态。
- **不需要 CTA 间同步**（这点是加预算的前提）：gate 的输出 `gact[slot, row]` 由同一个 CTA 内的 gate 计算随后写出；down 使用的 `gact` 在下一个 kernel（同 stream）执行时已全部完成（kernel boundary 保证）。两个 kernel 之间不做跨 CTA 通信，所以“一个 slot 的若干 CTA 以任意顺序/波次执行”不影响结果（gate 逐位；down 仅受 atomic 顺序影响）。

### 10.6 确定性、逐位一致性与 Off 保证

| 配置 | gate/up | down | 输出保证 |
|---|---|---|---|
| `ges_mode=off`（默认） | 原 `moe_gateup_silu` | `deterministic_` 时原 `k_modeown_det_`，否则原 `moe_down_scatter` | **与基线逐位相同**（本设计不改基线 kernel、不改 launch 顺序、不加 GES sync）。唯一允许的差异是 worktree 中其它非 GES 修改；GES 自身的 guard 必须在 Off 时无 device 动作。WIP 的 `ges_init` 一次读 config、空 vector 构造不产生 GPU 工作，不改变输出；P1 将 guard 掉。需用测试验证。 |
| `performance` | `moe_gateup_silu_ges`，`budget=T_gu` 每槽 | det → `k_modeown_det_`；非 det → `moe_down_scatter_ges`，`budget=T_dn` | gate：每 slot grid.x=T_gu（与基线相同），每 CTA 只迭代一次（同 tile→同 warp→同 row→同 qrow 算术），逐位相同。down 非 det：grid.x=T_dn，每 CTA 只迭代一次（`row=blockIdx.x*nwarp+warp`，与基线同映射），数值结果在 atomic 顺序意义下相同；与基线一样存在运行间低位差值。det：直接用 det 内核，逐位相同。 |
| `balanced` / `energy` | GES，预算 1..T_gu | 非 det：GES，预算 1..T_dn；det：det 内核 | gate：**对任意预算 1..T_gu，逐位与基线 gate 输出相同**（每行独立、同一行算术不变）。down 非 det：各 slot 的贡献集合不变，但跨 CTA 的 atomicAdd 次序随预算/调度变化 → **可能有最后一位浮点差异**；token 输出可能在近 tie 时不同。det：down 走固定顺序归约，输出确定；GES 只影响 gate 预算，token 输出与基线一致（只要 float 无差）。**不得声称 canonical/bitwise across budgets（det off）**。 |

**结论**：

- “默认 off 逐位一致” 是硬承诺（需测试证明）。
- “Performance 满预算与基线等价” 需要内核 parity 测试支持；在 det on 时是逐位；det off 时只有 nondet 的 atomic 序差异（与基线自身运行间差异同类）。
- “Balanced/Energy 不改变精度”：gate 逐位精确；down 当 det on 时用确定性内核则精确；det off 时改动 **调度/原子序**，可能产生 ULP 级差异。**不得宣称 det-off 下跨预算 bitwise**。要在 correctness 报告里分开说明。
- 不能为了“让输出一致”而偷偷强制 det on 或强制 down 用 det——那会改变性能/行为语义；选择由用户配置决定，日志/报告里标明当前 down 内核。

Off 的逐位一致性验证步骤（见 §11.3）：同一可执行文件/相同输入下 `--ges-mode=off` 与无 GES 基线（前一提交或 cfg 关闭）输出 token 完全相同；更严格可 dump logits（若已有调试口）比较 memcmp。无 GES 日志/报告文件、无额外同步。

### 10.7 何时（不）启用——完整判定表

| 条件 | 结果 | 原因/记录 |
|---|---|---|
| `ges_mode=off`（默认） | 不启用；原路径 | 无 GES device 动作；P1 去掉一次性 init/空构造 |
| `ges_mode` 未知字符串 | 不启用 | `[ges] unknown mode ...`，请求值写入日志；报告（若有）requested 原串/effective off |
| `no_moe_fused=1`（`ENGINE_NO_MOE_FUSED`） | 不启用 | fused env off |
| `layer_graph_mode_` / 层图自动捕获 | 不启用 | `can_fuse` 要求 `!layer_graph_mode_`；捕获期禁止 host 同步/NVML |
| `n_tokens != 1`（prefill 等） | 不启用 | 仅 decode 融合；多 token 非目标 |
| `gpu_n != ne`（部分专家 offload） | 不启用 | 整层在 GPU 的必要条件（部分层 offload 模型只作用于整层 GPU 的层） |
| `L.q_experts.empty()` / `all_idx.empty()` | 不启用 | host 路由不存在；device-route 或非 MoE 层 |
| device-route 活跃（`use_dev`） | 不启用 | 走 device-route 分支，`all_idx` 不建；需 `ENGINE_NO_DEV_ROUTE=1` |
| type 不在 0..4 | 不启用 | 既有 type 分派 fallthrough；不引入新量化 |
| `nact<=0` / tiles≤0 / `nact>slots_per_launch` | 不启用 | 空/多 chunk 不处理（MVP） |
| kernel handle 空 / NVRTC 编译失败 | 不启用 | 启动/首层 `ges_init` 报 disabled（保留旧 kernel 工作） |
| schedule 空/尺寸不符/两套预算不合法 | 该层不启用（整体原始路径） | 限频 warn；不计入 profiler/end_layer/observe |
| `deterministic_mode()` true 且 `k_modeown_det_` 不存在 | 安全起见不启用 GES | [目标] 与既有 det fallback 一致；记 skip。WIP 则 det 直接全禁 |
| `deterministic_mode()` true 且 det 内核存在 | [目标] gate GES + down det；WIP 全禁 | P0 对齐 |
| `ges_credit` 大于满预算/小于下界 | 生效为 clamp 后的值 | 日志/报告记 applied credit |
| NVML 打不开/失败 | GES 仍可运行；Energy 降级为 Balanced | warning + effective_mode + fallback（§8.5） |
| GPU 内存不足 / CUDA 错误 | 按既有 runner 错误处理；不得用坏状态继续 | 不增加静默 catch |

### 10.8 构建集成（待确认项）

- 新增源文件 `src/ges.cpp`、`src/ges_energy.cpp` 必须加入现有 engine 构建（Windows 的构建脚本/ziglang 命令与 `build.sh` 等）；当前工作树中 `ges.cpp` 已被单测单独编译，但**主程序是否已链接它们**需在 lead 集成后验证（`ges_init` 已引用 ges 符号，若主构建漏文件会链接失败）。
- `include/engine/kernels.h` 的 `kMoeFused` 字符串变长：NVRTC 编译时间与 module 体积会增加；**默认 Off 也会编译这两个 kernel**（它们在同一个字符串里）。如果启动时间敏感，把 GES kernel 拆成独立 NVRTC 模块、仅在 mode≠off 时编译加载是 P2 选项；MVP 可接受但应记录（不声称 Off 完全零成本）。
- 无新第三方依赖：NVML 走 `LoadLibraryW/GetProcAddress`，只需 Windows 自带 `nvml.dll`（驱动安装）；不链接 nvml.lib，不需要 nvml.h（内部最小声明）。
- 不改 `main.cpp` 的 `run`/`serve` 逻辑（仅配置键生效）；不改构建以外文件；不提交 git（本次只写本文档）。

---

## 11. 测试计划

### 11.1 单元测试（纯逻辑，无需 GPU）

**已有**：`engine/tests/test_ges_core.cpp` 15 组 73 个检查，2026-12-18 19:20 用
`python -m ziglang c++ -mcpu=x86_64_v3 -std=c++17 -O2 -Wall -Iinclude src/ges.cpp tests/test_ges_core.cpp -o build/test_ges_core.exe` 编译后运行全部通过（模式解析、估算器、Profiler、Scheduler 的 performance/balanced/conservation/demand proportional/priority+aging/min floor/reclaim/invalid、FeedbackController 的 bounds/invalid/converge/energy direction、JSON 辅助）。这是**实现级单元测试的起点**，不代表集成正确。

**必须补充**：

1. Scheduler：`C_dn` 公式的扫描（含 .5 取整、非整除、C=n_slots、C=满）；B 的守恒/保底/cap（§6.5 P12）；`wave_align_credit`（P13）各种 q、lo/hi、无倍数、越界；cap/unused（P9）单测；`end_layer` 只调一次的行为/`reclaimed`（P10/P11）；重复 `schedule()` 的幂等与 const（P8）；priority=NaN/0/负只剥夺额外不剥夺保底；expert 数 256、slots 6/8 的随机属性测试（fuzz C 与 slot 分布，断言守恒/上界/有效 id）。
2. Estimator：`estimate_work` 的公式值（例 A/例 B 的精确断言）、tokens=0/负、hidden/inter=0、fp32_gflops=0 vs 正值时 ridge/bound 的变化、tiles 的奇数 inter（513 → 65）。
3. Profiler：多专家/多层聚合、top_expert（严格大于）、reset、空记录默认值。
4. Controller：warmup 计数、cooldown 计数、首次方向（total<hi→+1，否则−1）、步长 lround 与最小变化 1、上下界翻转时刻（按 §8.2 的精确顺序）、hysteresis 三支（变好/变坏/噪声）、patience 触发、非法 metric（NaN/Inf/≤0）不计数、begin 夹紧、reset、`adjustments/ema` 数值。已有 `controller_converges` 只是合成目标上的收敛，不等于语义全覆盖。
5. 回退逻辑：抽一个 runner 无关的小函数 `effective_mode(requested, nvml_available, ges_energy, feedback)` + `fallback_reason(...)`（建议放 `ges.h` 或 runner 内部并单测），覆盖 Energy×NVML 缺失/`ges_energy=false`/反馈关/pin/Performance 的组合。
6. `test_ges_energy.cpp`（[已落盘]，本次未运行）：`EnergyIntegrator` 梯形积分（已知功率序列/时间戳的精确值）、回退时间戳/负功率/NaN 拒绝、`energy_j_held_at` 外推；`EnergyAccumulator` 只接受 ok 样本、峰值/均值/duration；`energy_sample_json`/snapshot JSON 可被解析（无 NaN/Inf）；`NvmlMonitor` 构造不加载 DLL、错误路径不崩。NVML 真实读数的测试在无 NVIDIA 驱动的 CI 上必须 skip 而不是 fail。

### 11.2 内核 parity / 微基准（GPU）

`tests/test_ges_kernel.cpp` [已落盘，本次未运行] 当前测试形状：hidden=2048, inter=512, topk=8，8 槽、单 token、同一 token idx=0；Q4_K 主集 + Q4_K/Q6_K 混合（gate/up Q4_K、down Q6_K，对应 Q4_K_M）；用基线与 CPU f64 参考核对非退化；gate 预算 {1,2,3,4,7,8,16,32,64} 与基线比（要求 max abs diff ≤1e-6，报告 bitwise）、混合数组 `[1,2,4,8,16,32,64,64]` / `[3,17,1,64,5,2,33,9]`、`nullptr` 回退、`budget>tiles` clamp、`[1,1,1,1,1,1,1,0]` 只算前 7 槽；down 预算 {1,2,3,4,7,8,16,32,64,128,256}、混合、nullptr、clamp 到 512 与基线 rel_l2 ≤1e-4（atomic 序）、Q6_K down；bench 用 CUDA events、warm-up + median（gate 预算 b，down 按比例 min(4b,256) 或同 b）。

**补充要求（P0/P1）**：

- 对**全部支持的量化类型**（Q4_K、Q5_K、Q6_K、Q8_0、Q5_1）做 parity；当前只 Q4_K / Q6_K。尤其 Q5_1 gate/up 是 device-route 自动关闭者，host 路由下的真实模型路径。
- 覆盖**奇数/非 8 倍数**的 `inter`/`hidden`（如 inter=513/1408，hidden=2048/512），验证 tile 尾部越界保护；覆盖 `tiles=1`、`budget=1`、`budget=T−1`、`budget=T`。
- gate 检查“逐位相同”而不仅是 ≤1e-6；down 用 det 内核时 bitwise，非 det 用 rel_l2/最大 ULP 统计并报告（不得笼统称 bitwise）。用 `atomicAdd` 的随机顺序重复多次，确认没有漏加/重复加（总和不变/与参考一致）。
- 验证 `budget=0` 的“不写”语义与 runner 永不产生 0；越界预算被 clamp；`nullptr` 回退；`slot_budget` 的设备指针偏移（chunk 场景）。
- 性能：`test_ges_kernel` 的微基准单独记录（不是模型级结论）；至少报告每预算的 median、min/max、波动；同时测 baseline 与满预算 GES（Perf 模式开销）。未跑前文档不写数字。
- 如有 Compute Sanitizer（Windows 上视工具可用性），对 parity 测试跑 memcheck/racecheck；不可用则记录为未做，不声称已过 sanitizer。

### 11.3 集成测试（需要 engine.exe 与模型）

| # | 场景 | 操作 | 期望 |
|---|---|---|---|
| I1 | 默认 off 等价 | 同模型/prompt/参数分别跑：关闭 GES 的构建/配置 与 `--ges-mode=off`；`--deterministic=on` | 生成文本/token 完全一致；无 `[ges] layer`；无 `out.json`（若传 report 而 layers=0 不写文件）；无新增同步/设备工作 |
| I2 | 前置开关有效性 | `--print-config` 存档；默认（dev_route=true）下 `--ges-mode=balanced` 跑：应观察到 GES 未激活（all_idx 空）；加 `ENGINE_NO_DEV_ROUTE=1` 后才出现 `[ges] mode=...`/层日志 | 证明并记录 host-route 要求；不静默假装生效 |
| I3 | Performance 等价 | `ENGINE_NO_DEV_ROUTE=1, ENGINE_DETERMINISTIC=off, ENGINE_NO_GRAPH=1`，A_host vs Performance，prompt 固定 | token 相同（非 det 若近 tie 偶有差异需报告）；报告 layers>0；gate parity 应逐位 |
| I4 | 确定性 on 目标行为 | det=on：若已实现 P0（gate GES、down det），预期与 A_host 同 token、报告显示 down_det=true、GES layers>0；若仍是 WIP，则会看到 det 禁用 GES 的日志——记录为未完成，不算通过 | 符合 §7.1 目标；WIP 状态明确标“未达” |
| I5 | B/C/D 冒烟 | B 静态（无 event/sync，目标）；C 动态；D Energy 有 NVML | 报告 `requested/effective`、`ges_layers>0`、`fallback` 正确；C/D 的 credit 序列变化；D 功率/能量非零且来源标 estimated；无 NaN 报告 |
| I6 | 图/预填充/部分 offload 不激活 | 开层图（若支持）或 prefill（prompt 长）；用部分 GPU offload 的层 | GES 不在这些层/阶段激活；无 graph capture 错误；CPU 层路径不变 |
| I7 | 报告与日志 | `--ges-report=<dir>\x.json`；serve 启动后请求再优雅停止 | JSON 可解析、字段与实际一致；serve 停止写报告（若验证不支持则记录限制）；目录不可写只 warn |
| I8 | 负向配置 | NVML 缺失（`GES_NVML_DLL=C:\nonexistent\nvml.dll`）下 `--ges-mode=energy --ges-energy=true`；未知 mode；`--ges-credit=1048576`；`--ges-energy=false` + energy | NVML 缺失：不崩，effective=balanced，fallback 入日志/报告，仍可完成生成；未知 mode→off；极值 pin 被 clamp/满预算；`ges-energy=false` 不调用 NVML 且 Energy 回退/静态 |
| I9 | 调度失败回退 | 单测用非法 workload；集成可临时造 nact>slots_per_launch（未来多 token）或通过单测注入；确认该层整体回退原始路径、无半启动、无残留 override | 后续层正常；无 device 错误 |
| I10 | 跨请求状态（serve） | 连续两个请求（同一 DenseRunner） | 记录总统计累计、controller/ages 延续；确认是否有意（MVP 不 reset）；若需要按请求重置列为 P2 |

执行时先 I1（off 等价）→ 内核 parity → I3/I4（等价/确定性）→ I5/I8（反馈与回退）→ bench。**在 I1/I3/I4 未通过前不得进入性能对比。**

### 11.4 负向与稳健性

- 已列于 §8.5 / §10.7 / I8；另外：NaN/Inf 的 `metric`、`power_w`、elapsed 非法（event 失败）不得进入 EMA；报告中的 `std::isfinite` 过滤；`hidden`/`inter` ≤ 0；`n_slots` 为 0；空 `slot_expert`；`n_experts` 小于最大 expert id；`scheduler` 多次 `end_layer`（调用方测试捕获）；预算 0 内核（只测不产）；`ges_credit` 0/负/极大在 config 边界与 programmatic 两种路径。
- 线程安全：Core 非线程安全这一事实要写进头文件注释/文档；当前单线程。若未来有异步 agent 线程调用，必须每线程实例或锁（不在本 MVP）。
- DLL 加载安全性：非法 DLL 路径、导出函数缺失、NVML init 失败、`sample()` 返回非零错误码、无权限（WDDM TDR 后上下文丢失）——只走 fallback，不崩溃、不重试风暴（每次失败计数，达到阈值禁用）。

### 11.5 Benchmark / A–B 设计（待执行；目前无任何设计验收级模型实测结果）

编排脚本 `engine/tools/ges_bench.py` 已落盘（`--dry-run` 可查看固定矩阵：off / performance / static / dynamic / energy；每变体重复 `--repeats` 次并在每次生成独立 ini/日志/report；正式轮按 repeat 轮转顺序；输出 `results.json`、`runs.csv`、`report.md`）。它只驱动 `engine run` 并解析 `[time]`、`[ges]` 日志与 GES JSON，**不**做外部功率采样，也**不**自动判定收益；本节的正确性/端到端能量/统计口径仍须按下列手工步骤执行。

**目标**（按顺序）：

1. **正确性**：A_host ≡ B（token；det 下逐位）→ 验证 GES 不改变语义；Performance ≡ A_host（gate 逐位；det 下整体逐位）。
2. **开销**：静态 B（无计时）相对 A_host 的差异 → 应该是 0（同一 kernels + gate budget 参数化；B 若仍慢，查上传/调度/内核代码）；Performance 相对 A 的差异（满预算 GES 的循环开销）。
3. **动态收益/代价**：C（ms 反馈）与 D（J 反馈）相对 A_host/B 的层耗时、功率、能量、端到端吞吐；**若动态模式因计时同步变慢，如实报告，不把它包装成 GES 算法收益**。

**模型候选**（从审计的工作区模型里选；正式跑前用 `plan`/日志确认 GPU 常驻层数）：

- 首选 MoE 小模型：`DeepSeek-Coder-V2-Lite-Instruct-Q5_K_M.gguf`（hidden 2048, inter 1408, 64 experts, topk 6, shared 2；11.85 GB；含 Q5_1 → dev_route 自动关、host 路由；12 GB 卡上可能部分 offload，需确认 `gpu_n==ne` 的层数）。若部分 offload，仍可测 GPU 常驻层（报告 coverage）。
- 次选：`Huihui-Qwen3.6-35B-A3B-...Q4_K_M.gguf`（hidden 2048, inter 512, 256 experts, topk 8；20.33 GiB；审计旧记录 40 层中 31 层 CPU offload；GES 只作用于约 8 层 GPU 常驻层；端到端会被 CPU 层主导 → **必须分“GES 层内耗时/功率”与“端到端 tok/s”报告，不能只报端到端**）。
- 不用于性能结论：0.5B 级 dense 模型（无 MoE → GES 不生效）、tiny fixture（只用于正确性/内核单测）。
- 若没有完全 GPU 常驻的 MoE 模型，MVP 的性能结论只能覆盖部分层；在报告中明确写出“coverage=x/y 层、占端到端权重”，不外推完整模型。必要时请用户提供更小的全 GPU 常驻 MoE 模型。

**固定条件**：

- 同一 exe（记录 git commit + 构建 hash）、同一 GGUF 文件/量化、同 GPU（RTX 3060 12GB，28 SM，驱动记录）、同功耗墙（170W，不擅自改）与温度环境、不运行其它 GPU 负载；如可控，记录时钟/温度；**不**以 GES 的名义改时钟或功耗墙。
- 同一 prompt token ids（用 `--ids 1,2,3,...` 固定，不用随机采样）、同 `--n`（generation 足够长，排除首 token 预热）、同 `--ctx`、线程、批（serve 的 batch 未测试则用 run）；不放宽评测。
- 共同开关：`ENGINE_NO_DEV_ROUTE=1`（host 路由）、`ENGINE_NO_GRAPH=1`、`ENGINE_DETERMINISTIC=off`（性能对照；另做 det=on 的正确性对照）。A/B/C/D 只有 GES 参数不同；A 用 `--ges-mode=off`。D 打开 `--ges-energy=true`；B/C 关闭 `--ges-energy=false`；有/无 `--ges-report` 要对称（建议先“无 report”测一次核心性能，再“有 report”测一次用于数据；报告本身的开销另记）。
- 预热：每配置先跑 2 次丢弃（填满 cache/指令/图/频率），正式重复 ≥5 次（最好 ≥10）；不同配置**交错**运行（A,B,C,D,B,A,...）抵消温度/后台漂移；每次之间留冷却到同一温度基线（记录）。

**采集**：

- 端到端：`main` 的 `[time] prefill %.1f ms, decode %.2f ms/token (%.0f tok/s)`（stderr）；分别记录 prefill 与 decode（GES 只作用于 decode，prefill 应完全相同）；`--n` 导致 decode token 数的分母（n_gen−1）要核对。tok/s 从输出读（避免自算口径不一）。
- 层内：GES JSON 的 `timing_ms`（gate_up/down/total 的 avg 与 total）、`credits`、`ctas`、`controller`、`energy`；`coverage` 说明层数。
- 功率/能量：bench 自己通过 NVML 采样（可复用 `ges_energy` 的 DLL 或 Python 读 nvidia-smi `--query-gpu=power.draw,temperature.gpu,clocks.sm,clocks.mem,utilization.gpu,memory.used --format=csv --loop-ms=...`）；采样周期 ≤100 ms（或 50 ms）；按“整段 decode 墙钟窗口 × 功率时间积分”得 J；J/token = J / 生成的 token 数；tokens/J = 1/J_per_token。**同时**记录 GES 层窗口的 estimated energy（另行标注），不得混用。功率/能量是整卡观测，含其它进程与空闲功耗；要在报告中写清。
- 其它：SM 利用率、温度（NVML）；Tensor Core 利用率/Tensor active N/A；可用 Nsight Systems/Compute 的话加 kernel 级 trace（可选，不在 MVP 必需）。
- 方差：每配置给出 mean、median、sample std、min/max、95% CI（t 或 bootstrap 10k）；CV%=std/mean；A–B/B–C 的配对差（同轮次）也给出。报告不少于 3 位有效数字，但不刷无意义小数。

**建议表格**（`tools/ges_bench.py` 生成 CSV/Markdown）：

| config | requested/effective | ges_layers / seen | prefill ms | decode ms/tok | tok/s | avg layer ms (GES) | avg power W (decode) | J/token | tokens/J | SM util % | temp °C | fallback |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_host | off/off | 0 / L | ... | ... | ... | ... | ... | ... | ... | ... | ... | — |
| B | balanced/balanced | g / L | ... | ... | ... | ... | ... | ... | ... | ... | ... | none |
| C | balanced/balanced | g / L | ... | ... | ... | ... | ... | ... | ... | ... | ... | none |
| D | energy/… | g / L | ... | ... | ... | ... | ... | ... | ... | ... | ... | nvml_unavailable? |

所有“...”在实测前不得填任何看起来像结果的数字。报告需附：每次运行的原始值、随机顺序、模型/驱动/构建 hash、命令与环境、coverage、异常/回退、缺失指标说明、以及“结论不成立/样本不足”的可能。

**判读规则（先写死，避免事后找理由）**：

- 正确性不过 → 不进入性能结论，先修。
- B/C/D 与 A_host 的 token 不同且 det=on → 视为 bug（除非已证明是 GES 之外的变动）；det=off 的 token 不同要逐条分析是否近 tie + 是否只在 down budget 路径。
- 只有在重复测量的置信区间支持、且收益大于开关/计时开销时，才可写“相对 A_host 改善”；否则写“未观察到显著改善”或“变慢”。GES 的默认仍为 off；没有实测收益不得开默认。
- D 的 J/token 若只低但 tok/s 也低，需同时报“每 token 能耗 vs 功率/时延”的权衡；不能只挑一个指标。若 C/D 的层耗时下降但端到端不降（因 CPU/attention 主导），如实写。
- 每次测试把 `--print-config` 与 `[ges]` 日志首尾存入报告目录；未出现 `[ges] layer` 的 run 标记无效（不是 GES 结果）。

### 11.6 回归/CI 建议

- 这些测试中纯逻辑部分（Core、Energy 积分器的纯逻辑部分）应可在无 GPU 的 CI 上跑；内核 parity、集成、bench 需要 GPU 环境，按现有项目 CI/手工流程。
- 每次改 GES 代码跑 `test_ges_core`（快）+ `test_ges_kernel`（GPU）；集成与 bench 在里程碑跑并归档日志。阈值型断言（parity 容差）不要随代码改而放宽；若必须放宽，写明原因。

---

## 12. 分阶段实施计划（MVP 范围 vs 后续）

### Phase 0（已完成的前置工作，2026-12-18）

- 旧 GES 原型/轮换实验/审计（负结果、上限、模型清单、红线）；
- Core 纯逻辑（ges.h/ges.cpp、15 组单测通过）；
- kernel 变体（gate/up、down）与 kernel parity/bench 测试文件；
- Energy 封装（NVML 动态加载、积分器、test_ges_energy.cpp）；
- lead 的 runner/config WIP 集成（首版能跑 host 路由 + det off 的 GES）。

### P0 — MVP 正确性/一致性收尾（必须完成，先于任何 benchmark）

1. **down 第二套预算（B）**：`C_dn` 公式 + 第二次 `schedule(wl_dn, override=C_dn)` + 两个 device buffer + `end_layer` 只对 A；补 P12 单测；`ctas_issued` 拆成 gate/down（并区分 work CTA vs launched CTA 槽位）。lead m00201 已定。
2. **deterministic=on 的 gate-only GES**：移除 `!det_down` 对 GES 的整体禁用；gate 用 GES（预算 A），down 用 `k_modeown_det_`；若 det 内核不存在则安全禁用；补集成 I4。
3. **按需计时/采样**：Performance、静态 Balanced（`ges_feedback=false`）且无报告计时需求时**不记 event、不 sync**；任何模式下都不得进入图捕获（已有 can_fuse 保护）；WIP 的无条件 `ev.synchronize()` 改为“需要 metric 时”。
4. **Energy 回退显式化**：NVML 不可用或 `ges_energy=false` → effective=balanced + fallback 原因进日志和报告；不再静默用 ms 却报 energy；`observe` 忽略无效 metric；fallback sticky。
5. **报告字段最小一致集**：requested/effective mode、fallback、layers、coverage、credits（gate/down）、timings、scheduler、controller、energy；把 `config.cpp` 帮助文本中未实现字段（顶层 profiler top、J/token、per-layer trace、`ENGINE_DBG_GES`）改为实际或删；报告只写有据字段，JSON 合法、无 NaN。
6. **Off 路径零 GES 工作**：把 `ges_init`/空 vector 构造从每个 off 层移出热路径（启动一次解析或严格 `if(mode!=Off)`）；确认没有额外同步/上传/内核选择改动；I1 逐位验证。
7. **初始化可见性**：未进入 can_fuse 的原因（device-route / graph / gpu_n<ne / det…）至少要有一条启动/首层日志或报告；避免“设置了但无任何 GES 日志也无提示”。
8. **测试**：补 §11.1 的 P12/P13/fallback/energy 单测；跑 `test_ges_kernel` 并补 Q5_K/Q5_1/Q8_0/奇数 shape；I1/I2 必须先过。

### P1 — 让 Balanced 动态测量可信 + 报告完善

1. **wave_align_credit** + 接在 Balanced 非 pin 的 C 上 + 单测（§6.4）。
2. **budget 上传改 pinned + upload_async**（两块小数组；同一 stream 顺序；保留源缓冲到拷贝完成，双/三缓冲；或者合并成一次小拷贝）；清除每层两次阻塞 HtoD 的 WDDM flush；验证与同步版本逐位。
3. **延迟 drain（档 B）** 用于 Balanced/报告；per-layer/ring event；在已有 host sync 后读取；去掉 Balanced 的额外层尾同步；Energy 仍保留层尾采样（或后续 total-energy 方案）。报告写 `timing_mode`。
4. **报告 schema v1**（§9.4）：coverage/warnings/credits 拆分/能量快照/profiler top N（带 estimated 标注）；serve 停机写报告的验证；目录失败 warning；可选 `ENGINE_DBG_GES` 真实现或删帮助文本。
5. **occupancy/真实 cta_capacity**：用 `cuOccupancyMaxActiveBlocksPerMultiprocessor` 查询（需在现有 CUDA 封装里加接口）或至少把 `max_ctas_per_sm=8` 改为可解释的名义值并写报告；避免把 224 当物理上限。
6. **benchmark**：`tools/ges_bench.py`（新文件）、A/B/C/D 跑通、按 §11.5 报告；结果决定是否保留任何收益/继续 Energy。
7. **Profiler/report 清理**：`tokens` 语义区分（slots vs tokens）、`quant_bits` 用实际类型、per-expert time 标 estimated、priority 未接；不夸大。

### P2 — 后续（明确不在本次 MVP 承诺内）

- **prefill / 多 token**：复用 grouped/batched GEMM（旧实验已证明逐 token 路径慢 18.9×）；同一专家多槽位时真正按 demand/token 数做分配才有多样性；需要新的内核/调度路径，不能直接套当前 n_tokens==1 融合。
- **device-route 下的 GES**：当前 device-route 不构建 host `all_idx/exp_off`；需要内核读 device 侧路由表并生成 per-slot 预算（预算在设备上算或 host 上传），且不能每层 D2H；复杂度高。
- **CUDA Graph 内 GES**：静态预算可用 memcpy node/常量，动态预算与反馈不可（图内不能 host 同步/NVML）；可能的方向是图重捕获/分段；MVP 不做。
- **Energy 的更可靠窗口**：NVML `total_energy` 计数器（若可用）、背景采样线程+时间对齐、层前后差分；温度/热反馈、风扇/功耗墙反馈（需谨慎，不能擅自改 clock/power limit）；clock-warming 评估（需求提到，尚未评估；不得无实测耗电保频）。
- **按专家优先级/类型/延迟的调度**（当前 priority 未接），专家级实测时间（需 per-expert 计时或 profiling 工具，不能靠分摊冒充实测），prefill 下不同 expert_inter 的 FLOPs 估算与 demand 结合。
- **serve 多请求状态策略**（按请求 reset/滑窗）、异步 agent 线程的线程安全封装。

---

## 13. 风险清单

| # | 风险 | 可能性/影响 | 依据/缓解 |
|---|---|---|---|
| R1 | n=1 decode 的槽位工作量相等，GES 只能限流、不均衡；“调度器”的大部分复杂度不产生收益 | 高 / 影响核心价值判断 | 审计结论；P0 只求正确性与开销透明；bench 若显示 C/D 无收益/变慢就如实报告，不保留默认开启；把未来价值放到 prefill/多 token（P2） |
| R2 | GES 只在 host 路由、非图、整层 GPU 的分支生效；默认 `dev_route=true`、确定默认 auto=on → 用户/bench 以为开了其实没开 | 高 / 高 | 日志/报告 coverage + 原因；bench 强制前置开关并核对 `[ges]`；启动时解析并报告 requested/eligible；不要把“未激活”算作性能结果 |
| R3 | 每 GES 层 host 同步（WIP 无条件）与阻塞 HtoD 上传严重拖慢动态模式，还会污染静态 B 的对照 | 高 / 高 | P0 按需启用（B/Perf 不 sync）；P1 延迟 drain + pinned async；bench 单列开销；在开销未测前不声称收益 |
| R4 | 默认 deterministic auto=on（WIP 下 GES 直接不激活；目标 gate-only）；用户为了 GES 改 det=off 会改变基线行为 | 中高 / 中高 | P0 实现 gate GES + det down；不偷偷改 det 默认；报告中记录 deterministic 设置；bench det off 仅用于性能、正确性用 det on 对照 |
| R5 | down 修改预算使 atomicAdd 顺序变化 → det off 时结果可能最后一位不同；被误认为“GES 改精度”或“bug” | 中 / 中 | 文档/实现明确：det off 的 down 本来就非确定；det on 用固定顺序内核；测试分 tolerance/bitwise；不宣称跨预算 bitwise（det off） |
| R6 | NVML：库缺失/版本不匹配/权限/多 GPU 索引映射、采样噪声、板卡功率含其它功耗、P×t 估计偏差、采样本身增加 host 开销 | 中高 / 中 | 动态加载、失败回退并记录；只在 Energy/显式 energy 时开启；报告标注 estimated/N-A；不把 P×t 叫真实积分；多卡先限单卡默认；后续 total_energy/背景采样校正 |
| R7 | 低预算下 SM 利用率极低（lo=n_slots=8 CTA）、延迟大幅上升；Energy 控制器下探反而提高 J/token | 中 / 中 | Balanced wave-align 提高下界（q=28）；Energy 不 wave-align 但受 lo=n_slots；bench 扫 `ges_credit` 找有效区；不把“最低功率”当“最优能耗”；必要时后续配置下界（新键需走配置流程，不擅自加） |
| R8 | 将 `all_idx` 当 expert id / 残留 override / 双调 end_layer / B 与 A 混淆 → 调度错误、越界或统计失真 | 中 / 高（一旦发生就是 bug） | §10.2–10.3；单测/集成覆盖；P0 检查 `A.credit_total==Cgu`；expert id 边界测试；`set_credit_override(0)` guard |
| R9 | 历史/需求中 “GES 必须用 Tensor Core / 按优先级抢占 / 回收权重 / 物理隔离” 等期望超出可实现范围 | 中 / 高（期望管理） | §1.4、§2.2–2.3、§14 反复澄清；PART 3.5 的 MMA/FP16 等不在本 MVP；不写虚假完成声明 |
| R10 | 报告/帮助/文档承诺超过实现（当前 WIP 已发生）；数字被错误引用（把示意当实测） | 中 / 中 | P0 统一帮助文本与字段；文档全文标注状态；bench 前无实测数字；报告只从实际计数器生成 |
| R11 | 构建遗漏新源文件/ NVRTC 编译时间增加/Off 也编译 GES 内核 | 中 / 低–中 | §10.8 待确认；构建测试；若启动开销明显则拆分独立 NVRTC 模块（P2） |
| R12 | serve 生命周期、跨请求状态延续、报告在 serve 下不写；Shutdown 路径不唯一 | 中 / 低–中 | MVP bench 仅 run；P1 验证 serve 优雅停机；文档说明状态跨请求；按请求 reset 列为后续 |
| R13 | 只覆盖部分层（35B 只有约 8 层 GPU 常驻）却被拿来报“整模型省电 X%” | 中 / 中 | `coverage` 字段；bench 分离 GES 层/端到端；报告注明占比；不接受只挑局部指标 |
| R14 | 新内核/算法未经 sanitizer、块/整数边界未覆盖（奇数 inter、tiles=1） | 中 / 中 | §11.2 补类型/形状/边界；可用的 Compute Sanitizer；parity 先于性能 |
| R15 | 线程模型：未来异步 agent 线程/后台 NVML 线程导致数据竞争或 DLL 重入问题 | 低–中 / 中 | 当前单线程明确；Core 非线程安全；NVML 不跨线程共用；后续加锁或每线程实例 |
| R16 | Windows 上 `std::llround`/浮点大小端、驱动差异、WDDM 行为导致不同机器结果不同 | 低–中 / 中 | 固定公式/确定性整数化；本机 3060 验证；不声称跨 GPU 通用；记录驱动/硬件 |

---

## 14. 非目标、诚实边界与“何时算完成”

### 14.1 明确不声称（任何文档/日志/报告/提交信息都不得暗示）

1. “GES 实现了物理 Tensor Core 隔离/独占” —— 没有。它只发 CTA 预算；SM/TC 分配由硬件调度器决定。
2. “GES 跳过专家计算/只算一部分专家/更低的量化/更少的 top-k” —— 没有。所有被路由到的槽位都完整计算每一行；不改变精度、权重、路由。
3. “GES 回收专家权重/显存以省内存” —— 没有。回收的是本层未用预算计数；不触碰权重。
4. “GES 会自动把 GPU 时钟/功耗墙调到最优/自动 warming 保频” —— 没有。不控制时钟/功耗墙；clock-warming 需求未评估。
5. “GES 在 prefill / 多 token / device-route / CUDA Graph 内生效” —— MVP 没有；只在 host 路由、单 token decode、整层 GPU、非图捕获的融合分支。
6. “GES 默认开启/已经带来提速或省电” —— 默认 off；无模型级实测结果前不写收益数字。旧 GES 的历史数字不能当新 GES 的结果。
7. “报告里的 energy_j = 端到端 J/token，或 P×t 是精确积分” —— 报告里的 energy 是 GES 采样窗口的估计（P×t 更只是近似）；端到端由 bench 独立测量并注明噪声/窗口。
8. “NVML 的 sm_util/功率 等同 Tensor Core 利用率/能效” —— 不；缺的指标写 N/A。
9. “GES 按专家优先级抢占/按 FLOPs 调度已经工作” —— 当前 runner 未接 `expert_priority`，调度按 slot demand + 可选 priority/aging，估算器的 FLOPs 不进入分配；MVP 的 n=1 等分退化见 §1.3。
10. “所有 PART（含 3.5 Tensor Core Executor 的全部 MMA 类型、按专家预热、执行策略/频率控制）均已实现” —— 没有；§2.3 已列边界，PART 3.5 只复用现有量化 GEMV 路径。

### 14.2 诚实的能力边界（一句话版）

本设计能做到的是：**在现役融合 decode 的两个 kernel 上，按专家槽位限制本层实际工作的 CTA 数（每槽 1..tiles），保证所有行仍被精确计算；用纯逻辑调度器在 [每槽 1, 满 tiles] 之间分配/回收预算；用 event 计时与 NVML 功率做可解释、可回退的反馈；默认 off 逐位不变；所有决策有日志/报告。** 它不能做到的是：把计算搬到别的专家、改变硬件并行单元、降低权重量、精确测量每层能耗或 Tensor Core 利用率、在预填充/多 token/图内/device-route 下工作、保证收益。

### 14.3 完成定义（Definition of Done）与当前差距

- 设计文档（本文）完成并评审；
- P0 八项全部落地并通过 §11 的 I1/I2（off 等价、前置条件可见）、内核 parity（全部支持类型/边界）、单测（两套预算/wave/回退）、Energy 回退负向；
- P1 的 benchmark 按 §11.5 完成并归档；是否启用默认/是否保留任何 GES 功能由实测结果决定，若无可证实收益，保持默认 off 并如实报告；
- [当前差距] WIP 已具备：kernel 变体、Core、Energy 封装、host 路由 + det off 的基本 GES 集成、5 个配置键、部分单测通过。WIP 尚未具备：两套预算 B、det gate-only、按需计时、Energy 显式 fallback、报告 schema、wave-align、延迟 drain/async 上传、bench 工具与任何模型级结果。

---

## 附录 A：源码位置与快速索引（2026-12-18 快照）

| 主题 | 位置 |
|---|---|
| 旧 GES 原型负结果 | `engine/docs/GES-DESIGN.md`、`engine/docs/GES-ROTATION-DESIGN.md` |
| Phase 0 审计（旧数字、模型、红线） | `engine/docs/GES-PHASE0-AUDIT.md` |
| Core 公共 API / 实现 | `engine/include/engine/ges.h`、`engine/src/ges.cpp`（估算 41-72；调度 159-286；aging/统计 288-337；Controller 342-417；JSON 422-447） |
| 新内核（kMoeFused 末尾） | `engine/include/engine/kernels.h`：`moe_gateup_silu_ges`、`moe_down_scatter_ges`（约 64 行） |
| runner 集成（WIP） | `engine/src/runner.cpp`：`ges_init` 1688-1726、`ges_write_report` 1729-1752、`k_moegateup_ges_`/`k_modeown_ges_` 710-711、GES 分支 4493-4683、`can_fuse` 4434-4435；GES 成员 `engine/include/engine/runner.h` 809-841 |
| 配置键 | `engine/src/config.cpp`：ges_* 209-235；dev_route 202；deterministic 329-335；`deterministic_mode()` 1260+ |
| 既有审计 sync 点 | `runner.cpp`：host 路由 router D2H sync ~4091-4092；`forward_impl` logits sync ~3596-3599 |
| 单测/内核测 | `engine/tests/test_ges_core.cpp`（15 组/73 检查通过）、`test_ges_kernel.cpp`、`test_ges_energy.cpp` |
| bench（[目标] 未创建） | `engine/tools/ges_bench.py`（或 `engine/tools/`；不修改 runner；等 lead 集成稳定） |
| 需求原文 | `C:\Users\32040\Desktop\提示词.txt`（PART 3 组件、PART 8 四配置、PART 10 铁律、PART 11 交付物） |

## 附录 B：术语

| 术语 | 含义 |
|---|---|
| GES | GPU Energy Super（本文），非旧 Grouped Expert Splitting |
| slot（槽位） | 一个 `(token, expert)` 路由结果在 kernel 里的 `blockIdx.y` 维度；`all_idx[slot]` 是 token，`slot_expert[slot]` 是专家 |
| tiles | gate/up：`ceil(inter/8)`；down：`ceil(hidden/8)`；每个 CTA 的 256 线程 = 8 warps，一 warp 一行 |
| 满预算 | 每槽 budget = tiles；Performance 模式使用 |
| 信用 C | 本层 gate/up 的总 CTA 预算；down 另有 C_dn；不是 SM 数/瓦数 |
| A / B（Allocation） | A=gate/up 的 `schedule` 结果；B=down 的 `schedule` 结果（两个 tiles）；不要把 B 与配置 “B — Static” 混淆（配置 B 用大写粗体/上下文区分） |
| C_gu / C_dn | 两套总信用；C_dn=clamp(round(C_gu×T_dn/T_gu), n_slots, n_slots×T_dn) |
| 回收（reclaim） | 仅指未用预算/信用计数的统计与释放；不回收权重/显存 |
| 带宽 bound / 估算 bound | `estimate_work` 的启发式字段，不参与调度，不代表真实瓶颈结论 |
| effective mode / fallback | 请求的模式与实际生效模式；NVML 不可用使 Energy→Balanced 等 |
