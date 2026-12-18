# GES — GPU Energy Super · Phase 0 架构审计

| 项 | 值 |
|---|---|
| 审计日期 | 2026-12-18（Asia/Shanghai） |
| 审计对象 | `engine/`，git 仓库 `local-llm-cuda`，`HEAD ff4e169`（v0.1.14，"fix: v0.1.14 five defects …"） |
| 审计方式 | 只读源码（`git grep … HEAD`、阅读 HEAD 文件）；`build/engine.exe info` 只解析 GGUF 头；**未运行推理或基准** |
| 证据约定 | 路径相对 `engine/`；行号以 `HEAD ff4e169` 为准（`git grep` 带 `HEAD:` 前缀）。【实测】= 本次命令实测；【文档】= 仓库既有文档/测试中记录的历史实测，本次未复跑；【推断】= 未验证的工程判断 |

> 重要：审计期间工作树有其他协作者正在进行的 GES 改动（`include/engine/kernels.h`、`src/config.cpp` 已改，`ges.h/ges.cpp/ges_energy.*` 等未跟踪）。本文只审计 **HEAD**，并发改动见附录 A，不混入结论。

---

## 0. 摘要（TL;DR）

### 0.1 现状有什么

- **一条成熟、已产品化的融合 decode MoE 路径**：host 路由 + 两个内核 `moe_gateup_silu` / `moe_down_scatter`（`include/engine/kernels.h:2223`、`:2240`；调用见 `src/runner.cpp:4362-4454`）。设计文档记录的实测：融合对（C 路径）**178.6 µs/层**，旧逐专家 GEMV 链（A 路径）476.4 µs/层，约 **2.67×** 差距（【文档】`docs/GES-DESIGN.md`）。
- 一套"按形状选择 GEMV 变体"的纯函数（`src/kernel_select.cpp:167-298`）、Q4_K 的 t4 decode/prefill 内核（`include/engine/q4km_kernels.h:108`、`:167`）、opt-in 的 device-route（`runner.cpp:4468-4612`）、grouped prefill（opt-in，`runner.cpp:4620-4628`）、层/整图 CUDA graph、`moe_offload` 热/温专家缓存（`src/moe_offload.cpp`）、专家选择 trace（`runner.cpp:47-166`）与多种 profiler 开关。
- 两个真实 MoE 模型在本机可做基准（见 §7）。

### 0.2 缺什么

- **没有任何 per-expert / per-slot 的可调"算力预算"**：所有融合内核的 grid、block、每 warp 行数、topk 都是启动时按模型形状写死的（§3.2）。所谓"调度"目前只有 **内存放置（placement）/offload 缓存/流重叠** 和 grid.y 分块，不是"给专家分 CTA"。
- **引擎内没有任何功率/能耗/温度采样**（§4）：`nvml/power/energy/joule` 在 `src/`、`include/` 无功能性命中；只有独立工具 `tools/measure_utilization.cpp` 动态加载 `nvml.dll`。
- 没有任何反馈控制器/credit 账本；没有 GES 纯逻辑核心（HEAD 中不存在 `ges.*`）。
- 历史 GES 原型（Grouped Expert Splitting / rotation）**全部是负结果**：GES 融合内核 424.1 µs vs 现役 C 178.6 µs（2.38× 更慢）；即使扫参数 ctas=7 仍 199.8 µs > 178.6 µs；per-token prefill 比 q4km GEMM 慢 18.9×；层间流式受 H2D 带宽（3.9–6.4 GB/s）限制，540 MiB/token 要 88–144 ms，远差于 45.35 ms/token。**不得把旧原型包装成加速结论**（§0.4、§2.6）。

### 0.3 推荐切入点（按推荐顺序）

1. **P1 · 遥测 + 配置开关（低风险，先行）**：在 `forward` 的 token 边界、`run_pipeline` 的层循环、`run_moe` 的 MoE 区块插入无侵入统计；复用现有 `prof_acc` / `expert_trace` / `ENGINE_KPROF` 的成熟模式；新增默认关闭的 GES 配置项。**没有它，任何"调度收益"都无法归因**（`提示词.txt` 铁律 10、15）。
2. **P2 · GES 纯逻辑核心（离线、可单测）**：profiler（读专家 trace）/ estimator（从形状与实测点建模）/ credit scheduler（预算分配策略，纯函数）做成独立模块，用 `build.sh` 现有单文件测试模式验收。风险最低，产出可复核的"决策"，但不改性能。
3. **P3 · 融合 decode per-slot CTA 预算 + grid-stride 内核变体（有条件推荐，先当实验）**：这是唯一能真正改变 GPU 侧资源分配的 GES 落点。**但必须诚实评估**：decode n=1 时 topk 个槽位的工作量完全相同（§3.3），预算只能"节流"不能"再平衡"；既有 ctas 扫描已显示减少每专家 CTA 数会变慢。因此它的定位应是 **Phase 1 的"可观测动态预算"载体 + Energy/Balanced 模式的节流执行器**，不应预设吞吐收益。真正存在可再平衡不均衡的是 **prefill 的 grouped / per-expert 路径**（每专家 token 数不等，`runner.cpp:4154-4157`、`:4631-4637`），若要"调度求收益"，应把 prefill grouped 列为后续候选（P3b）。

### 0.4 红线（不得做）

- **不得每专家建 CUDA context / stream 做物理隔离**（context 切换/WDDM 开销、无真实隔离，`提示词.txt` 铁律 3；GES 逻辑资源定义明确"不声称 CTA 独占 Tensor Core"）。
- 不得跳过计算、降精度、换量化、改 topk 或丢 token 来"省电"（铁律 4、5、8）。
- **CUDA graph 捕获期不得 host 同步 / D2H / 阻塞分配**：现有代码已有硬约束（`runner.cpp:4362` `can_fuse` 排除 `layer_graph_mode_`；`:4470` 捕获期强制 device route；`:3960-3963`、`:3997-3999` 捕获相关代码排除 `ENGINE_PROFILE/KPROF`）。
- 不得把 "CTA budget" 说成"N 个 CTA = 独占 N 个 SM/TC"（铁律 3）。
- 未做正确性/性能/稳定性测试前不得称 production-ready（铁律 15）；默认 off 必须与基线一致（§6）。
- 不得重复 GES 设计文档里"现役 C 路径已贴带宽"这种**与同文档数字矛盾**的表述（实测 178.6 µs 对文档自己给出的 360 GB/s 下界 39.3 µs 是 4.5×，见 §2.6 备注）。

---

## 1. 基线与已实测数字

### 1.1 仓库/硬件/内存【实测】

| 项 | 值 | 来源命令/出处 |
|---|---|---|
| 仓库/版本 | `ff4e169`，v0.1.14；`git status` 审计开始时有 2 个 png 改动 + `tools/retire_legacy_kv.py` 未跟踪（非本次改动） | `git rev-parse HEAD`、`git log -1`、`git status --short` |
| GPU | NVIDIA GeForce RTX 3060，12288 MiB，驱动 621.47 | `nvidia-smi` |
| 算力 | 28 SM（RTX 3060 规格；SM 数用于估算占用） | 设备规格/`cuda::init` |
| 功耗上限 | `power.limit = 170.00 W`，`max power limit = 170.00 W`；采样时 `power.draw = 18.19 W`、44.34 °C、利用率 45 %（空闲起伏） | `nvidia-smi --query-gpu=power.limit,power.max_limit,power.draw,temperature.gpu,utilization.gpu --format=csv` |
| 显存 | 总 12288 MiB，空闲 11043 MiB | `nvidia-smi` |
| 系统内存 | 总 33,469,428 KB ≈ 31.92 GiB；空闲 19,960,520 KB ≈ 19.03 GiB | `Get-CimInstance Win32_OperatingSystem`（TotalVisibleMemorySize / FreePhysicalMemory） |
| NVML 库 | `C:\Windows\System32\nvml.dll` 存在，**1,561,832 B ≈ 1.56 MB**，mtime 2026-11-29 | `Get-Item C:\Windows\System32\nvml.dll \| Format-List Length,LastWriteTime` |
| CUDA 运行时 | `cudaRuntimeGetVersion` → 12090；NVRTC 句柄动态加载 | `src/cuda.cpp:301`（读值） |

> 以上是**审计时**的瞬时值；内存/显存会随其他进程变化。历史文档里的"可用内存 0.42 GiB"是轮换实验时的状态（`docs/GES-ROTATION-DESIGN.md`），**不是现状**，引用时要注明。

### 1.2 本次未复跑但可引用的历史实测（【文档】）

| 项目 | 数值 | 出处 |
|---|---|---|
| decode n=1 每层，A/B/C/D 四路径 | A 476.4 / B 438.3 / C **178.6** / D 424.1 µs | `docs/GES-DESIGN.md`（GES 原型实测表） |
| 原型 D（ctas 扫描） | ctas=1: 1339；2: 720.8；3: 396.0；4: 319.0；7: 199.8 µs（仍 > C 178.6） | 同上 |
| prefill n=256 | q4km GEMM ×8 = 5352.2 µs/batch；GES per-token = 101,113.4 µs（18.9× 更慢） | 同上 |
| rotation intra-layer（R8/R4/R2/R1） | R8 469.1 µs ≈ D（1.04×）；R4 2.05×、R2 3.39×、R1 6.94× 更慢；C 183.0 µs | `docs/GES-ROTATION-DESIGN.md`（t18） |
| 跨层专家双缓冲 | S=2 重叠后 4652.8→3006.6 µs（−35%），但 H2D 3.9–6.4 GB/s → 540 MiB/token 需 88.3–144.3 ms；磁盘 1.29 GB/s → 440.3 ms；理论 12 GB/s → 47.2 ms ≈ 持平 | 同上 |
| 现役整模型 decode | ~45.35 ms/token；~471 MB/token 的文件读取；40 层全流式 540 MiB | `docs/GES-DESIGN.md` |
| 40 层 MoE 放置 | 8 层 GPU 常驻 / 31 层 CPU（设计文档记录，未复核；余 1 层未说明） | `docs/GES-DESIGN.md` |
| 模型规模（Huihui 35B-A3B） | 40 层，hidden 2048，expert_inter 512，ne 256，topk 8，shared 1；单个专家 3×589,824 B = 1.69 MiB | 同上 + §7.2 本次 `info` 复核 |

---

## 2. 现有 GPU / MoE 执行路径地图

### 2.1 调用链（decode，一次 token）

```
main decode loop (src/main.cpp:1521-1536)
  └─ DenseRunner::forward (runner.cpp:3267)                ← token 计时起点 3318
      └─ run_pipeline (3095)                                 ← 层循环 3106 起
          └─ run_layer (2729) → run_layer_body (2797)
              ├─ attention / norms / residual（本文略）
              └─ run_moe (3746)
                  ├─ ① router logits: cublas GEMM 或 router_gemm 内核 (3760-3779)
                  ├─ ② host 路由（默认）: D2H + softmax/sigmoid + top-k + 归一化 (4019-4052)
                  ├─ ③ shared expert block（有则必有）(3823-3929)
                  ├─ ④ GPU 专家，三选一：
                  │      a) 融合 decode 对 (4362-4454)         ← 默认 decode 快路径
                  │      b) device-route 对 (4468-4612)        ← opt-in / 图捕获期
                  │      c) 逐专家循环 (4631-…) 或 grouped prefill (4620-4628)
                  ├─ ⑤ CPU 专家：cpu::moe_forward_mt / host 批量 (4295-4322, 4653-…)
                  └─ ⑥ 残差 tail add / add3 (4957-4972)
```

- `run_moe` 返回于 5004。`expert_trace`（`runner.cpp:47-166`）在 4528-4542 等处对 device route 也计数。
- 层循环结束后还有 final norm + lm_head；`run_pipeline` 内**不 host 同步**（3094 注释，图可捕获）。`forward` 结束时取 logits / argmax（main.cpp 1522-1529）。

### 2.2 host 路由 vs device 路由

| 维度 | host 路由（默认） | device 路由（`ENGINE_DEV_ROUTE` / 图模式 / `dev_route_default_`） |
|---|---|---|
| logits 计算 | `cublas::gemm_f32_nt`（3765-3779，除非 `ENGINE_ROUTER_KERNEL` 或 `layer_graph_`/`layer_graph_mode_` 时用 `router_gemm`） | 同一套 logits；`moe_route` 内核直接在 GPU 上做 softmax/sigmoid→topk→归一化 |
| 同步 | `dl_routing` 时 `cuda::stream_sync()`（4020）+ D2H（4021），host 上 `partial_sort` 选 topk（4030-4051） | **无 host 同步**（4610 返回） |
| topk 结果 | host `std::vector` 路由表（4026-4051），再组 `all_idx/all_w/exp_off`（约 4100-4160） | 设备侧 `slot_exp_ / slot_tok_ / slot_w_`（4494-4517） |
| 启用条件 | 默认 | `dev_route_env && !expert_trace_on() && gpu_n_dr==ne && device_route_supported(ne) && L.all_ptr_idx>=0 && k_moeroute_ && n_tokens<=8`（4474-4475）；ne≤4096（`include/engine/runner.h:23-25`） |
| 数值状态 | 基线 | **注释明说：真实 Q4_K/Q5_K 专家上与 host 路径数值有差异，Q8_0 fixture 通过；因此默认关闭**（4457-4460） |
| 路由内核启动 | — | `moe_route`：grid=(n_tokens,1,1)，block=32，动态共享内存 `ne*4` 字节（`runner.cpp:4516-4517`；内核 `kernels.h:2257-2302`，`extern __shared__`，用单线程选取、避免 VLA） |
| gate/up 内核算子 | `moe_gateup_silu`（1 行/warp） | `moe_gateup_silu_dev`（4 行/warp，`qrows4_t`） |
| gate/up grid | `((expert_inter_+7)/8, chunk, 1)`，block 256（4430） | `((expert_inter_+31)/32, chunk, 1)`，block 256（4566）；4 行/warp×8 warp=32 行/CTA |
| down 内核算子 | `moe_down_scatter`（1 行/warp）或 det 变体 | `moe_down_scatter_dev`（qrows4）或 `moe_down_scatter_dev_det` |
| down grid | `((hidden_+7)/8, chunk, 1)`，256（4447）；det：`((hidden_+7)/8, chunk/topk,1)`（4443） | `((hidden_+31)/32, chunk,1)`，256（4585）；det：`((hidden_+31)/32, chunk/topk,1)`（4581） |
| 图捕获 | 不走 host 路由：`can_fuse` 显式排除 `layer_graph_mode_`（4362），图内 MoE 改走 device route | 捕获期强制 device route（`layer_graph_ || layer_graph_mode_`，4470）；避免 sync |
| 代码 | 4362-4454、4620-… | 4468-4612 |

> 注：`can_fuse` 要求 `!layer_graph_mode_`，但 `layer_graph_` 下 `dev_route_env` 为真 → 在图捕获模式下走 device route（4468-4475），这也是图内不能有 host 路由同步的原因。具体捕获/重放状态机见 `runner.cpp:2729-2751` 与 `cfg` 的 `layer_graph*` 键。

### 2.3 融合 decode 路径（`can_fuse`，GES 最可能落点）

**条件**（`runner.cpp:4361-4363`）：

```cpp
const bool fused_env = !no_moe_fused_;                      // 环境/配置禁用
const bool can_fuse = fused_env && !layer_graph_mode_ && n_tokens == 1 &&
                       gpu_n == ne && !L.q_experts.empty() && !all_idx.empty();
```

即：**仅 decode 单 token、本层全部专家都在 GPU、融合未禁用**。`all_idx` 是 router 选中的专家列表（host 路由）。对 n_tokens=1，`nact = all_idx.size()` 恰为 topk（4380-4395 按 `exp_off` 摊平，每个活跃专家 1 个 slot）。

**内核语义**（`include/engine/kernels.h`）：

| 内核 | 行 | 语义 |
|---|---|---|
| `moe_gateup_silu` | 2223-2237 | `slot=blockIdx.y`；`warp=threadIdx.x>>5`；`row=blockIdx.x*8+warp`；`if (row>=inter) return;` `xr = x + idx[slot]*hidden`；`g = warp_reduce(qrow_t(type_g, gptrs[slot], row, xr, hidden, lane))`；u 同理；`lane==0` 写 `act[slot*inter+row] = (g/(1+expf(-g)))*u`（SiLU(g)·u）。 |
| `moe_down_scatter` | 2240-2253 | `slot=blockIdx.y`；`row=blockIdx.x*8+warp`；`if (row>=hidden) return;` `v=warp_reduce(qrow_t(type_d, dptrs[slot], row, act+slot*inter, inter, lane))`；`lane==0` 做 `atomicAdd(&xout[idx[slot]*hidden+row], wts[slot]*v)`。 |
| `moe_down_scatter_det` | 2361-2379 | 确定性：每 token 一个 block（`blockIdx.y=tok`），把该 token 的 topk 个 slot 在同一线程内串行累加后**只写一次** `xout[idx[slot]*hidden+row]`。 |

- **行切分**：`qrow_t` 在 2213-2220（按 type 分派 `qrow_dot<T>` 模板，1984-2093；T：0=Q4_K、1=Q5_K、2=Q6_K、3=Q8_0、4=Q5_1）。`qrow_t` 每次由 32 个 lane 协作算 1 行：Q4_K/Q5_K 每 lane 8 个元素（256 元素/迭代），Q6_K 每 lane 2 个 128-子块，Q8_0/Q5_1 每 lane 1 个 32 元素块。`warp_reduce` 用 `__shfl_xor_sync`（2095-2098）。
- **启动形状**（`runner.cpp`）：gate/up `grid=((expert_inter_+7)/8, chunk, 1)`、`block=256`（4430）；down `grid=((hidden_+7)/8, chunk, 1)`、`block=256`（4447）；det_down 时 down 的 `grid.y=chunk/topk`（4443），并在参数末尾多传 `tk=topk`。`chunk` 来自 `slots_per_launch` 分块（4416-4420）：det 路径取 "topk 倍数且 ≤ `moe_slots_per_launch(topk)`"；非 det 取 `moe_slots_per_launch(1)`（=65535，见 `runner.cpp:192-197`）。decode n=1 时 `nact=topk`（≤8）→ 单次 launch，`chunk=nact`。
- **指针表/scratch**：每个 slot 存 gate/up/down 三个专家指针（8 B 各，4397-4407 上传；4494 等用 `cuda::Buffer`）；`moe_gact_` 大小 `nact*expert_inter*4`。
- **`zero_fill`**：`kernels.h:2304-2308`（grid-stride）。设计文档把 C 路径计为 3 个 launch（zero + gateup + down）；本文在 4378-4454 的融合分支内未看到 zero launch，**推测在更早的路由后已清零 `xout_`**（推断，未逐行核验 4160-4360 段）。
- **数值口径**：`moe_gateup_silu`/`moe_down_scatter` 与逐专家 GEMV 链**不是逐位相同**（累加顺序/原子加顺序不同）。`docs/GES-DESIGN.md` 记录 GES 原型 rel_l2 6.5e-8；现役 C 与 A 的差异未在本次实测。

### 2.4 device-route 变体语义（`kernels.h:2310-2408`）

- `moe_gateup_silu_dev`（2310-2333）：`slot=blockIdx.y`，`e=slot_exp[slot]`，`xr=x+slot_tok[slot]*hidden`；每 warp 用 `qrows4_t`（`qrows4` 的 4 行版本，2101-2211）一次读 4 行权重并复用 x 的加载；每行 warp_reduce 后写 `act[slot*inter+row0+r] = silu(g)*u`；`row0=((blockIdx.x*(blockDim.x>>5)+warp)*4)`。
- `moe_down_scatter_dev`（2335-2356）：同结构；对 `xout[slot_tok[slot]*hidden+row0+r]` 做 `atomicAdd(slot_w[slot]*v)`（按 token，不是按 slot 行）。
- `moe_down_scatter_dev_det`（2381-2408）：每 token 一个 block 串行累加 topk 个 slot。
- `type_id` 仅识别 Q4_K/Q5_K/Q6_K/Q8_0/Q5_1（4476-4483），其它类型 `-1` → 不进 device route，回落 host 路径。
- 注：device route 在 `n_tokens<=8` 时每个 (token,expert) 是一个 slot，**每个 slot 的工作量仍是固定的 inter/hidden 行**——负载不均由 slot 数体现，而是由 slot 数（n_tokens×topk）与每 slot 固定行数决定。

### 2.5 其余 MoE 路径

- **逐专家循环（默认非融合回退）**：`runner.cpp:4631` 起 `for e in [0, expert_loop_end)`；`ti/tw` 取 `all_idx` 的 `exp_off[e]..exp_off[e+1]`（4632-4637，`m` 可随专家不同）；GPU 专家走 gather/matmul/silu/down/scatter（4800-4845）；CPU 专家走 `cpu::moe_forward_mt`（4734 起）或 `cpu_moe_batch` 批量路径（4295-4322）。`exp_off` 构建于 4154-4157。
- **grouped prefill（opt-in）**：`ENGINE_MOE_GROUPED=1`，`n_tokens>8 && gpu_n==ne && !any_cpu_pre && !fused_done && k_moe_gather_f16_ && grouped_prefill_supported(L)`（4624-4627）→ `grouped_prefill_moe(layer, n_tokens, exp_off, d_idx_base, d_w_base)`（4628）；一次 gather + 批量 dequant + grouped GEMM。**这是唯一按"每专家 token 数 m"成组计算的路径**，组大小 m 随路由变化。
- **`moe_offload`（默认 off）**：`runner.cpp:3595-3707` 构建；`MoeOffloadRuntime`（`include/engine/moe_offload.h`；实现 `src/moe_offload.cpp`）是 hot/warm 两级专家 LRU 缓存 + 页锁定 staging + 基于 trace 的预取。**文件驱动**：`register_expert_source(path, offset, bytes)`（`moe_offload.cpp:402-437`）只登记 mmap/文件的段描述符，不在加载时读取或常驻（435 注释）；`acquire(layer, e, allow_async)` 时按需 copy-in（456-492）；`prefetch_next_layer` 在每层路由后调用（runner 4083-4094）；`release` 以 `cuda::Event` 记录最后引用（494-511）。`runner.cpp:4110-4117` 仅 Q4_K/Q5_K/Q6_K/Q8_0 可 offload；`offload_expert` lambda 在 4189-4287（acquire 4196、gather 4247、gate/up 4249-4250、silu 4257、down 4259、scatter 4267）。
- **CPU 路径**：`cpu::moe_forward_mt`（4322 附近）；`cpu_moe_batch` 配置（4295）。共享专家 `run_shared_block`（3823-3929）。

### 2.6 量化格式与各格式走的 kernel

| 格式 | decode 融合 / device route | 逐专家 decode GEMV（`gemv_typed`） | prefill |
|---|---|---|---|
| Q4_K | `qrow_t<0>`；t4 `q4km_gemv_decode`/`q4km_gemm_prefill` 也可（另开） | `gemv_q4k` 家族 + kernel_select 的 `Q4K_X4`/`Q4K` 等 | f32 cuBLAS 反量化；`q4km_prefill`（opt-in，仅 Q4_K，n_in%256==0，n_tokens>1，grid ((N+63)/64,(M+63)/64)，block 128，`runner.cpp:5287-5302`）；fp16 路径若 `prefill_f16_`（5303-5316） |
| Q5_K | `qrow_t<1>` | `Q5K_X4`/`Q5K`，dp4a 变体 `Q5K_DP4A(_S)` 默认开 | f32 反量化 cuBLAS |
| Q6_K | `qrow_t<2>` | `Q6K*`（dp4a 默认开，自动 split-K 2/4，n_out≤4096） | 同上 |
| Q8_0 | `qrow_t<3>` | `Q80*`（小 n_out 走 `Q80_TINY_SK` split-K） | 同上 |
| Q5_1 | `qrow_t<4>`（融合可用，`type_id=4`） | **无专用 GEMV**，`gemv_typed` 回落 dequant+gemv；`kernel_select` 返回 `kNone`（`kernel_select.cpp:172-176`；runner 5237-5240 的报错列出支持集合） | 同上 |
| Q5_0 | 不在 type_id（0…4）内 → 不走融合/device route | 有专用 `Q50*` GEMV（`kernel_select.cpp:255-... `） | f32 cuBLAS |
| 其它（F32/F16 等） | 回落逐专家路径 | 相应 `gemv_typed` | f32 cuBLAS |

- **GEMV 选择器**：`choose_gemv` 纯函数（`include/engine/kernel_select.h:95-96`，`src/kernel_select.cpp:167-298`），按 `n_in/n_out/type` 选 26 种 plan 之一；`--print-config` / `RUNNER_DEBUG=1` 可看决定（`kernel_select.h` 顶部注释；`kernel_select.cpp:17-43` plan 名表）。`gemv_plan_compatible` 112-165，override 解析 83-106。
- **q4km t4 内核**：`include/engine/q4km_kernels.h:108-149`（`q4km_gemv_decode`：1 warp/输出行，8 warps/block，每 lane 16 元素/superblock，2× 展开，n_in%256==0）；`:167-305`（`q4km_gemm_prefill`：BM=BN=BK=64，128 线程/4 warps，m16n8k16 mma fp16，K%256==0）。`runner.cpp:635` 组装进源码字符串，`:734-735` 取句柄；开关 `q4km_decode`/`q4km_prefill`（`runner.cpp:5840-5841`；`docs/CONFIG.md:148-149`：`q4km_prefill` 默认 false 实验性，`q4km_decode` 默认 true 约 1.3×）。
- **prefill GEMM 主路径**：非 q4km、非 f16 时反量化到 f32 后 cuBLAS（runner 5303 之后的 f16 / f32 cuBLAS 区段）。

**对"已贴带宽"的核对（审计意见）**：`docs/GES-DESIGN.md` 记录 C=178.6 µs/层、每层活跃 8 专家×1.69 MiB≈13.5 MiB，同时给出 360 GB/s 下界 39.3 µs。178.6 µs 是下界的 4.5×，离带宽上限尚远（实测有效 ~75.6 GB/s 口径见文档）。因此"现役 C 路径已贴带宽"不能作为继承结论；可以说的是"C 比 A/B/D 都快，且 D 的 ctas 扫描均未超过 C"。

### 2.7 layer CUDA graph 与整图（与 GES 落点直接相关）

- **显式层图**：`run_layer` 先置 `layer_graph_mode_ = layer_graph_`（`runner.cpp:2732-2733`）；仅当 `layer_graph_ && n_tokens==1` 且该层全 GPU 驻留（MoE 层要求 `L.q_experts.size() == n_expert*3`，2734-2735）时捕获：首次 `capture_begin` → `run_layer_body` → `capture_end` → `launch()`（2743-2751），之后就绪分支直接 `launch()`（2753）。`layer_graph_` 来自 `cfg.get_bool("layer_graph")`（5817）。
- **自动层图**：`layer_graph_auto_`（`cfg.get_bool("layer_graph_auto")`，5824）在 `n_tokens==1` 且 qwen35 形状合格（2763-2765）时启用：CPU 驻留 MoE 层只捕获 mixer/attention（`run_q35_attn_graph`，2789），GPU 驻留 MoE 层在 `dev_route_default_` 或 `ENGINE_DEV_ROUTE` 下可捕获整层（`run_gpu_layer_graph`，2787；条件 2780-2782），否则只捕获 attention。
- **整图**：`forward` 的 `n == 1 && use_graph_` 分支：未就绪则 `capture_begin` → `run_pipeline(1, …)` → `capture_end`，然后 `launch()`（3425-3434）。另有 MLA 注意力段图 `capture_mla_attn_graph`（6161-6171）。
- **关键耦合**：层图模式下 `can_fuse` 为假（4362）→ 图内 MoE 走 device route（4470 的 `layer_graph_ || layer_graph_mode_`）；捕获流里不能出现 host 路由的 D2H/同步。图重放走 `Graph::launch`（`cuda.cpp:641`），不再经过 `cuda::launch` 的 host 侧 launch 钩子，因此 `ENGINE_KPROF` 的逐内核计时对重放路径的覆盖需单独验证（3427 注释：捕获时录的 event 会成为图节点）。`[moe-prof]` 这类含 `cuda::sync` 的段在捕获相关代码中被显式排除（3960-3963、3997-3999）。

---

## 3. 现在的"资源调度"能力

### 3.1 已经是动态/可配置的

| 机制 | 位置 | 动态性 |
|---|---|---|
| grid.y slot 分块 | `runner.cpp:192-197`（`kMaxGridY=65535`，`slots_per_launch = 65535/topk`）；用于 4416-4420、4553-4556 | launch 时按 `nact` 分块，防止 grid.y 越界；**固定规则**，非策略 |
| deterministic 模式 | `runner.cpp:249-253`（`deterministic_`）；4415-4417、4440-4444；4552-4554、4578-4582 | 切换 down 内核为 `moe_down_scatter_det`/`_dev_det`，chunk 按 topk 对齐 |
| placement（层/专家驻留） | `--placement auto|gpu|split|ssd`（`src/main.cpp:567`）；planner `include/engine/placement.h`（`namespace placement` 35 起，`Decision decide(const Input&)` 120）、`src/planner.cpp`；adaptive placement `runner.cpp:5783-6090` 的 `[placement]` 日志；`gpu_n` 决定 `run_moe` 分支（4100-4103 等） | **按显存预算决定每层/专家放 GPU 还是 CPU**；是内存放置，不是算力预算；`ssd` 流式未实现（main.cpp/README：提示 not implemented；runner 47xx 有 SSD 相关但未启） |
| stream 重叠 | shared expert 双流（`runner.cpp:3997-4017`，`sh_stream_` 4006，事件 4008-4009）；clock warmer 独立流（`runner.cpp:5011-5029`，`kernels.h:2441`）；prefill 双流（`runner.cpp:6414-6415` `prefill_stream_copy_/main_`，配置 256-268，日志 5811-5815） | 运行时按"有 CPU 专家/有 CPU 专家层"等条件开启；可配 |
| shared expert | `run_shared_block`（3823-3929）；`moe_shared_gate`（kernels.h:1559）用于 qwen3.5 门控；有 shared 就必算 | 结构性，不按负载变 |
| `moe_offload` | hot/warm LRU + `PrefetchPredictor`（`moe_offload.h` 85 起、`moe_offload.cpp:21-31`）；prefetch_next_layer（runner 4083-4094） | 按历史路由频次预测/预取，默认关闭；仅常驻 GPU 之外的专家 |
| `ENGINE_KEEP_GPU_BUSY` clock warmer | 5010-5029；`kernels.h:2438-2445` 注释「Windows drops SM clock … halving MoE decode throughput」 | 二值开关，空闲空转保频；不是按需分配 |
| 专家 trace 选择 | `runner.cpp:47-166`；`ENGINE_EXPERT_TRACE` | 观测，不参与调度 |
| MTP | `runner.cpp:1142-1155` | **auto 默认关闭**：`[mtp] auto disabled: verify path is not token-equivalent yet … measured zh +24.6% / en +7.0% / repeat +5.0%`（1149-1155）；`On` 才提前加载；故当前默认调度里无 MTP 参与 |

### 3.2 静态写死的

- **融合 decode**：block 恒 256（8 warp）、gate/up 每 warp 1 行（CTA 8 行）、down 每 warp 1 行；grid 恒为 `((expert_inter_+7)/8, chunk)` / `((hidden_+7)/8, chunk)`（`runner.cpp:4430`、`:4447`；`kernels.h:2223-2253`）。所有槽位拿到同样的 grid.x。
- **device route**：block 256、每 warp 4 行（`qrows4_t`）、grid `((expert_inter_+31)/32, chunk)` 等（`runner.cpp:4566`、`:4581`、`:4585`；`kernels.h:2310-2408`）。
- **topk、n_expert、expert_inter**：来自模型 IR（`ir_.moe.n_expert_used`，4414；`expert_inter_`）。无任何按 token/按专家的 topk 或专家数调整。
- **shared expert 恒开**（有则 3823-3929）。
- **没有**：per-slot CTA 预算数组、credit 账本、反馈控制器、功率/温度输入、优先级/抢占、任何"给专家更多/更少 CTA"的运行期策略。`grep pebble` 在 `src/ include/ tools/ tests/ docs/` 无命中（本次实测）。
- 唯一带"预算"色彩的是显存放置（`--vram-margin` 等，`config.cpp` kDefs），与算力无关。

### 3.3 每层专家负载不均的来源

1. **decode n_tokens=1（融合路径）**：router topk 选出的**每个专家恰 1 个 slot**（`nact=all_idx.size()=topk`，4380-4395）；每 slot 的工作量固定为 `inter` 行 gate + `inter` 行 up + `hidden` 行 down，**完全相等**。→ 内核级的 per-slot 不均衡 ≈ 0；存在的差异只有：
   - 跨 token/层：**哪些专家被选中**（router 频率）、权重**驻留状态**（hot/warm/CPU/GPU）不同 → 跨层延迟与缓存命中率差异（offload 路径）；
   - 不同层的量化类型可能不同（gate/up/down 类型组合），影响单元工作耗时；
   - SM 分配与尾波（CTA 数 512 个 / 28 SM）带来的非确定性调度差异，不是"专家工作量"不均。
   **推论**：在 decode n=1 的融合路径上，per-slot CTA 预算**无法通过"再平衡"提速**，只能作为节流/能耗模式执行器（降低 CTA 数→可能降功率但通常增时延）。这与历史 ctas 扫描负结果一致（ctas=7 仍 199.8 vs C 178.6 µs）。
2. **prefill n_tokens>1**：路由后每专家 token 数 `m = exp_off[e+1]-exp_off[e]` 可变（`runner.cpp:4154-4157`、4632-4637）。**这是真正的可调度不均衡**：
   - 逐专家循环：`m` 不同 → 每组 GEMM 规模不同，但 GPU 端是 per-expert 调用，host 循环按固定顺序；小 m 专家可能权重读取主导（decode 式），大 m 专家是计算主导。
   - grouped prefill（opt-in，4624-4628）：按 `exp_off` 成组，组大小 m 变化（n=256、ne=256、topk=8 时平均 m≈8，分布近似 Binomial(256·8, 1/256) 均值 8 方差 ~7.8；【推断】实际受 router 偏好影响更偏）。
   - 注意：对 n_tokens≤8 的 device route，槽位按 (token,expert) 计，每槽仍等行数，`nact` 增或减，但不会因同专家多 token 而变重。
3. **跨层/跨 token 的 CPU↔GPU 放置**：`gpu_n` 由显存预算决定（`runner.cpp:4100-4103` 等），层间差距大（设计文档记 8 GPU / 31 CPU 层 → 约 45 ms/token 中绝大部分在 CPU 专家）；这不是"运行期负载均衡"，而是静态显存规划 + offload 缓存命中直接决定。
4. **offload hot/warm 容量**：`OffloadConfig.hot` 与 `moe_hot_mb_`/`moe_warm_mb_` 绑定；热点专家能否常驻决定该层延迟——属于缓存局部性，不是 CTA 调度。

---

## 4. 热量 / 能耗可观测性缺口

### 4.1 已存在

| 设施 | 位置 | 说明 / 限制 |
|---|---|---|
| `prof_acc`（`ENGINE_PROF_ACC`） | `runner.cpp:2649-2727`，dump 在 1679（析构） | 每 decode token 计时（仅 n_tokens==1，且跳过前 4 个 warm token，`warm_left=4` 可被 `ENGINE_PROF_ACC_SKIP` 覆盖，2651-2660）；字段：token_ms、pre_ms、pipe_ms、head_gpu_ms、head_copy_ms、layers_ms、cpu_ms、gpu_ms、gemv_ms、moe_ms、moe_pre_ms、moe_route_ms、moe_tail_ms、cpu_sync_ms、cpu_launch_ms、gpu_sync_ms、gpu_launch_ms …（2664-2669）；输出 `[acc] …`（2675-2726） |
| `[moe-prof]` | `runner.cpp:3876-3923`（shared 内）、`:4990-4992`（层尾） | 依赖 `ENGINE_PROFILE`，内含 `cuda::sync`，**会改变时序且不能用于图捕获** |
| `[layerms]` | `runner.cpp:3126-3134` | `ENGINE_DBG_LAYERMS`/`ENGINE_DBG_PREFILL_LAYERMS`：层耗时、sync、launch、host ms |
| `cuda::kprof`（`ENGINE_KPROF`） | `src/cuda.cpp:656-705`（`kprof_enable` 661-667、`kprof_register` 670-…）；`g_kprof_agg/names/pairs/events`（651-655）；`cuda::launch` 内每内核记 event（`cuda.cpp:765` 起的 launch 函数；372 行 register） | 内核级 GPU 计时聚合；事件在 launch 处，图重放路径不走（见下） |
| 专家 trace | `runner.cpp:47-166`；`kernels.h:2412-2418`（`expert_trace_topk`，atomic 直方图） | 每层每专家被选次数；device 路径 4528-4542 也计；合并 host/device；环境变量开启 |
| token/layer 计时点 | token：`runner.cpp:3318-3320`（`fwd_t_entry`、`acc_t_entry`、`tick_warm`），结束 3509-3548；`main.cpp:1521-1536`（`[time] prefill … decode … ms/token` 在 1535）；层：`run_pipeline` 3095-3115、`run_layer` 2729-2751 / `run_layer_body` 2797 | `std::chrono::steady_clock`；host 计时对图重放不适用 |
| NVML 外部采样 | `tools/measure_utilization.cpp`（动态加载 `nvml.dll`，44-46、79-111；功率 69、97-98、455-456，mW→W；timeline CSV，文件头 1-29）；`docs/tools/README.md:103-164` | 独立进程采样整个 GPU，**~1 s 平均**（README 147-150），无法归因到层/专家/token；未集成进引擎；`tools/run_utilization_suite.sh`、`utilization_report.py` 等配套 |

- **实测**：`git grep -n -i -E 'nvml|power|energy|joule' HEAD -- src/ include/` 在 `src/`、`include/` 仅命中注释（如 `kernels.h:2439` 的 "power state" 注释），**无任何功能性功率/能耗代码**；NVML 只在 `tools/measure_utilization.cpp`。
- `nvml.dll` 存在（1.56 MB）→ 引擎进程内可 `LoadLibrary` 动态取符号，不需要新链接依赖（与 measure_utilization 同法）。但**NVML 的可用计数、分辨率、在 3060/621.47 上的行为（总能耗计数器是否可得、采样粒度、WDDM 下是否受影响）尚未验证**。
- **没有任何温度/时钟采样**；`clock_warmer` 只是保频手段（kernels.h:2438-2445），无回读。

### 4.2 可插入监控的 runner 点

| 插入点 | 位置 | 能测什么 / 注意 |
|---|---|---|
| token 开始/结束 | `forward_impl` 3318-3320、3509-3548；`main.cpp:1521-1536` | 端到端 token 时延、prefill/decode 分段；与 `std::chrono` 现有字段同风格；**图重放时需用 event/NVML，而非 host 计时** |
| 层循环 | `run_pipeline` 3095-3115（每层调用 `run_layer` 于 3115；`acc_layers` 3144）；`run_layer` 2729-2751 | 层开始/结束时间戳；已有 `[layerms]` 打印可作模板 |
| MoE 区块 | `run_moe` 3746（进入）～5004（返回）；现有 `[moe-prof]` 3876-3923、4990-4992 | 路由/shared/GPU 专家/CPU 专家/ tail 的分段；**当前 prof 带 sync，不能进图** |
| 每次 kernel 启动后 | `cuda::launch`（`cuda.cpp:765`）或各 launch 点（4430/4447/4566/4585…） | kprof event 计时；能把"预算"与 GPU 耗时逐 kernel 对齐；注意图重放走 `Graph::launch`（`cuda.cpp:641`）不再经过 `cuda::launch`（见 runner 3427 注释） |
| 指针上传后 | 4405-4407（`moe_gp_/up_/dp_` upload；`cuda::Buffer::upload`） | 观测"预算数组"是否更新、更新代价（upload 的 host 侧耗时） |
| 退出/周期 | `~DenseRunner`（1679 的 `prof_acc::dump()` 处） | 汇总报告 JSON/文本输出（类似 `--print-config`/`GES_REPORT` 的落点） |
| 外部周期采样 | 进程外（measure_utilization 方式） | 总功率/能耗/温度；1 Hz 级别只能做整段基线，不能做 per-token 归因 |

---

## 5. 可落地切入点（含不做什么）

> 规则：每个切入点都必须能回答"决策是什么、在哪观测、如何证伪"。收益数字除注明【文档】者外均为未验证推断。

### P1 · 观测 + 配置开关（推荐先做）

- **形态**：先不动内核。加 `ges_*` 配置（默认关闭）与 P1 级别的分段计时/汇总报告；把"决策"所需输入（每层每专家选中次数、每层耗时、token 时间、可选 NVML 能源）写成机器可读记录，供 P2 回放与后续 A/B。
- **改动半径**：`src/config.cpp` 的 `kDefs`（照现有 `ges_*` 风格加默认关闭项）；`include/engine/runner.h` 私有字段；`src/runner.cpp` 的 `load_config_snapshot`（5840 区）、`run_moe`（3746 后分段计时）、`forward`（3318/3509）、`run_pipeline`（3095-3115）、析构汇总（1679）；`docs/CONFIG.md`。**不碰内核**。
- **为什么可行**：现有 `prof_acc`（2649-2727）、`[moe-prof]`（3876-3923/4990-4992）、`[layerms]`（3126-3134）、`ENGINE_KPROF`（cuda.cpp 656-705）、`ENGINE_EXPERT_TRACE`（47-166）已经把每层的 token/层/内核/MoE 分段和专家直方图都做出来了，新工作主要是汇总、报告、开关分层；且默认 off 时零改动路径。可对照 `docs/tools/README.md` 的外部 NVML 采样给总体能耗。
- **预期收益**：无直接速度收益；提供"决策可观测/可复现"（铁律 10）与后续 A/B 的唯一依据；可产出每层 prefill/decode 的分数基线、专家频次热图、per-kernel 时间占比。
- **风险**：① 加 sync 会改变时序/破坏图捕获 → 只在非捕获路径启用（参考 3960-3963、3997-3999 的排除条件）；② 每 token 打印/文件 I/O 会污染测量 → 汇总到关闭时一次输出；③ `prof_acc` 仅统计 n_tokens==1（2653-2660），prefill 需要别的口径。

### P2 · GES 纯逻辑核心模块（离线、可单测）

- **组成**：`WorkloadProfiler`（消费 `ENGINE_EXPERT_TRACE` 的 (layer,expert,count) 或路由数组）、`ComputeEstimator`（按形状给出字节/FLOPs 与时间估算，校准点用 §1.2 的实测值）、`CreditScheduler`（输入可用 CTA 总数、各 slot 需求/权重、模式，输出每 slot 预算向量；纯函数、可重放）。
- **改动半径**：新增 `include/engine/ges*.h` + `src/ges*.cpp` + `tests/test_ges_core.cpp`；`build.sh` 增加单文件测试目标（照 34-41 行 `bash build.sh test_ges_core.exe` 模式）。**不改 runner 行为**（或只读式挂接，默认 off）。
- **为什么可行**：仓库已有单文件测试/构建模式（build.sh）与 Muon/tiny 测试先例；纯逻辑核心不需要 GPU 就能跑，可先验证"给定 trace，分配是否比均分好/是否满足预算约束"；也为 Phase 1 的 credit 账本打底。`docs/GES-DESIGN.md` 的负结果可以**直接做成测试断言/反例**（例如 n=1 对称工况下调度器不应声称提速）。
- **预期收益**：把"调度决策"变成可用真实 trace 回放的产物；风险最低；后续接 P3 时只差一个设备/主机预算下达接口。
- **风险**：① 估算失真（无实测校准时容易得出假收益）→ 必须记录模型来源与误差；② 离线结论不能直接当产品收益（铁律 2、15）；③ 别把核心逻辑写成全局状态/不可重入——影响单测与多线程。

### P3 · 融合 decode per-slot CTA 预算 + grid-stride 行循环（有条件推荐）

- **形态**：在 `kernels.h` 新增（不改现有 2223/2240）两个源字符串内核，如 `moe_gateup_silu_ges(gptrs, uptrs, idx, x, act, hidden, inter, tg, tu, budget)`、`moe_down_scatter_ges(dptrs, idx, wts, act, xout, hidden, inter, td, budget)`：`blockIdx.y` 仍是 slot；`grid.x = max_budget`（≤ 现 tiles）；每 CTA 对 `row = blockIdx.x*8+warp; row < rows; row += budget*8` 循环；行内 qrow 计算**复用同一 `qrow_t`**，保证数值口径不变。`budget` 需在设备上（每 slot 一个 int），以便图捕获时仍合法；也可用标量参数做单预算。det_down 变体需单独适配（`moe_down_scatter_det` 的结构是每 token 一 block，本来就不均分 CTA，改造意义有限——det 模式下可保持原样/关闭 GES）。
- **调用点/改动**：内核注册（runner.cpp 706-707 附近 `k_moegateup_`/`k_modeown_` 的 handle）；`run_moe` 融合分支 4416-4450（新增分支，原路径不变）；`load_config_snapshot`（5840 区）+ 新 `ges_mode/ges_credit/ges_feedback/...`；预算数组 `cuda::Buffer` + upload（可在 host 计算后 upload，但每次 token 的 H2D 32 B 是串行成本；也可设备端由控制器写）；预算策略先"全量=现 tiles → 与基线同形状"以验证默认等价；再逐级下调做 sweep。
- **预期收益**：**【推断】** 吞吐收益不确定，n=1 topk=8 下没有可再平衡的 slack；历史扫描（ctas=7 = 每专家 7 CTA，总 56 CTA）比 C 慢（199.8 vs 178.6 µs），说明少 CTA 的 grid-stride 方案在本题上大概率不加分。可能收益：(a) 为 Energy 模式提供**真实可观测的预算旋钮**；(b) Balanced 模式下在**某些层**减少并发→降低瞬时功率（节流），这是 Phase 1/2 需要的"actual dynamic resource-budget changes"的兑现方式，而不是速度卖点；(c) 在 gate/up 与 down 两次 launch 间分配不同预算（down 的 tiles 数 = hidden/8 与 gateup 的 inter/8 不同，见 §3.2）以调整尾波/带宽阶段。
- **风险**：① 每 CTA 循环引入额外循环/索引开销与寄存器压力，可能让所有工况变慢；② 原子加顺序改变 → 与现役 C 路径未必逐位一致（原子加本就非确定）；须分别声明"默认 off = 基线比特一致"与"GES 开启时 tolerances"；③ 预算上传/反馈若放 host 侧 → 每次 token 一次同步，毁掉 decode 收益；若放 device 侧 → 控制器内核也要计入预算/被图捕获；④ 图捕获模式下预算如何随重放变化（图是冻结的）——要么每 token 重捕获，要么预算全部设备侧而图不变，这是设计必须回答的问题（§8 Q5）；⑤ 可能触发 `gpu_n==ne` 限制 → 只覆盖全 GPU 层；CPU/offload 层不覆盖（要在文档写明）。
- **可行性的关键先验**：引擎的 qrow_t 已是按类型模板化、无 bank 冲突假设的纯函数（1984-2220）；两种现役内核已证明 warp/行映射正确，循环化只需改行步进（最小改动）。`kernels.h` 是源字符串（NVRTC 运行期编译，runner.cpp:635-636），无离线编译链门槛；`build.sh` 会自动带上（header 被 include）。

### P3b（可选，若目标是"调度带来真实加速"）· prefill grouped / per-expert 的按 m 分配

- **位置**：`runner.cpp:4620-4628`（grouped）、`4631-…`（逐专家）。**每专家 token 数 m 不相等**（4154-4157、4632-4637），是唯一有真实不均衡、可按 m 分 CTA/切 tile 的地方。改动远大于 P3（要动 grouped GEMM 的 tile 调度/内核），且当前 grouped 是 opt-in，风险高。建议仅在 P1/P2 完成后作为独立实验立项，而不是混进 Phase 1 的"最小闭环"。
- **风险**：grouped GEMM 的 `m` 维度很小（均值 8）→ 给每专家分 CTA 的收益需实测；host 端按固定顺序逐专家 launch 时，大 m 专家是 GEMM-bound、小 m 专家是 bandwidth-bound，重排/批量合并已有优化，别重复造轮子。

### 明确不能做

- **不是**：每专家一个 CUDA context/stream 或动态并行做"物理隔离"（铁律 3；WDDM 下不可行/高开销；GES 逻辑资源定义）。
- **不能**为了"节能"跳过专家计算、降低精度/量化、动态丢弃 token/专家（铁律 4、5、8）；topk、权重、量化格式必须保持语义一致。
- **不能在 CUDA graph 捕获区**做 host 同步/D2H/阻塞 alloc：`can_fuse`（4362）显式排除 `layer_graph_mode_`，device route 在捕获期强制（4467-4471），图内也排除 `ENGINE_PROFILE/KPROF`（3960-3963、3997-3999）。GES 的新增计时/同步必须同样避开。
- **不能**宣称"CTA 预算 = 独占 Tensor Core/SM"（铁律 3）；也不能把 `ctas` 扫描中的任何数字说成相对基线的加速（它们全都更慢）。
- **不能**在图重放路径用 host 计时反馈：`Graph::launch`（cuda.cpp:641）不经过 `cuda::launch` 的 kprof（runner 3427 注释）；反馈要么 host 在 graph 外，要么设备端。
- 不要在未复测的情况下引用历史 H2D/内存数字（当时可用内存 0.42 GiB，现在 ~19 GiB）作为"当前环境"。

---

## 6. 约束清单

| 约束 | 证据/说明 |
|---|---|
| OS/工具链 | Windows x64；`build.sh` 用 `PY -m ziglang c++`，`-mcpu=x86_64_v3 -std=c++17 -O2 -Wall -Iinclude`，无 CMake（`build.sh:1-32`）；链接 `version` 等 |
| GPU | RTX 3060 12 GB（28 SM，170 W 上限；驱动 621.47）——本次实测，见 §1.1 |
| CUDA | `cuda.cpp:264-304` 初始化；`cudaRuntimeGetVersion`=12090（301）；`compile_ptx` 319-355 用 NVRTC（运行时 JIT，`--std=c++17`，arch 由 device cc 生成 `compute_XX`）；`Module::kernel` 368-374 按名查找；`runner.cpp:636` `mod_ = cuda::compile_ptx(src, "runner.cu")`，源码字符串在 607-635 组装（`kernels.h` 是 `R"SRC(...)SRC"` 原样 embed 的源） |
| 内核句柄 | `runner.cpp:637-758` 一次性解析：`k_moegateup_`=706、`k_modeown_`=707、`k_moeroute_`=708、`k_moegateupdev_`=722、`k_modeowndev_`=723、`k_modeown_det_`=724、`k_modeowndev_det_`=725、`k_moeshgate_`=727、`q4km_decode_`=734、`q4km_prefill_`=735、`k_routergemm_`=711、`warmer_kernel_`=713 等；**加内核要加句柄+源码字符串** |
| CUDA graph | `Graph`（cuda.cpp:599-650；capture begin 610、end 623、launch 641；`g_graph_launches` 等）；层图 `runner.cpp:2729-2751`（layer graph）、整图：decode `n==1 && use_graph_` 时 `3425-3434` 捕获/重放、MLA 注意力段捕获 `6161-6171`；约束见 §5 |
| 默认 off = 基线 | 新开关必须默认关闭且**不改变现有路径**；`deterministic_`（249-253）另行定义；现在 `q4km_prefill` 是 opt-in（docs/CONFIG.md:149），`dev_route` 默认关闭（4457-4460）；GES 也应严格遵循"默认 off 逐位基线，开启另测"（铁律 5/15） |
| 精度/量化 | 量化格式见 §2.6；融合路径 `type_id` 只支持 Q4_K/Q5_K/Q6_K/Q8_0/Q5_1（4365-4372、4476-4483）；新增内核必须匹配 `qrow_t` 语义与 SiLU 公式，否则 bitwise 失败 |
| 内存 | 本次实测 31.9 GiB RAM / 19.0 GiB 空闲；VRAM 12 GiB / 11.0 GiB 空闲（空闲态）。历史实验曾仅 0.42 GiB 可用 RAM（GES-ROTATION）；**设计和基准必须记录可用内存** |
| 平台限制 | WDDM（Windows）下无 MPS 多实例隔离、stream 抢占弱；不要把"逻辑 CTA 预算"当成物理隔离；现有 `k_clockwarmer` 注释指出 Windows 空闲会降 SM 频率（kernels.h:2438-2445） |
| 语义约束 | 不得改 topk/权重/量化；`norm_topk`、router_kind（sigmoid_topk/softmax）由 IR 决定（`runner.cpp:4032-4050`）；`moe_route` 内核动态共享内存上限（ne≤4096，`runner.h:23-25`） |
| 测试/回归 | 每次改动需要：默认 off 后 bitwise 等价、det 模式、CPU 层/offload 层不退化、图捕获路径不挂、`--print-config` 可复核配置；`tests/test_ges_core.cpp` 等单测（若建） |

---

## 7. 测试 / 基准的现有设施

### 7.1 构建与测试约定

- `bash build.sh <目标文件名>`：单命令把 `tests|src` 下单个 .cpp 编到 `build/<目标>`（`build.sh:34-41` 是单目标规则；目标清单 43-93 行；`test_ges_prototype.exe` 90 行、`test_ges_rotation.exe` 91 行）。新增测试只需 `build.sh 名字.exe`（文件名冲突时按约定改名）。
- 测试/基准入口（`ls tests` 实测）：`test_ges_prototype.cpp`（2026-12-18 修改）、`test_ges_rotation.cpp`、`test_q4km_kernels.cpp`、`test_moe_grouped.cpp`、`bench_moe_grouped.cpp`、`test_gen.cpp`、`test_oracle.cpp`、`test_moe_offload.cpp`、`test_gguf_moe_offload.cpp`、`test_prop_moe_router.cpp`、`test_t6_integration.cpp`、`test_det_backend.cpp`、`test_det_equivalence.cpp` 等；以及 `build/test_ges_prototype.exe`、`build/test_ges_rotation.exe`（已存在，本次未运行）。
- **已有 GES 原型测试**：`tests/test_ges_prototype.cpp`（GES-DESIGN 的 D 路径、ctas 扫描、rel_l2 断言来源）；`tests/test_ges_rotation.cpp`（t18 intra-layer rotation 与跨层 streaming 实验，H2D 测量）。这两者是**负结果的实验台**，应保留为回归/反例，而不是产品入口。
- **tiny 模型生成器**（`tests/make_tiny_gguf_moe.py`，本次读过头尾）：生成带 3-D 融合专家张量（`blk.N.ffn_{gate,up,down}_exps.weight` 为 `[n_expert,...]`）的 tiny GGUF + NumPy reference logits；默认 `HIDDEN=64, N_HEAD=4, N_KV=2, HEAD_DIM=16, FFN=128, EXPERT_INTER=32, N_EXPERT=4（环境变量可改）, TOP_K=2, VOCAB=128, N_LAYER=2`；用法 `python tests/make_tiny_gguf_moe.py [out_dir]`。同目录还有 `make_tiny_gguf_ds2.py`、`make_tiny_gguf_mla.py`、`make_tiny_model.py`、`make_tiny_layer.py`、`make_tiny_moe.py` 等。
- **e2e/冒烟**：仓库 `tools/`（顶层）与 `engine/tools/` 有 `verify.sh`、`run_e2e_smoke.sh`、`run_utilization_suite.sh`、`run_utilization_extras.sh`、`measure_utilization.cpp`、`utilization_report.py` 等（本次只读了 `verify.sh` 前 ~25 行的变量与运行器约定，未全文）；`docs/tools/README.md` 是工具说明（含 NVML 采样限制）。**建议**：GES 的 A/B 直接复用 `verify.sh`/`run_utilization_suite.sh` 的外层循环方式（环境变量切换 + 固定 prompt + 输出目录），而不是新写一套。
- 相关文档：`docs/CONFIG.md`（配置键表，148-149 行有 q4km 两键默认值）、`docs/TOOLS.md`、`docs/tools/README.md`、`docs/GES-DESIGN.md`、`docs/GES-ROTATION-DESIGN.md`。

### 7.2 真实模型探测【实测】

`build/llm.exe` **不存在**；可用二进制是 `build/engine.exe`。只做了 **GGUF 头解析**（`info` 命令，不做推理）。命令（cwd = `engine/`）：

```powershell
.\build\engine.exe info D:\p0\models\<模型>.gguf
```

| 模型 | arch | 层/hidden/ffn | MoE（experts / used / shared / inter） | 量化构成（字节） | info 输出要点 |
|---|---|---|---|---|---|
| DeepSeek-Coder-V2-Lite-Instruct-Q5_K_M.gguf（11.85 GB） | deepseek2 | 27 / 2048 / 10944（vocab 102400） | **64 / 6 / 2 / 1408** | Q5_K 6.79 GiB、Q8_0 2.21 GiB、Q5_1 1.80 GiB、Q6_K 218.20 MiB、F32 13.48 MiB | `moe : experts=64 used=6 shared=2 inter=1408`；VALIDATION PASS；parse 38.9 ms |
| Huihui-Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated-Q4_K_M.gguf（20.33 GiB） | qwen35moe | 40 / 2048 / ffn 0（vocab 248320） | **256 / 8 / 1 / 512** | Q4_K 15.23 GiB、Q6_K 4.51 GiB、Q8_0 515.31 MiB、F32 84.78 MiB、F16 1.00 MiB | `moe : experts=256 used=8 shared=1 inter=512`；WARNING "MTP head detected on blocks; excluded from 40 layers"；PASS；parse 81.7 ms |
| Qwen3.5-9B-Q5_K_M.gguf（6.58 GB） | qwen35 | 32 / 4096 / 12288 | 无 MoE（dense） | Q5_K 3.77 GiB、Q6_K 2.33 GiB、Q8_0 6.38 MiB、F32 4.05 MiB | 无 `moe :` 行；PASS；parse 82.5 ms |
| Qwythos-9B-Claude-Mythos-5-1M-MTP-Q4_K_M.gguf（5.89 GB） | qwen35 | 32 / 4096 / 12288 | 无 MoE（dense） | Q4_K 3.52 GiB、Q6_K 1.71 GiB、Q8_0 246.50 MiB、F32 4.13 MiB | WARNING MTP head 被排除；PASS；78.5 ms |
| qwen2.5-0.5b-instruct-q4_k_m.gguf（0.49 GB） | qwen2 | 24 / 896 / 4864（vocab 151936） | 无 MoE（dense） | Q5_0 254.39 MiB、Q8_0 139.34 MiB、Q6_K 40.91 MiB、Q4_K 28.05 MiB、F32 279.50 KiB | 无 `moe :` 行；PASS；18.1 ms |

- 目录 `D:\p0\models` 实测内容：上述 5 个 gguf + 目录 `OLMoE-1B-7B-0924`（未探测）。
- **结论**：本机可做 MoE 基准的两个模型是 **Coder-V2-Lite 64E/top6/shared2**（11.3 GB，注意其 Q5_1 1.80 GiB 会走无专用 GEMV 的回落路径、且是融合路径可用的 type 4）和 **Huihui-35B-A3B 256E/top8/shared1**（20.8 GB 文件，全部装不下 12 GB，会触发 placement/CPU-offload 分支；设计文档记录的 8 GPU/31 CPU 层就是它）。两者规模差异大，GES 实验应先以 **Huihui 35B 的 GPU 驻留层**为目标并记录 placement，避免把 CPU 层时间混入"GPU 调度收益"。
- 未运行耗时的完整推理；因此没有本次的 tok/s、J/token 或端到端时延实测。所有吞吐/J 数字若出现，均应标"历史/文档"或"待测"。

---

## 8. 设计阶段待决问题

1. **目标指标与验收口径**：GES 首先优化什么——decode tok/s、每层 µs、ms/token、J/token、J/1k tokens，还是"同样吞吐下功率/能耗"？用 Coder-V2-Lite 还是 Huihui-35B 的 GPU 层？目标值与最小可接受提升各是多少？（否则无法判断一个"预算"是成功还是噪声。）
2. **Phase 1 的"动态预算"覆盖哪条路径**：仅融合 decode（n=1、全部专家在 GPU，`can_fuse` 条件）？还是也含 device route（n≤8）？prefill grouped（n>8，真正有不均衡）是否在本阶段范围？"预算"单位是**每层总 CTA、每 slot CTA、还是每 kernel tiles**？（当前 fused gate/up 与 down 的 tiles 数不同。）
3. **预算的语义与下达方式**：host 算预算 → `cudaMemcpyAsync` 到设备（每次 token 一次小拷贝，需测成本，且图捕获不兼容）；还是设备端控制器内核直接改预算（需额外 kernel、要计入 launch/时间/能耗）；还是"每次启动前 host 值"（仅能捕获外）？图重放（Graph）里预算是否允许固定（冻结）？请先定义。
4. **能源数据源与归因**：用 NVML（`nvml.dll` 可动态加载）进程内采样？先验证 3060/621.47 上 `nvmlDeviceGetPowerUsage` 的分辨率、是否有累计能耗接口、WDDM 下的行为；采样周期 1 s 无法归因 178 µs 的层。是否接受"整段 token 的 J/token"（可测），而不做 per-layer J（暂不可测）？能源模式下调 CTA 预算后如何扣除"等待/空转/保频"的电能？失败/不可用时怎么报告（N/A）？
5. **CUDA graph 与动态预算的兼容策略**：图冻结了 launch 形状。可选的：GES 仅在非图路径启用；或图内用"满额预算+设备端控制器"；或按预算档位缓存多张图（成本大）。必须明确哪条路径默认开、如何保证 `layers graph` 不受影响（当前 `can_fuse` 已排除 `layer_graph_mode_`）。
6. **基线如何定义与冻结**：默认配置是哪些（`q4km_decode` 默认 true、`q4km_prefill` false 等）；是否默认关闭 `ENGINE_KEEP_GPU_BUSY`/双流/offload（它们是独立的变量）；每个配置的"关闭"是否已有文档；benchmark 的固定项：prompt、生成长度、warmup、重复次数、方差、电源计划/温度/频率、是否 KEEP_GPU_BUSY。
7. **默认 off 与 bitwise 等价的范围**：默认 off 是否要求**任何输入**与原 HEAD 逐位相同（包括 all-gpu/CPU 混合层）？开启后接受 rel_l2 容差还是要求与"现役 fused C"逐位相同？`moe_down_scatter` 原子加顺序本身不确定，怎么定义"等价"？（建议：off=逐位；on=按输出误差+统计显著速度差验收，且在文档写明。）
8. **estimator 的校准数据从哪来**：`ENGINE_EXPERT_TRACE` 的直方图是否足够（它只有选中次数，无每 slot 时间）？是否需要在层循环里补"每专家 m / 每 layer 时间"日志（P1）再校准？还是用 `GES-DESIGN` 的 A/B/C/D 与 ctas 扫描数据？动态 trace 需要多少 token 才稳定？
9. **调度器的公平性/优先级约束**：是否允许某些专家/层长期拿不到 CTA（饥饿）？是否要"每层预算下限"（保证 n=1 的 topk 专家都能在合理时间内完成）？Energy 模式下如何避免 oom/超时/交互卡顿？用户可见模式（Performance/Balanced/Energy）的切换粒度（每次 launch？每层？每 token？）。
10. **验证/回归范围**：必须覆盖哪些配置组合（det on/off、graph on/off、offload on/off、placement auto/gpu/split、q4km prefill、ENGINE_MOE_GROUPED、device route）？是否需要新旧版本对照（HEAD 存档二进制）？最小 e2e 门禁是什么（`verify.sh` + `test_ges_core` + `test_ges_kernel` + `run_utilization_suite.sh`）？

---

## 附录 A · 审计期间工作树并发改动快照（**非本次审计对象，未评估**）

`git status --short`（约 19:35，审计接近完成时；审计过程中改动仍在增加，以下为当时快照）：

```
 M docs/images/webui-dark.png
 M docs/images/webui-light.png
 M build.sh
 M include/engine/kernels.h     (+64 行：新增 moe_gateup_silu_ges / moe_down_scatter_ges 内核源字符串)
 M include/engine/runner.h
 M src/config.cpp               (+27 行：ges_mode / ges_credit / ges_feedback / ges_energy / ges_report 配置键)
 M src/runner.cpp
?? docs/GES-PHASE0-AUDIT.md      ← 本文件
?? include/engine/ges.h
?? include/engine/ges_energy.h
?? src/ges.cpp
?? src/ges_energy.cpp
?? tests/test_ges_core.cpp
?? tests/test_ges_energy.cpp
?? tests/test_ges_kernel.cpp
?? tools/retire_legacy_kv.py
```

- `git diff -- src/config.cpp` 中 `ges_mode` 默认 `"off"`，描述为 "GES CTA-budget scheduling for GPU-resident MoE decode experts … Only the host-routed fused decode path (n_tokens==1, all experts on GPU) is covered; prefill / CPU-offloaded layers keep the existing kernels"；`ges_credit`、`ges_feedback`、`ges_energy`、`ges_report` 亦已出现。
- 这些改动与 §5 P3 方向一致（`moe_gateup_silu_ges` / `moe_down_scatter_ges`）。本文的结论（尤其 P3 的定位是节流/能耗执行器而非吞吐提速承诺、以及 n=1 对称性）**对它们仍然适用**。未阅读其内容、未编译、未运行，不评价其正确性。本文所有行号以 `HEAD ff4e169` 为准；因工作树已被并发修改，按工作树阅读时行号可能不同，请用 `git grep -n … HEAD -- <path>` 复核。
- 审计开始时工作树另有 `docs/images/webui-*.png` 修改与未跟踪的 `tools/retire_legacy_kv.py`（均预存，非本次审计所为）。

## 附录 B · 复现命令（本次实测）

```powershell
cd C:\Users\32040\Documents\deepseek-harness\default-workspace\engine
git rev-parse HEAD                       # ff4e169...
git status --short
git grep -n -E 'moe_gateup_silu|moe_down_scatter|moe_route|zero_fill' HEAD -- include/engine/kernels.h
git grep -n -E 'can_fuse|k_moegateup_|slots_per_launch' HEAD -- src/runner.cpp
git grep -n -i -E 'nvml|power|energy|joule' HEAD -- src/ include/     # 仅注释命中
nvidia-smi --query-gpu=name,memory.total,memory.free,power.limit,power.max_limit,driver_version --format=csv
Get-Item C:\Windows\System32\nvml.dll | Select-Object Length,LastWriteTime
Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory
.\build\engine.exe info D:\p0\models\DeepSeek-Coder-V2-Lite-Instruct-Q5_K_M.gguf
.\build\engine.exe info D:\p0\models\Huihui-Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated-Q4_K_M.gguf
.\build\engine.exe info D:\p0\models\Qwen3.5-9B-Q5_K_M.gguf
.\build\engine.exe info D:\p0\models\Qwythos-9B-Claude-Mythos-5-1M-MTP-Q4_K_M.gguf
.\build\engine.exe info D:\p0\models\qwen2.5-0.5b-instruct-q4_k_m.gguf
```

> 说明：`engine/build/` 中已有 `engine.exe`、`launcher.exe`、`test_ges_prototype.exe` 等；**没有** `llm.exe`。`--help` 显示的命令为 `info | ir | plan | run | serve | models | cuda-check`（`src/main.cpp:529-592`）。本次未运行 `run`/`serve`。
