# CPU/GPU 同层并发（P3）—— 测量章节

状态：**测量准备完成**（2026-12-05），35B 实测等 GPU 窗口。v0.1.13 收口只需本报告 +
`tools/overlap_probe.py`（与 `HOT-EXPERT-PIN.md` 同批 merge；热专家 pin 的**实现**不合并）。
目标：判断 35B decode 中"GPU（attention/dense/GPU 专家）"与"CPU（27 层专家 GEMV）"是否存在
可重叠窗口；若窗口 ≥10% 才进入第 2 步原型。

## 1. 执行时序（按当前代码，单层）

### 1.1 CPU 专家层（35B 27/40 层；`L.cpu_begin == 0`）
```
router GEMM (GPU)                     ┐
shared-expert 块 (GPU, 提前提交)        │ 见 run_moe: any_cpu_pre 时
                                      │ run_shared_block() 在 host 同步之前提交
cuda::stream_sync()  ← 等 router logits  ┘  ┐
router logits D2H + host top-k             │  moe_pre_ms / moe_route_ms
host 打包 all_idx/all_w + H2D              │
CPU 专家 batched GEMV（线程池，全部被选专家）│  gemv_ms  ← GPU 此时空闲（除已提交的 shared 块）
tail: hn/xout D2H? + add3 + host part       │  moe_tail_ms
```
- 现状**已有的重叠**：shared-expert 的 GPU kernel 与 CPU 专家 GEMV 部分重叠（代码注释明确
  如此设计）；CPU matvec 自身用线程池并行。
- **串行点**：`stream_sync`（等 router logits）是每层硬同步；CPU 专家阶段 GPU 基本空闲；
  tail 阶段 CPU 空闲；层与层之间无流水（下一层的 router 必须等上一层 tail 的 add3 完成）。

### 1.2 GPU 专家层（13/40 层；`L.cpu_begin == ne`）
```
router GEMM (GPU) → device router / host route（可选）
GPU 专家 kernels（fused 或 per-expert，均为 GPU）→ tail add3
```
- 这些层 CPU 基本空闲（除每次 host 同步与 launch）；无 CPU 专家工作可与之重叠 **在本层内**。
- 跨层重叠（layer l 的 CPU GEMV 与 layer l+1 的 GPU 工作）是主要潜在窗口，但当前实现
  层间是严格顺序的（单 stream + 层尾同步）。

### 1.3 每 token 的固定开销（非层主体）
- `pre`（embed/upload/setpos）、`head`（final norm + lm_head + topk，GPU）、
  `head copy`（topk/logits D2H + sync）。
- 这些是**必然串行**部分，重叠上限要扣掉它们。

## 2. 现成的测量手段（无需改代码！）
引擎已有 `ENGINE_PROF_ACC=1` 的按 token 分解（`src/runner.cpp` 的 `prof_acc`），输出：
```
[acc] wall / pre / pipeline / sum(run_layer) / head in pipeline / head copy
[acc] layers: N total | CPU n x a ms = A | GPU m x b ms = B
[acc]   CPU sub: pre(router+D2H+shared enqueue) r  route(host) s  tail t  gemv g  sync c  launch l  rest x  ms/layer
[acc]   GPU layer parts: sync / launch / other ms/layer
[acc] per token: launches N (CPU n / GPU m)  syncs ...
```
`ENGINE_PROF_ACC_SKIP=<k>` 跳过前 k 个 warm-up token（graph capture/page-in）。

因此第 1 步**不需要新增计时钩子**；`tools/overlap_probe.py` 负责运行 + 解析 + 给出重叠上限。

## 3. 测量命令（等窗口）
```bash
# 35B decode，自然语言 prompt，ctx 4096，n=32（跳过 8 个 warm-up token）
python tools/overlap_probe.py \
  --model "D:/p0/models/Huihui-Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated-Q4_K_M.gguf" \
  --ids "760,6511,314,9338,369,11751,11,264" --n 32 --ctx 4096 --skip 8
# 结果：build/overlap/probe.log + summary.json
```
需要确认环境干净（`nvidia-smi --query-compute-apps` 为空、无 Edge/Motrix），否则 tok/s 与
分解都会系统性偏低。`overlap_probe.py` 会自动把运行前的 `nvidia-smi` 快照（compute-apps +
memory.used/free）写进 `summary.json` 的 `gpu_snapshot` 字段和日志，作为报告附录。

注意：本报告用的是**相对分解**（wall − max(CPU 总量, GPU 总量+head)），比绝对 tok/s 抗噪；
但 35B 装载需要 ~10.5 GB 显存，Edge/Motrix 在场会导致装载失败或放置降级，所以窗口必须
`free ≥ 10.5 GB`。

### 记录字段（判据用）
1. `decode ms/token`（wall）与 CPU/GPU 层耗时总量；
2. CPU 层内部：`gemv`（真正可重叠的 CPU 工作）、`sync`/`launch`（不可重叠下限）、
   `route/tail/pre`；
3. GPU 层 GPU 时间 + head_gpu；
4. launches/syncs per token；
5. **重叠上限** = `wall − max(CPU_total, GPU_total+head_gpu)`（保守：还要扣 pre/head_copy 与
   每层 sync 下限）。若该上限 ≥10% wall ⇒ 进入第 2 步原型；<10% ⇒ 记录"不值得做"。

## 4. 需求/风险预判（测量后修正）
- 可重叠的"真窗口"主要是 CPU 层里 **gemv** 那一段（`cpu_sub.gemv`）；若 35B 上 27 层 ×
  gemv/layer 占总 token 时间 <10%，即使完美重叠也达不到 10% 门槛。
- 每层一次 router-logits D2H 同步（27/40 层）与 layer 间依赖是结构性的：跨层流水需要
  double-buffer（hn/xout/router_logits）与两条 stream + event 依赖，改动不小。
- **确定性**：重叠只改调度，不改每层算术顺序；但要保证 tag 一致性（同一 CUDA stream 语义、
  不改变 reduction 顺序）。验收必须 tokens 逐位一致（对比 baseline 两次运行）。
- WDDM 下 launch/sync 开销（pin 实验实测 ~1200 launch/token）可能吃掉重叠收益；测量里
  `sync`/`launch` 字段就是这笔账。

## 5. 结论（待窗口实测后填写）
- 当前判定：**待测**。若 `overlap_ceiling_gain_pct ≥10%` 且 `gemv` 占比足够 ⇒ 值得做第 2 步
  原型（async GPU 专家 + CPU 专家线程并行、join 后合并，验收 decode ≥10% + tokens 一致）；
  否则记录"当前结构下 CPU/GPU 同层重叠收益不足，不作原型"。
- 与 pin 的关系：pin 实验已证明"增加跨设备调度点"在当前 launch 机制下会反噬；本测量的
  目的正是先量化**现有串行结构里已经存在的空闲窗口**，再决定是否值得引入更多调度。

---

## 6. 实测数据（2026-12-05，35B，窗口内一次 probe + 一次 kprof）

### 6.1 运行元数据（环境快照，必须随数据一起读）
- GPU 起始：used 1416 MiB / 12288 MiB（free ≈10.8 GiB）；
  `compute-apps`：Edge ×3、Motrix、NVIDIA Overlay、SystemSettings、bilibili 等桌面应用在场
  （用户在用机器）—— 背景占用存在，但显存足够装载。
- 放置：probe 与 kprof 两次都是 **`gpu_moe_layers=9/40`（31 个 CPU 专家层 / 9 个 GPU 层）**；
  计划值 8 层、自适应扩展到 9。**这与 lead 记录的 27/13 不同**（更干净的窗口或更多显存时
  GPU 层会更多）⇒ 本数据标注为"桌面占用下的放置（31/9）"，判据只用相对分解，不用绝对 tok/s。
- 命令：`python tools/overlap_probe.py ... --n 32 --ctx 4096 --skip 8`，运行 50 s。

### 6.2 每 decode token 分解（`ENGINE_PROF_ACC=1`，n=24 计数 token）
| 项 | ms/token |
|---|---:|
| **wall** | **47.543**（19.0 tok/s，桌面占用下） |
| pre（embed/upload/setpos） | 0.119 |
| pipeline | 45.017 |
| head（final norm + lm_head + topk, GPU） | 0.107 |
| head copy（topk/logits D2H + sync） | 2.409 |
| **CPU 层合计（31 层 × 1.370）** | **42.469** |
| **GPU 层合计（9 层 × 0.267）** | **2.407** |

CPU 层内部（ms/layer，31 层）：
| 项 | ms/layer | 占 CPU 层 |
|---|---:|---:|
| **host GEMV（可重叠的 CPU 工作）** | **0.927** | **67.7%** |
| sync（等 router logits / D2H） | 0.213 | 15.6% |
| launch | 0.049 | 3.6% |
| other | 0.181 | 13.2% |
| pre / route / tail | 0.099 / 0.010 / 0.036 | ~10%（与 other 有重叠口径） |

每 token：**launches 170（CPU 62 / GPU 108），syncs 62（CPU 62 / GPU 0）**；
CPU 层 overhead 合计 **13.733 ms/token**（sync 6.606 + launch 1.516 + other 5.612）。

### 6.3 kprof（`ENGINE_KPROF=1`，同环境，n=16）：GPU 到底忙多久
`[kprof] total GPU time 17.78 ms over 13 kernel kinds; GPU busy 30.4%`
（把载荷运行下 wall 58.47 ms 中的 17.78 ms 记为 GPU 忙碌；**GPU 空闲约 70%**）
主要 kernel（ms/token）：gemv_f32 5.77（120 calls，shared expert 3×40）、gemv_q8_0_bm 2.60、
add_three 1.97、add_inplace 1.85、moe_shared_gate 1.55、silu_mul 1.38、
moe_gateup_silu_dev 1.20（9 层）、moe_down_scatter_dev 0.50（9 层）、moe_route 0.42（9 层）、
rmsnorm4 0.27、zero_fill 0.21、lm_head/topk 0.05。
⇒ CPU 是临界路径（host GEMV 0.927×31 = **28.7 ms/token**），GPU 有大量空闲可被隐藏。

### 6.4 重叠上限（两种口径）
1. **probe 口径（lead 定义）**：`wall − max(CPU_total, GPU_total+head)`
   = 47.543 − max(42.469, 2.514) = **5.07 ms/token = 10.7%**（上界；含 pre/head_copy 等
   未必可重叠的部分）⇒ **刚好达到 ≥10% 判据**。
2. **kprof 口径（结构性潜力）**：整 token GPU 忙碌 17.78 ms，而 CPU 临界路径 42.47 ms；
   GPU 工作里约 (17.78 − 2.4 − 0.1) ≈ **15 ms 目前是串在 CPU 层/GPU 层之间的**
   （router/attention/shared/adds 等）。若做跨层流水（layer l 的 CPU GEMV 与 layer l+1 的
   GPU 工作重叠），理论上最多可隐藏 ~15 ms（~30%），但其中包含每层 router sync 等
   **强依赖**，现实收益预计落在 **8–15%**。

### 6.5 结论（判据：≥10% 才做原型）→ **值得做第 2 步原型**
- probe 口径 10.7% ≥ 10%，kprof 显示 GPU 空闲 70%、结构性可隐藏量 ~15 ms
  ⇒ 重叠窗口真实存在，但没有到"轻松 2×"的程度：**预期收益 8–15%**（target ≥10%），
  与仓库 PIPE 实验的量级（+34% 是多机两 GPU 的合并收益，不能直接类比）一致。
- 第 2 步原型范围（确定性优先）：
  1. 每层把 **router 之后的 GPU 工作（next-layer attention/dense/shared expert）提前异步
     提交**，让它在 CPU host GEMV 期间执行；CPU 专家仍在线程池跑；
  2. 用 **event 依赖**替代每层全流 sync（只同步真正需要的数据：router logits、tail add3）；
  3. 双缓冲 hn/xout/router_logits，保持每层算术顺序不变 ⇒ 验收 **tokens 逐位一致**
     （baseline 3 连跑 & 跨进程），decode 相对 baseline ≥10%；
  4. 若第 2 步实测 <10% ⇒ 如实记录"当前 launch/sync 机制吃掉重叠收益"，停止该线。
- 备注：绝对 tok/s（19.0）受桌面应用影响，不作为判据；相对分解（10.7%/GPU 空闲 70%）抗噪。

---

## 7. 第 2 步原型可行性评估（写码前先做的依赖检查）

Lead 批准的最小原型是"下一层 GPU 工作提前异步提交，在 CPU host GEMV 期间执行"。
写码前我核对了 `run_layer_body` / `run_moe` 的数据依赖，结论是：**该重叠形式被严格的
层内/层间依赖链阻断，直接实现无法保持 tokens 逐位一致**。

### 7.1 依赖链（代码核对）
单层（35B，CPU 层）顺序：
```
x (layer input)
  -> [GPU] rmsnorm / qkv / attention (或 q35 线性注意力) / o_proj / residual add
  -> [GPU] rmsnorm(hn)  -> [GPU] router GEMM (hn @ router)
  -> stream_sync() + router logits D2H        ← CPU 必须等 router 结果
  -> [CPU] host top-k -> all_idx/all_w        ← 依赖 router
  -> [CPU] 被选专家 batched GEMV (5-7 个专家)  ← 依赖 all_idx
  -> [GPU] xout(shared expert + CPU 专家结果) 的 add3/tail
layer l+1 的 attention 需要 x_l' = x_l + xout_l（含 CPU 专家结果）
```
因此 **layer l+1 的任何 GPU 工作都必须等 layer l 的 CPU 专家完成**；而 layer l 的 CPU 专家
必须等 layer l 的 router 结果，router 又必须等 attention。整条链上没有"下一层 GPU 工作"
可以合法提前的空隙。唯一的例外是 **同一层的 shared expert**：它只依赖 hn（attention 后
即可），代码已经把它在 router sync **之前**提交（`run_shared_block`），并与 CPU GEMV
形成部分重叠 —— 这是现有实现里唯一真实存在的重叠。

### 7.2 测量数据也指向同一结论
- kprof：整 token GPU busy 17.78 ms，但其中 ~15 ms 是**沿依赖链**分布的（router/attention/
  shared/adds/GPU 专家），不是"空转的独立 GPU 工作"；
- CPU 层 wall 1.370 ms 中，**gemv 0.927 是 CPU 自己独占**（GPU 在这段时间本来就在跑 shared
  expert + 已提交的 tail 前驱），不是"GPU 无事可做"；
- 因此 probe 口径的 10.7% 上界里，能真正变成收益的是 **sync/launch 的压缩**，而不是"把
  下一层 GPU 工作搬进来"。

### 7.3 可行的最小原型（建议替代方案，仍满足 8% 目标）
把目标从"跨层重叠"改为"**压缩 CPU 层串行开销**"（确定性安全，只改调度不改算术）：
1. **router 等待更精细**：用 `cuda::Event` 记录 router GEMM 完成点 + 仅同步该 event +
   pinned 异步 D2H，替代整条 stream 的 `stream_sync()`；预期把 sync 0.213→~0.08 ms/layer
   （31 层 ≈ 省 4 ms/token ≈ 8%）。
2. **host 侧准备并行化**：top-k 后的 all_idx/all_w 打包、expert 指针数组构造目前在主线程
   串行；可与 GPU 的 shared expert/tail 提交并行（线程池），预期省 1–2 ms。
3. 保留 `overlap=auto|on|off`，默认 off；验收 tokens 逐位一致 + decode ≥8%；达不到 8% 就
   按约定停止，不做 event 全链路/双缓冲大改。
- 预估：sync+launch 合计 8.1 ms/token，压到 ~4 ms ⇒ **约 8–9%**，正好在 gate 边缘；
  风险是 WDDM 下 event/pinned 的固定开销与现有 stream_sync 相近，实测可能只有 3–6%。

### 7.4 需要 lead 确认
- **方案 A（推荐）**：按 §7.3 做"sync/launch 压缩"原型（确定性安全，~2h 代码，预期 5–9%）；
- **方案 B**：若坚持真正的 CPU/GPU 重叠，需要**跨 token**（MTP draft/verify 或 micro-batch
  pipeline）—— 那是另一条线（MTP/speculation），改动和验证成本都远超本轮 2–3h 时间盒。

---

## 8. 原型实测（router_async，35B A/B）→ **未通过，P3 关闭**

原型代码在未合并分支 `spike/overlap-router-async`（`a1226cb`，默认 off、opt-in
`ENGINE_ROUTER_ASYNC=1`）：CPU 专家层 decode 时，router GEMM 后在主 stream 记 event →
专用 copy stream 等待该 event 并做 router-logits/hn 两个 pinned 异步 D2H → 记录 copy 完成
event → host 只同步该 event，替代整条 `stream_sync()`；之后提交的 kernel 保持原 stream 顺序
（算术顺序/字节不变）。

### 8.1 35B A/B（同一 prompt、n=32、ctx4096、skip 8；桌面 Edge 在场，已记录快照）
| 配置 | decode | wall | CPU 层 | 其中 sync/layer | 其中 rest/layer | placement |
|---|---|---:|---:|---:|---:|---|
| baseline | **23.0 tok/s** | 44.37 ms | 31×1.213=37.59 | **0.220** | 0.167 | gpu_moe_layers=9 |
| router_async=1 | 22.0 tok/s | 45.62 ms | 31×1.238=38.36 | **0.004** | **0.424** | gpu_moe_layers=9（一致） |

- **机制生效了**：`sync` 从 0.220 → **0.004 ms/layer**（≈ −6.7 ms/token），证明原来的
  `stream_sync` 确实被换成了 event 等待；
- **但收益被抵消**：`rest`（event 等待/复制流调度等未归类时间）从 0.167 → **0.424 ms/layer**
  （≈ +8 ms/token），net **wall +2.8%、decode −4.3%** ⇒ 在 WDDM 下 event/pinned 的开销
  与 `stream_sync` 同量级甚至更大。
- **tokens 逐位一致**（跨进程：baseline probe、router_async probe、另一次 router_async 运行，
  输出完全相同 `3177 34756 364 …`）⇒ 确定性没问题，只是没有收益。

### 8.2 判定：**<5% gate ⇒ P3 关闭**
- 按 lead 约定：decode 提升 <5% 即记录"WDDM 下 event/pinned 开销吃掉收益"，停止，不做更复杂版本；
- 原型代码留在 `spike/overlap-router-async` **不合并**（默认 off 的 opt-in 开关也不值得进 main，
  因为实测为负收益）；本报告作为负结果收口；
- 经验：这台机器上 CPU 层串行的 `0.22 ms/layer sync` 已经是经过优化的合并同步（router logits +
  hn 两次 pinned 异步复制 + 一次 flush）。把 flush 换成 event 只是把成本挪到 event/复制流调度，
  没有净收益。**除非上真正的跨 token 流水（MTP/micro-batch，已被否决），否则 P3 无可做空间。**

## 9. 方法论：做重叠优化前先画数据依赖链

本次两次"看起来能并行"的尝试都被依赖链否掉：
1. 热专家 pin 的"同层 CPU/GPU 专家并发" → 实际是混合放置的**调度点激增**（~1200 launch/token），
   收益被 WDDM 吃掉；
2. 本次"下一层 GPU 工作提前" → layer l+1 的 attention 依赖 x_l' = x_l + xout_l（含 layer l 的
   CPU 专家结果），而 CPU 专家依赖 layer l 的 router、router 依赖 attention ⇒ **无合法空隙**；
   kprof 的 17.78 ms GPU busy 是沿链分布，不是可搬动的独立工作。

**结论：任何重叠/异步化改动，先在纸上（或代码里）把该层的 input→kernel→host→output 依赖链
画出来；只有依赖链上真正独立的分支才可能重叠，否则只是把等待换了个地方。**
