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
