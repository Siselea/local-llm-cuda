# P/D 分离 · 第 2 步 Gate ①：单层成本证明（35B，实测）

> 执行：prefill-fast｜日期：2026-12-05｜分支 `feat/pd-split-spike`
> 目的：在动手做 layer-major 重构前，实测"单层 streaming（上传 487 MB + GPU 计算）"能否 ≤0.12 s/层，以及 GPU MoE GEMM 吞吐是否达到预期的 60%。
> 测量手段：`ENGINE_DBG_PREFILL_LAYERMS=1`（本次新增的 per-layer prefill 计时钩子，`src/runner.cpp`；原 `ENGINE_DBG_LAYERMS` 只对 decode n≤2 生效）。

## 0. Gate ① 判定：**部分通过**

| Gate 条件 | 实测 | 判定 |
|---|---|---|
| 单层 streaming ≤ **0.12 s** | 上传 487 MB = **75 ms**（6.5 GB/s）；GPU 层计算：GDN 层 **99 ms**、full-attn 层 **416 ms** | GDN 层 ✓（99 ms ≤120 ms，1.2× 余量）；**full-attn 层 ✗（416 ms，3.5× 超）** |
| GPU MoE GEMM 吞吐 ≥ 预期 60% | GDN 层总 FLOPs ≈371 GFLOP / 99 ms = **3.7 TF/s**（MoE-only 232 GFLOP → 2.3 TF/s）vs 9B dense 实测 23 TF/s ⇒ **10–16%**（gate 期待 60% = 13.8 TF/s） | **✗ 未达标** |
| 上传是否成为瓶颈 | 每层上传 75 ms < 每层 GPU 计算 99/416 ms ⇒ **上传可被计算完全掩盖**；带宽不再是关键路径 | ✓（重要结论） |

**结论**：单层成本证明**不满足原 gate 的两条中的吞吐条件**，但给出了更重要的方向性数据：
- 上传 75 ms 可被 GPU 计算完全掩盖，**x8 带宽不再是瓶颈**；
- 新的瓶颈是 **GPU 侧 kernel 效率**：GDN 层 99 ms（≈3.7 TF/s，仅为 dense 的 16%）、full-attn 层 416 ms（≈1.2 TF/s）；
- 即便如此，把 27 个 CPU 层（**2.08–2.56 s/层**）换成 GPU 层后：**40 层全部流式 ≈ 7.1–7.4 s**（30×99 ms + 10×416 ms），相对当前基线 **85.1 s → ~11–12×**，能过 gate ②（≤8 s）和 gate ④（≥5×），**过不了 gate ③（≤4 s）**——后者需要 kernel 优化（约 2×）。

## 1. 测量数据

**模型**：35B-A3B Q4_K/Q6_K，40 层 = 30 GDN + 10 full-attn（每 4 层 1 个，index%4==3）；experts 19,503,513,600 B ⇒ **487.6 MB/层**；fixed 1.65 GiB。
**单 pass M=4096**：`engine run --ids <4096> --n 2 --ctx 8192 --prefill-rows 4096 --gpu-layers 8 --dev-route --layer-graph-auto` + `ENGINE_NO_VRAM_EXTEND=1`（否则 rows 被 adaptive extend 压回 32）；`[ctx] activation buffers sized for 4096 rows` 确认单 pass 生效。

### 1.1 每层时间（M=4096，8 个 GPU 层 + 32 个 CPU 层）

| 层类型 | 实测（ms/层） | 说明 |
|---|---|---|
| **GDN（SSM）层**（30 层） | 96.1, 97.3, 97.6, 100.9, 103.4 → **均 99.1** | 含 MoE expert GEMM（8/top-8）+ GDN 投影/conv/scan |
| **full-attn 层**（10 层） | 418.1, 413.4 → **均 415.8** | attention 因果 4096×4096 的开销，比 GDN 层多 ~317 ms |
| layer 0 | 401.4（首层预热，稳态同 GDN） | 排除 |
| **CPU 驻留层**（本次 32 层） | **2,081–2,562**（均 ~2.27 s） | 这就是 streaming 要消除的部分 |

### 1.2 上传（与带宽小节一致）

| 项 | 实测 |
|---|---|
| **487.6 MB / 层**（465 MiB，即 19.5 GB / 40 层） | pinned H2D **6.5 GB/s** ⇒ **75 ms/层** |
| 40 层总上传量 | 19.5 GB ⇒ 3.0 s（可被 7.1 s 计算完全掩盖） |
| D2H（KV+SSM 迁移 387 MiB） | 4.4 GB/s ⇒ **80 ms**（阶段切换） |

### 1.3 全流式 prefill 估算（4096 token）

| 项 | 时间 |
|---|---|
| 计算（30×99.1 + 10×415.8） | **7.13 s** |
| 上传（19.5 GB @6.5，与计算重叠） | ~0（每层 75 ms < 99/416 ms），尾差 ~0.2 s |
| **合计** | **7.1–7.4 s**（≈560 tok/s） |
| 当前基线（13/40 层 GPU） | 85.1 s（48 tok/s） |
| **预期收益** | **11–12×** |

## 2. 为什么吞吐只有 10–16%（根因）

1. **MoE expert GEMM 的 M 太小**：M=4096 时每个 expert 平均 128 行；24 层 GDN 的 expert GEMM 拆成 256 个 M≈128 的小 GEMM（每层 768 次 kernel launch：gate/up/down × 256 experts），Q4_K 反量化 + 小 GEMM 的边界成本主导。
2. **full-attn 层的因果 attention 4096×4096 只有 ~1.2 TF/s**：每层 ~274 GFLOP 的 QK/AV 却要 317 ms（attention 部分 ≈3% 峰值），说明当前 prefill attention kernel 的长上下文 tiling 效率很低（与 9B 4096-token 3.27 s 的现象同源：9B 的 dense GEMM 是 23 TF/s，但 4096-token 里有 ~10% 是 attention）。
3. 结论：**这条路要走完（gate ③ ≤4 s），需要 edge-kernels 做两件事**：① MoE grouped-GEMM（把 256 个 M=128 的 expert GEMM 合成一个 batched/grouped GEMM，目标 ≥2.5×）；② 因果 attention prefill kernel 的 tiling/online-softmax 优化（目标 ≥2×）。即使不做，**7.1–7.4 s 也已经能过 gate ②/④**（vs 85.1 s 的现状是 11–12×）。

## 3. 给 lead 的建议（gate 决策）

- **建议继续第 2 步（②layer-major 重构）**，目标先按 **≤8 s（gate ②）**、**≥5×（gate ④）** 验收；把 **gate ③ 的 ≤4 s 拆成"依赖 kernel 优化"的后续项**（交 edge-kernels），因为 7.1 s 的计算已经是当前 GPU kernel 的上限。
- ② 的实现方案（基于本数据）：
  1. `prefill_stream_gpu` 开关（默认 off）：单 pass rows=prompt；对 `cpu_begin==0` 的 27 层，把该层 465 MiB 专家量化字节从 host RAM 以双缓冲 `upload_async` 送入 staging（930 MiB VRAM），临时把该层 `q_experts/all_ptr_idx` 指向 staging，复用现有 GPU MoE 内核；层结束后指针复位。
  2. **注意 rows 上限**：本次实测单 pass 4096 rows 需要释放 expert 驻留（`ENGINE_NO_VRAM_EXTEND=1` + 少放 5 层）；streaming 模式下 VRAM 预算：fixed 1.65 GiB + KV 0.32 + act 1.66（4096 rows 实测占用）+ staging 0.93 + margin 1.2 ≈ 5.8 GiB ⇒ 剩余 ~6 GiB 可给 decode 保持 13 层专家驻留（6.0 GiB，刚好）→ 设计上需要把 decode 驻留图层数从 13 降到 ~12（或 prefill 前临时释放，prefill 后重传——但重传 13 层 = 6 GB ≈ 1 s，不划算）。
  3. 验收：短 prompt（16/64）token 与现路径一致；4096-token ≤8 s；512/1024/2048/4096 四档 ≥5×；decode 不回退。
- 若 lead 认为 gate ① 吞吐未过就不能继续：替代选项是先把 **MoE grouped-GEMM + prefill attention** 做了再回来（预计 2.5–3.5 s 上限）；但那是 edge-kernels 的工作，且不影响 ② 的调度重构（两者可并行）。

## 4. 复现

```bash
# 单 pass per-layer（M=4096，8 GPU 层）
ENGINE_NO_VRAM_EXTEND=1 ENGINE_DBG_PREFILL_LAYERMS=1 ./build/engine.exe run <35B.gguf> \
  --ids <4096 ids> --n 2 --ctx 8192 --prefill-rows 4096 --gpu-layers 8 \
  --dev-route --layer-graph-auto
# 上传/带宽
build/bench_h2d.exe --chunk-mb 1024 --iters 8
```
