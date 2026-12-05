# P/D 分离可行性 spike：prefill 完全交给 GPU（streaming prefill）

> 执行：prefill-fast｜日期：2026-12-05｜状态：**第 1 步测量 spike**（未改默认路径，独立 worktree 分支 `feat/pd-split-spike`）
> 目标：判断"prefill 阶段把 host 侧专家逐层流式搬上 GPU、decode 保持现有 CPU+GPU 分层"是否值得进入第 2 步原型。

## 0. 结论（四个直接回答）

| 问题 | 回答 |
|---|---|
| **关键路径是带宽还是算力** | **都不是瓶颈，当前基线的 CPU expert 路径才是瓶颈**。硬上限：27 个 CPU 层专家 13.16 GB ÷ **6.5 GB/s = 2.03 s**；35B 全 GPU prefill 算力 ≈ 24.6 TFLOP ÷ **~23 TF/s**（9B 实测标定）= **1.07 s**。完美重叠 ⇒ 4096-token ≈ **2.0–2.3 s**（带宽略主导；用空闲 VRAM 预放置后变算力主导 ~1.2–2.2 s）。 |
| **35B streaming prefill 预期 tok/s** | **4096 token：1780–1950 tok/s（无预放置）/ 1860–2800 tok/s（6.9 GiB VRAM 预放置）**；即使调度粗糙、算力打 6 折，也有 **1200–1400 tok/s**。 |
| **是否值得进第 2 步原型** | **强烈值得**。当前实测基线 4096-token prefill = **85.1 s（48.1 tok/s）**（见 §3，生产参数复测 85.1 s，与默认参数一致），streaming 预期 **−97% 时延 / 35–40×**。放弃门槛（lead 要求 <1.5× 即放弃）：**按实测基线，只要 H2D ≥ 0.17 GB/s 就能过 1.5×**——本机 6.5 GB/s 是门槛的 38 倍，**不存在带宽性放弃条件**。真正的风险在第 2 步的调度重构与全 40 层 GPU kernel 覆盖（§5/§6）。 |
| **最大风险** | ① prefill 当前按 **row-chunk（512 行）** 执行，直接加 streaming 会让专家按 chunk 重复上传 8 次（16 s，方案失效）⇒ 必须先改 **layer-major/单 pass**；② VRAM 峰值（staging+预放置+激活）≈5–12 GiB 需动态预算；③ 30 层 Gated DeltaNet 的 GPU prefill kernel 目前只覆盖 13 个 GPU 层。 |

## 1. 测试环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA RTX 3060 12 GB（sm_86），测量时独占（free ≥ 11 GiB） |
| PCIe | **Gen3 x8**（传输中采样 `pcie.link.gen.current=3`、`width.current=8`；`width.max=16` 但链路实际 x8，硬件/插槽拓扑决定，无法 idle 重训提到 x16） |
| 模型 A（目标） | 35B-A3B Q4_K/Q6_K 混合 GGUF：total 20.33 GiB = **fixed 1.65 GiB + experts 18.16 GiB**；40 层 = 10 full-attn + 30 Gated DeltaNet；256 experts、top-8 + 1 shared；hidden 2048；KV 40,960 B/token（ctx 8192 ≈ 320 MiB）；SSM state ≈ 67 MiB |
| 模型 B（参照） | Qwen3.5-9B Q5_K_M：全权重常驻 VRAM（free 5.7 GiB），GPU-only prefill |
| 工具 | `tools/bench_h2d.cpp`（新增）、`tools/run_prefill_baseline.sh`（新增）、`engine run --ids <N> --n 2` 的 `[time] prefill` |

## 2. 硬上限：host→VRAM 带宽

命令：`build/bench_h2d.exe --chunk-mb 1024 --iters 8 --file <35B.gguf>`（每档 best-of-8）

| chunk | pinned sync | pageable sync | pinned 双缓冲 queued |
|---|---|---|---|
| 2 MB | 6.3 GB/s | 5.6 GB/s | 6.4 GB/s |
| 8 MB | 6.4 | 6.0 | 6.5 |
| 64 MB | 6.5 | 6.3 | 6.5 |
| 256 MB | 6.5 | 6.3 | 6.5 |
| 512 MB | 6.5 | 6.3 | 6.5 |
| 1024 MB | 6.5 | 6.3 | 6.1 |

- **H2D ≈ 6.5 GB/s**：pinned/pageable 差异小，双缓冲排队不提升 ⇒ 链路饱和，不是提交开销。
- **D2H ≈ 4.6 GB/s**（335 MB KV 实测 76.8 ms）。
- 文件→pinned（冷读 512 MB）= 1.2 GB/s（只影响装载；prefill 流式源是已驻留 host RAM 的量化副本）。
- PCIe 复测方法：**传输过程中**并发采样 `nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current`（idle 会显示降速 gen=1，必须在拷贝时看）+ `bench_h2d`。
- **历史更正**：旧文档"PCIe 12 GB/s"偏乐观（x16 拓扑或不同方向数字）；本机实测按 **6.5 GB/s** 计。

## 3. 当前分层放置的 prefill 基线（实测，重点）

命令：`engine run <model> --ids <N tokens> --n 2 --ctx 8192 [生产 flags]`；`[time] prefill`。

**35B（auto 放置：13/40 层 GPU + 16 GPU experts/层）**

| prompt tokens | 默认 flags prefill | 生产 flags* prefill | tok/s |
|---|---|---|---|
| 512 | 12,210.5 ms | 10,281.1 ms | 41.9 / **49.8** |
| 1024 | 24,999.2 ms | 20,403.3 ms | 41.0 / **50.2** |
| 2048 | 41,342.5 ms | （未测） | 49.5 |
| 4096 | 85,249.1 ms | **85,137.2 ms** | 48.0 / **48.1** |

\* 生产 flags = `--gpu-layers -1 --win-affinity 2 --cpu-int8 1 --win-priority 1 --dev-route --layer-graph-auto`（与 `tools/bench_35b_engine.sh` 一致；放置不变，仍是 13/40）。

**9B（全 GPU 驻留，作算力标定）**

| prompt tokens | prefill | tok/s | effective TFLOP/s (2·9e9·tok/s) |
|---|---|---|---|
| 512 | 558.1 ms | 917 | 16.5 |
| 1024 | 841.3 ms | 1217 | 21.9 |
| 2048 | 1528.4 ms | 1340 | 24.1 |
| 4096 | 3267.4 ms | 1253 | 22.6 |

**结论：35B 当前 prefill ≈ 48–50 tok/s（4096 token 要 85 s），比历史假设的 250–500 tok/s 差 5–10×。**
原因：27/40 层的 expert 计算走 host CPU 的 prefill 路径（逐 token/低并行 GEMM；生产 flags `--cpu-int8 1` 无明显改善），这正是 streaming prefill 应当消除的瓶颈。9B 数据说明**同一 GPU 上全 GPU prefill 有效算力 ~23 TF/s**。

## 4. streaming prefill 理论

### 4.1 流量

| 方案 | 字节 | @6.5 GB/s |
|---|---|---|
| 全部专家（含 GPU 层） | 19.50 GB | 3.00 s |
| **仅 27 个 CPU 层专家** | **13.16 GB** | **2.03 s** |
| 预放置 6.9 GiB 后剩余 | 5.76 GB | **0.89 s** |

### 4.2 算力

- 35B FLOPs ≈ 2 × 3e9 × 4096 = **24.6 TFLOP**（4096 tokens）。
- 有效算力 ~23 TF/s（9B 实测 22.6–24.1）⇒ **1.07 s**；MoE grouped-GEMM 每 expert 平均 128 行（M=128），效率打 5–6 折 ⇒ **1.8–2.1 s** 保守。

### 4.3 预期

| 形态 | 关键路径 | 4096 tokens | tok/s | vs 基线 85.1 s |
|---|---|---|---|---|
| 流 27 层，无预放置 | max(2.03, 1.07–2.1) = 2.03–2.1 s | ~2.1–2.3 s | **1780–1950** | **37–40×** |
| 流 27 层 + 6.9 GiB 预放置 | 算力 1.07–2.1 s | ~1.5–2.3 s | **1780–2800** | **37–56×** |
| 保守（算力 6 折、overlap 80%） | ~2.6–3.2 s | ~3.0–3.5 s | **1200–1400** | **24–28×** |

**关键路径结论**：在"把 CPU 层专家搬上 GPU"这件事上，**x8 带宽（2.03 s）与 GPU 算力（1–2 s）同量级**，二者谁主导取决于 MoE GEMM 效率；但两者都远好于当前基线（85 s）。**第 2 步的优先级：① layer-major 单 pass 调度（否则 8× 流量）＞ ② 全 40 层 GPU kernel 覆盖 ＞ ③ 预放置/双缓冲（进一步 -0.9 s）**。

### 4.4 放弃门槛（量化，按 lead 要求）

- 收益 ≥1.5× ⇔ max(S, C) ≤ B/1.5。以实测 B=85.1 s：需 max ≤ 56.7 s ⇒ **H2D ≥ 0.23 GB/s**（或算力 ≥0.43 TF/s）——本机 6.5 GB/s / 23 TF/s 分别高出 **28× / 53×**。**按本机实测，不存在带宽性放弃条件。**
- 若换到"历史上假设的" 250 tok/s 基线（B=16.4 s），门槛是 H2D ≥ 1.2 GB/s，本机仍 5× 富余。
- 真正该放弃的条件是**实现层面**：若第 2 步发现 30 层 GDN 无法在 GPU prefill 上跑（或 layer-major 重构不可行），则方案不成立——这不需要带宽门槛。

## 5. 架构前置条件：当前 prefill 是 row-chunk 的（关键发现的坑）

`src/runner.cpp`：`rows_ = prefill_rows`（默认 512，按 VRAM 自适应），prefill 以 chunk 为单位依次走完所有层（chunk-major）。
**直接把 streaming 挂到现有循环 ⇒ 每层专家按 chunk 重复上传 8 次（4096/512），流量 ×8 = 16 s ⇒ 方案失效。**
第 2 步必须改为 **layer-major / 单 pass**：

- 单 pass rows = prompt（≤4096），每层专家只流一次。
- 激活估算（不含 vocab logits，logits 只算最后一行）：4096 × 184,320 B ≈ **756 MB**；加 staging（2×465 MiB）+ KV（320 MiB）+ fixed（1.65 GiB）≈ **3.9 GiB**，12 GiB 内 ✓（vocab 248k × 4 B 的 logits 矩阵若按每行算会 4 GB，必须避免）。
- 需处理：attention/KV 写入顺序（按层、chunk 内 KV 追加语义不变）、30 层 GDN 的 conv/scan 全 rows GPU 化、MoE 路由与 expert 分组的 row 覆盖。

## 6. 风险表

| 风险 | 量化 | 缓解 |
|---|---|---|
| **VRAM 峰值** | fixed 1.65 GiB + GPU 层专家 0.37 GiB + staging 0.91 GiB + KV 0.31 GiB + 激活 0.74 GiB + margin 1.2 GiB ≈ **5.2 GiB**；预放置上限 ≈ 6.9 GiB（全用则峰值 ~11.9/12 GiB，很紧） | 预放置按实际 free VRAM 动态限幅、保留 margin；失败回退现有路径 |
| **PCIe 争用** | x8 单流已饱和（6.5 GB/s）；decode 侧预取若并发会分带宽 | prefill 期间暂停 decode 传输；单流 |
| **KV/SSM 迁移** | 320 MiB KV + 67 MiB SSM ≈ 387 MiB，D2H 4.6 GB/s ≈ **84 ms**（不是 30 ms） | 与首个 decode token 计算重叠；或 decode 前重新放置 |
| **精度/逐位一致** | 流式拷贝原始量化字节（Q4_K/Q6_K 未反量化）⇒ 权重位不变；但当前基线 CPU expert GEMM 与 GPU GEMM 累加顺序不同 ⇒ **与现有基线 logits 不可能逐位一致** | 验收改为"与全 GPU 放置路径逐位一致"或给现有路径 rel_l2 容差；保留开关+自动回退 |
| **GDN 全层 GPU 化** | 30 层 SSM 的 GPU prefill kernel 现只覆盖 13 个 GPU 层；conv/scan 全 rows 需验证 | 先 10 个 full-attn 层 + GPU 层 SSM，再扩 30 层；不行则只 stream attention+dense 层 |
| **调度重构** | §5：不改 row-chunk ⇒ 8× 流量（16 s），方案失效 | 第 2 步第一项工作；可先做 512/1024 单 pass 原型验证 |
| **并发残留进程** | 本次两次被旧 MTP benchmark 的 `llama-server`（PID 3980/父 python）占用 ~10 GB | 跑前 `nvidia-smi` + `query-compute-apps` 检查；报告 lead 协调，不自行 kill |

## 7. 第 2 步建议（若批准）

1. **成本证明（1–2 天）**：不改调度，在 512-token prompt 上手工把 1 个 CPU 层的专家上传→用现有 GPU expert kernel 算→测单层流式/计算时间（验证 6.5 GB/s 与 overlap 假设）。
2. **layer-major 单 pass 重构**（关键路径）：rows=prompt、logits 只最后一行；用现有 9B 路径做数值回归（同 prompt 对比 9B GPU 结果）。
3. 双缓冲预取 + 空闲 VRAM 预放置（可选）。
4. 验收：35B 同 prompt 对比"现有分层"与"streaming" logits（rel_l2/argmax）+ 512/1024/2048/4096 四档 tok/s；失败自动回退。
5. decode 不动（本 spike 范围外）；确认阶段切换开销（84 ms 量级）。

## 8. 复现

```bash
# 编译 bench（独立目标，不进 build.sh）
$PY -m ziglang c++ -std=c++17 -O2 -Iinclude src/cuda.cpp src/config.cpp src/json_parse.cpp \
  tools/bench_h2d.cpp -o build/bench_h2d.exe
# 带宽 + PCIe（传输时并发采样）
build/bench_h2d.exe --chunk-mb 1024 --iters 8
nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv,noheader
# 基线（四档，35B / 9B）
bash tools/run_prefill_baseline.sh "${MODEL_DIR}/<35B>.gguf" qwen35_35b 8192
# 模型事实
engine info <35B.gguf>
```
