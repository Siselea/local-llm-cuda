# MoE grouped-GEMM 诊断与方案（prefill，35B 256 experts）

日期：2026-12-05（任务：MoE grouped-GEMM；窗口约束下只做了小显存合成测量，未跑 35B）

## 1. 任务目标
35B prefill 每层 MoE：256 个 expert，Q4_K 权重，routed 行数 M≈128/expert，
每层 MoE FLOPs ≈ 206 GFLOP（gate 68.7 + up 68.7 + down 68.7）。当前实测 ~2.3 TF/s
（~99 ms/层）。目标 ≥8 TF/s（≤55 ms/层 → streaming 全预算 4.98s → ~3.5s）。

## 2. 实测：现有路径各阶段（合成 shape，H=2048, I=512, M=128, 256 experts）
benchmark：`tests/bench_moe_grouped.cpp`（已提交，`./build/bench_moe_grouped.exe`）

| 阶段 | 实测（256 experts 合计） | 说明 |
|---|---|---|
| `quant_gemm`（现 SIMT 32×32 tile，自研 G1） | gate 118 ms / down 63 ms | **0.58 / 1.09 TF/s**，明显太慢 |
| f16 slab 路径：Q4_K→f16 dequant（`dequant_q4k_f16_x8`） | 3.7 ms / 每个矩阵 | ~145 GB/s 写 f16 |
| f16 slab 路径：cublas f16 GEMM（`gemm_f16_nt_ld`） | 4.85 ms / 每个 gate 矩阵 | 68.7 GFLOP / 4.85 ms = **14.2 TF/s** |
| dequant + GEMM 串行 | 7.5 ms / 每个矩阵 | 9.2 TF/s |
| down 形状（M=128,N=2048,K=512） | dequant 3.35 + gemm 5.37 = 7.6 ms | — |
| **整层理想值（gate+up+down，无 launch/gather 开销）** | **22.6 ms** | **9.1 TF/s** ✓ 已超过 8 TF/s 门 |

**结论：不需要新的计算 kernel。** 现有 cublas f16 tensor-core GEMM 在 expert 形状上本身
就有 14 TF/s，dequant 后串行也有 9.2 TF/s；整层理论上限 9.1 TF/s。当前 2.3 TF/s 的差距
几乎全部来自**逐 expert 的碎片化执行开销**：

- 每个 expert 每层：dequant 1 次 + f32→f16 激活转换 1–2 次 + cublas GEMM 1 次 + gate/up/down
  共 3 组 ⇒ ~5–6 次驱动调用/expert ⇒ **~1400–1600 次 launch/层**；
- WDDM 下每次 kernel/cublas launch 约 15–25 µs（此前 decode 预算审计实测 cuLaunchKernel
  ~10–11 µs、cublas 更高）⇒ 仅提交开销就 25–40 ms/层；
- 此外每个 expert 单独 gather 一次激活行（256 次 gather），gate/up 各自重复 f32→f16 转换。

## 3. 方案（推荐：批处理，而非重写 GEMM）
用“分批 dequant + grouped/batched GEMM”消除碎片化，计算仍走已验证的 cublas f16 tensor core：

1. **一次 gather + 转 f16**：`A_all[all_idx][H]` 一次 kernel（nact 行 × H，f16）；
2. **分批（B=32 experts）**：
   - dequant：一次 kernel 处理 B 个 expert 的 gate（或 up/down）权重 → 连续 f16 slab
     （多源指针数组；B×I×H×2B = 67 MB，B×H×I×2B = 67 MB，VRAM 可接受）；
   - GEMM：一次 **cublasLtGroupedGemm**（每 problem 的 m 用 `exp_off` 差值，不同 expert
     m 不同；这是 grouped API 相对 strided batched 的关键优势），A/C 用指针数组；
   - `silu(gate)*up` 融合：可在 gate/up grouped GEMM 后一个 kernel（nact×I）；
3. **down** 同样分批 dequant + grouped GEMM；
4. **一次 scatter**（nact 行加权 scatter 到 xout_，现有 `scatter_add_weighted` 已支持）。

每层 launch 数：1 gather + 3×(8 dequant + 8 grouped) + 1 silu + 1 scatter ≈ **51**（vs ~1500）。
预计：计算 22.6 ms + 分组/双流重叠后开销 2–5 ms ⇒ **~25–28 ms/层 = 7.4–8.2 TF/s**；
若 dequant 与 grouped GEMM 双流重叠（dequant 3.7ms 可完全隐藏在 GEMM 4.85ms 后），
可到 **~20–22 ms/层 ≈ 9.4–10.3 TF/s**，稳过 8 TF/s 门。

所需改动（预估 1–1.5 天）：
- `src/cublas.cpp/h`：绑定 cublasLt（`cublasLtCreate/Matmul/GroupedGemm`、layout/plan 缓存），
  新增 `gemm_f16_grouped(...)`；Windows 上用已有的 nvidia pip `cublasLt64_12.dll` 动态加载。
- `include/engine/kernels.h`：多源 dequant kernel（`dequant_q4k_f16_multi` 等，按类型），
  gather+f16 kernel，可选 gate/up 合并写。
- `src/runner.cpp`：**run_moe 的 prefill GPU-expert 分支**改为上述批处理流程
  （当前是 `for e: gather→matmul×2→silu→matmul→scatter` 逐 expert 循环）。
- 验证：合成 benchmark（本文件所列 shape，目标 ≥8 TF/s）、与现路径 logits rel_l2<1e-5、
  `gen_regression` 10/10（需 35B 窗口）。

风险/备选：
- cublasLt grouped 在 Windows WDDM 下是否稳定（需实测）；备选方案：按 m 分桶后用
  `cublasGemmStridedBatchedEx`（同桶内 m 相同，pad 到桶上界），代价是少量 pad 浪费。
- **文件冲突**：`run_moe` prefill 分支在 `src/runner.cpp`，prefill-fast 正在重构该文件；
  建议二选一：① 由我改该分支、prefill-fast 先冻结该区域；② 我交付 kernels.h + cublas
  + 设计，由 prefill-fast 在他们的 layer-major 重构中接入（他们的重构本来就要重排
  per-expert 工作，接入 grouped 更自然）。**当前我先只提交诊断/benchmark + 本方案，不动
  runner.cpp**，等 lead 决定。

## 4. 已提交
- `tests/bench_moe_grouped.cpp`（合成 stage benchmark）+ `build.sh` 构建行。
- 本报告。
