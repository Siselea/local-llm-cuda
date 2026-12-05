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


---

## 5. 组件交付（分支 feat/moe-grouped-components，供 prefill-fast 接入）

按 lead 决定（方案 B）：只交付组件 + 接口，**不改 `src/runner.cpp`**。

### 5.1 `cublas::gemm_f16_nt_grouped`（src/cublas.cpp / include/engine/cublas.h）
```cpp
struct GroupedGemm {
  const void* A;   // [m_i, k] fp16 row-major（该 expert 的激活行，可指向 gather slab + 偏移）
  const void* B;   // [n, k]   fp16 row-major（expert 权重 slab + 偏移）
  float* C;        // [m_i, n] f32 row-major（输出，可带偏移）
  int m;           // 每个 problem 的行数（expert 的 token 数，可不同）
};
bool grouped_supported();
void gemm_f16_nt_grouped(const GroupedGemm* problems, int count, int n, int k, void* stream);
```
语义：`C_i = A_i * B_i^T`（f16 输入、f32 累加），一次调用覆盖所有 expert GEMM。

**实测发现**：pip 的 cuBLAS 12.9.2.10 虽然导出 `cublasGemmGroupedBatchedEx`，但对 f16 配置
**即使 count=1 也返回 `CUBLAS_STATUS_NOT_SUPPORTED` (15)**（alpha/beta host/device 两种约定、
单/多 problem 均试过；cublasLt 的 `cublasLtGroupedGemm` 在本 DLL 导出表中不存在）。
因此该接口内部**透明回退**：4 个 worker stream 轮转提交 per-problem `gemm_f16_nt_ld`，
用 `cuda::Event` 与调用者 stream 排序（数值逐位一致）。CPU 提交被 GPU 计算掩盖；未来
cuBLAS 支持 grouped 时自动走 grouped（调用方无需改动）。

### 5.2 kernels.h `kMoeGrouped`（NVRTC 模块需含 `kQuantCommon + kDequantF16 + kMoeGrouped`）
```cpp
moe_gather_f16(x_f32[n_tokens][H], idx[nact], out_f16[nact][H], nact, H);
  // out[r] = x[idx[r]]（router 的 all_idx），一次前向只需一次
moe_dequant_q4k_f16_multi(srcs_dev, out_f16, blocks_per_expert, experts);  // 同 q5k/q6k
moe_dequant_q8_0_f16_multi(srcs_dev, out_f16, blocks_per_expert, experts);
```
`srcs_dev` 为 device 指针数组（每个 expert 一个 device 源指针；用 `cuda::Buffer` 上传）。
Q4_K/Q5_K/Q6_K 输出 `uint4*`（32 uints / 256 值），Q8_0 输出 `unsigned short*`（32 值/块）。

### 5.3 测试 `tests/test_moe_grouped.cpp`（build.sh + verify.sh 已接入）
合成 Q4_K + 8 experts（m 不同：3/5/7/9/11/13/9/7）+ 32 token 路由：
参考走现有 per-expert 路径（gather→f32→f16→每 expert dequant→cublas GEMM→silu→dequant→
GEMM→加权 scatter）；grouped 走上述组件。结果 **GREEN (4 checks, rel_l2 = 0.000e+00，
与 per-expert 路径逐位相同)**。

### 5.4 prefill-fast 接入步骤（只改一个函数，不碰调度）
1. `init()` 注册 `moe_gather_f16`、`moe_dequant_*_multi`；NVRTC 源码加 `kernels::kMoeGrouped`。
2. GPU-expert prefill 分支内按批 B=32：
   - 每批 3 组指针数组 + multi dequant → 3 个连续 f16 slab（35B B=32 时各 67MB，复用缓冲）；
   - `moe_gather_f16(hn_, all_idx, ax_f16, nact, hidden)`（全层一次，跨批复用）；
   - `GroupedGemm probs[B]`：A=ax_f16+exp_off[e]*hidden*2，B=slab+e*I*hidden*2，
     C=gate+exp_off[e]*I，m=exp_off[e+1]-exp_off[e]；`gemm_f16_nt_grouped(probs,B,I,hidden,
     cuda::current_stream())`（gate；up 同）；silu 后用现有 `f32_to_half` 转 f16 再做 down
     （n=hidden,k=inter）；scatter 用现有 `scatter_add_weighted`。
3. 每层 launch 数：1 gather + 3×(8 dequant + 8 grouped) + 1 silu + 1 cvt + 1 scatter ≈52
   （当前 ~1500）。按第 2 节实测，预计 25–28 ms/层（7.4–8.2 TF/s），重叠后更低。

### 5.5 遗留
- down 前的 f32→f16 转换可用 `silu_mul_f16` 融合（省 ~0.1ms）。
- 真实 35B 每层计时验收在 prefill-fast 集成后、窗口恢复时进行。
- `tests/bench_moe_grouped.cpp`（诊断 benchmark）也已带入本分支，供复测各阶段耗时。
