# Qwen4-35B-A3B (qwen4exp) 热/冷专家 pin — 确定性修复与实测 — 2026-12-19

模型：`D:\qwen4-test\trunk40-UD-IQ4_XS.gguf`（18.55 GiB）+ PLE 表
`D:\qwen4-test\Qwen4-35B-A3B-UD-Q4_K_XL-shard2.gguf`。RTX 3060 12 GiB。

## 结论

- 按路由频率把每层 Top-N 专家 pin 在 GPU、其余专家的量化 slab 留在主机内存，
  **本机最好约 148–150 ms/token（pin48/64）**；默认 auto placement 197.4 ms/token
  ⇒ **约 1.33× 提速**（`--n 16 --ctx 1024`，默认线程）。prefill 同步从 995.8 ms 降到
  827–905 ms。
- 这条路径之前测不出一致结果，**根因是一个和 pin 无关的 qwen4exp prefill 确定性缺陷**：
  `gd_norm_qk` 里 4 个 warp 的 `atomicAdd` 求和次序不固定。修复（固定序归约）后两跑
  逐位一致。
- pin 路径相对全 CPU 基线的差异是 fp32 舍入级的（layer0 `moeOut` 最大绝对差 1.9e-5；
  layer0 interior 逐位相同），逐层累积到 layer39 约 3.6% 后 greedy 首 token 会不同；
  这**不是**排列映射错位。pin 结果本身可重复。
- 与已提交的 `308b59e`（pin 合并）相比，本次只改了 `gd_norm_qk` 和一条调试打印
  （`ENGINE_DUMP_LOGITS`）。
- 后续（§5）：给融合 MoE 内核补上 IQ4_XS（T=5）后，pin 路径 decode 从 148–155 降到
  **74–76 ms/token（pin48/64）**，对默认 auto 197.4 是 **约 2.6×**，对融合前的 pin 是
  **1.65–2.02×**；输出 token 与融合前逐位一致。
- 再后续（§6）：`tiny_sk_max_nout` 默认 128→2048 后，pin48/64/128 中位
  **55.8–57.7 ms/token（17–18 tok/s）**，对默认 auto（168.8）约 **3.0×**，对融合前 pin
  约 **2.6–2.7×**；生成 token 不变。

## 1. 阻断缺陷：prefill 非确定性（gd_norm_qk）

现象：同一个 `--ids 760,6511,314,9338,369 --n 1 --ctx 1024` 的 prefill，两跑 logits
不同。用 `ENGINE_Q4_DBG=1 ENGINE_Q4_DUMP=1` 把两跑逐层 dump 后做逐文件比较
（`build\cmp_dumps.py` / `build\growth.py`）：最先分叉的是 layer0 的 `branchA`（6.7e-4），
在此之前 `lin_o_raw` 3.7e-9、`lin_qn` 7.45e-9 只是浮点末位；再往前 `lin_q`/`lin_k`
逐位不同 ⇒ 源头是 GDN 的 q/k 归一化内核。

`include/engine/kernels.h` `gd_norm_qk`（qwen35/qwen4exp 共用，block 128 线程 / 4 warp）：
每个 warp 求 `sq`/`sk` 的局部和，然后 4 个 warp 各自 `atomicAdd(&sh[0], sq)`。4 个
atomic 的到达顺序由调度决定，结果按最后几位 ulp 变化；qwen4exp 的 40 层与 4-stream HC
把它放大到不同 argmax。

修复（固定序归约，不依赖 atomic）：

```
__shared__ float part[8][2];
const int wlane = threadIdx.x >> 5;
const int nwarp = (blockDim.x + 31) >> 5;
...warp 内 shuffle 归约后...
if ((threadIdx.x & 31) == 0 && wlane < 8) { part[wlane][0] = sq; part[wlane][1] = sk; }
__syncthreads();
if (threadIdx.x == 0) {
  float a = 0.f, b = 0.f;
  for (int u = 0; u < nwarp && u < 8; ++u) { a += part[u][0]; b += part[u][1]; }
  sh[0] = a; sh[1] = b;
}
```

修复后验证（`--gpu-layers 0 --no-vram-extend --threads 1`，T=5 prompt，n=1）：
两跑 logits 逐位一致

```
[logits] 325:7.671064 2131:6.605107 13014:6.043237 346:5.700385
         3440:5.649271 117578:5.514618 112922:5.408424 98643:5.353559
```

n=16：全 CPU 两跑完全一致 `325 3296 3296 631 631 631 631 631 603…`；
`--expert-pin-file build\q4_pin32.json --expert-pin-top 32` 两跑一致
`69961 3296 3296 631 631 631 631 631 603 603…`。

## 2. pin 正确性（修复后）

- 排列映射：pin32 vs 全 CPU baseline 的 layer0 dump —— `h_interior` 逐位相同，
  `moeOut` 最大绝对差 `1.9e-5`，`h_out` `2.44e-5`（相对 1.1e-5）；逐层相对差从
  layer0 的 1.1e-5 增到 layer39 的 3.6%（h_out maxdiff 7.11 / max 196）。GPU 上跑
  Q4_K dequant-GEMV 与 CPU 上跑 IQ4_XS dequant-GEMV 的舍入顺序不同，误差被 40 层放大
  到改变首 token argmax；之后 token 很快回到同一条流（`3296 3296 631 631…`）。
  换言之：**首 token 不同是数值误差，不是逻辑错误**（layer0 已对齐到 1e-5）。
- 修复前观察到的 “pin 输出变成 prompt 自复制 / 多次跑不一致”，是 gd_norm_qk 的
  非确定性与 pin 耦合后的表象；修复后同配置两跑逐位一致。
- 回归：修复后 `D:\p0\py312\python.exe tools\check_expert_pin.py` 仍 PASS（tiny fixture，
  top=2，coverage 70.0%）。tiny fixture 上 pin on/off tokens 相同；35B 真实排列则因
  §2 的 fp32 舍入差而在首 token 分叉，不是逻辑错误。

## 3. 性能（修复后；默认线程，`--ids 760,6511,314,9338,369 --n 16 --ctx 1024`）

| 配置 | 专家显存 | coverage | prefill ms | decode ms/token |
|---|---|---|---|---|
| auto（`gpu_moe_layers=8/40`） | fixed 2.23 GiB + 8 层 | — | 995.8 | 197.42 |
| pin16 | 1.02 GiB | 81.4% | — | 164.85 |
| pin32 | 2.03 GiB | 95.2% | — | 155.39 |
| pin64 | 4.06 GiB | 99.9% | — | 153.74 |
| pin96（自动降级→48） | 3.05 GiB | — | 905.2 | **148.61** |
| pin128（自动降级→64） | 4.06 GiB | — | 827.0 | 150.24 |

- coverage 来自 `tools/expert_pin.py`：top16 81.4% / top32 95.2% / top48 98.5% /
  top64 99.9%（68 token trace，256 专家 top-8 × 40 层）。
- pin96/128 申请 6.09 / 8.13 GiB 时被 placement 自动降级到 48 / 64
  （`[placement] expert_pin: 96/layer needs 6.09 GiB (free 10.97) - degrading to 48`）。
- 与 `--gpu-layers 0 --no-vram-extend --threads 1` 的全 CPU 对照：prefill 6796 ms、
  decode 1608 ms/token（1 tok/s）；pin32 同条件下 4179 ms / 215.85 ms/token。
- 上表是融合 IQ4_XS 内核**之前**的 pin 读数（per-expert 的 dequant→cublas sgemm 路径）；
  §5 的融合内核上线后同一配置再降 1.26–2.02×。

## 4. 复现

```
set ENGINE_EXPERT_TRACE=build\q4_trace_pin.json
build\engine.exe run "D:\qwen4-test\trunk40-UD-IQ4_XS.gguf" --ids 760,6511,314,9338,369 --n 64 --ctx 1024 --no-interactive
D:\p0\py312\python.exe tools\expert_pin.py build\q4_trace_pin.json --top 32 --out build\q4_pin32.json
build\engine.exe run "D:\qwen4-test\trunk40-UD-IQ4_XS.gguf" --ids 760,6511,314,9338,369 --n 16 --ctx 1024 --no-interactive --expert-pin-file build\q4_pin32.json --expert-pin-top 32
build\engine.exe run "D:\qwen4-test\trunk40-UD-IQ4_XS.gguf" --ids 760,6511,314,9338,369 --n 1 --ctx 1024 --gpu-layers 0 --no-vram-extend --threads 1
set ENGINE_DUMP_LOGITS=1  (run 时把 top-8 logits 打到 stderr)
```

读数为 `--ids` prompt 的 5 个 id；`--n 16` 是生成 16 个新 token（含 prompt 不算）。

## 5. 后续优化：IQ4_XS 融合 MoE 内核（2026-12-19）

**动机**：qwen4exp 的专家 gate/up 是 IQ4_XS（type 23）、down 是 Q4_K，而 `kMoeFused` 的
`qrow_dot` / `qrows4` 模板原先只实例化 T=0..4（Q4_K / Q5_K / Q6_K / Q8_0 / Q5_1）。
`runner.cpp` 的 `type_id` 对 IQ4_XS 返回 -1 ⇒ `can_fuse` 与部分 GPU 的融合分支全部关闭，
decode 每个专家要 `dequant_iq4_xs` 再 cublas sgemm。kernel prof（ENGINE_KPROF=1，pin32）：
`dequant_iq4_xs` 40.67 ms / 628 calls = 22.6%，是第一热点。

**改动**（未改数值约定）：

- `include/engine/kernels.h`：`qrow_dot` 与 `qrows4` 新增 T=5（IQ4_XS：136 B / 256 值 /
  8 个 32 值子块；lane→nibble 映射与 `dequant_iq4_xs` 完全一致），`qrow_t` / `qrows4_t`
  分派 t==5，`qrows4` 的 row_bytes 也加 T==5 分支；`iq4nl_lut` 从 `kDequantIQ4` 移到
  `kQuantCommon`（`kMoeFused` 现在依赖它，只拼 `kQuantCommon + kMoeFused` 的测试模块
  才不会缺符号）。
- `src/runner.cpp`：3 处 `type_id` lambda 增加 `if (t == "IQ4_XS") return 5;`。
- 新增 `tests/test_moe_fused_iq4.cpp`（已接入 `build.sh`）：合成 IQ4_XS gate/up + Q4_K
  down（另测 IQ4_XS down），以 `cpu::dequant_iq4_xs` 的 f64 点积为基准；7 checks
  ALL PASS（rel_l2 ~1e-7）。回归：`test_ges_kernel` 45/45、`test_prop_moe_router` GREEN。

**实测**（RTX 3060，`--ids 760,6511,314,9338,369 --n 16 --ctx 1024 --no-interactive`，
修复后同一 prompt）：

| 配置 | 融合前 ms/token | 融合后 ms/token | 提速 | gen（前后一致） |
|---|---|---|---|---|
| auto（默认 placement） | 197.42 | 205.21 | —（不变） | `325 3296 3296 631 631 …` |
| pin16 | 164.85 | 130.92 | 1.26× | `74567 3296 3296 631 …` |
| pin32 | 155.39 | 94.22 | 1.65× | `69961 3296 3296 631 631 631 631 631 603 …` |
| pin64 | 153.74 | 80.26 | 1.92× | `34373 3296 3296 631 …` |
| pin96→48 | 148.61 | 76.00 | 1.96× | `34373 3296 3296 631 …` |
| pin128→64 | 150.24 | 74.42 | 2.02× | `34373 3296 3296 631 …` |

- 所有 pin 配置的 greedy 生成 token 在融合前后逐位一致（含 pin32 两次重复跑一致）。
- auto 不变：`gpu_moe_layers` 的满 GPU 层走 per-layer CUDA graph（`layer_graph_`），
  `can_fuse` 要求 `!layer_graph_mode_`，所以融合内核只作用于 pin / `gpu_n < ne` 的部分
  GPU 老路径（n_tokens==1 的 decode；prefill 不变）。融合后 pin48/64 对默认 auto 的
  197.4 ms/token 是约 **2.6×** 端到端提速（decode）。
- 日志：`build\q4_b_pin{16,32,64,96,128}.log`（融合前）与
  `build\q4_fused_pin{16,32,32_b,64,96,128}.log`、`build\q4_fused_auto.log`（融合后）。
- 复现：同 §4 的三条 pin 命令（融合已默认启用，无新开关）。

## 6. Q8_0 tiny-n_out split-K 门槛 128 → 2048（默认值变更）

融合 IQ4_XS 之后 kernel prof（`ENGINE_KPROF=1`，pin32）里 `gemv_q8_0_bm` 35.0 ms / 152 calls
（45.1%）、`gemv_q8_0` 13.6 ms 为第一热点。qwen4exp 的 Q8_0 旁路矩阵全都很窄：每层
`ffn_{gate,up}_shexp [512×2048]`、`ffn_down_shexp [2048×512]`、`hc_*_down [256×8192]`、
`hc_*_inject [4×8192]`、`ssm_alpha/beta [32×2048]`、`ssm_out [2048×4096]`，另 10 层的
`attn_k/v [512×2048]`、`attn_output [2048×4096]`（只有 `attn_q [8192×2048]` 是宽的）。
按旧默认 `tiny_sk_max_nout=128` 它们走 BM / 普通 GEMV：BM 内核 1 warp 持 32 行，n_out=512
时只有 2 个 block（RTX 3060 有 28 SM）→ SM 大量闲置。把默认门槛提到 2048 后这些矩阵改走
`Q80_TINY_SK` split-K（ksplit = n_out≤32?8 : ≤64?4 : 2），Q8_0 段总时间 48.6 → 29.4 ms/token。

改动：`src/config.cpp` 的 `tiny_sk_max_nout` 默认 128→2048（描述同步），`docs/CONFIG.md`
的 `tiny_sk` / `tiny_sk_max_nout` 两行同步；内核未改。

**A/B（pin32，`--n 16 --ctx 1024`，旧 128 / 新默认 2048 交替 3 对，同一 prompt）**

| 阈值 | decode ms/token（3 次） | 中位 |
|---|---|---|
| 128（旧） | 82.28 / 85.30 / 82.76 | 82.8 |
| 2048（新默认） | 65.03 / 63.79 / 64.23 | **64.2** |

生成 token 两种阈值完全一致：`69961 3296 3296 631 631 631 631 631 603 …`。

**新默认下全配置（3 次中位，`--ids 760,6511,314,9338,369 --n 16 --ctx 1024`）**

| 配置 | 融合后（旧 128） | 新默认 2048 | 对融合前同配置 | gen（首 6 个） |
|---|---|---|---|---|
| auto | 205.2 | 168.81 | 197.42 → 168.81 = 1.17× | `325 3296 3296 631 631 631` |
| pin16 | 130.9 | 101.23 | 164.85 → 101.23 = 1.63× | `74567 3296 3296 631 631 631` |
| pin32 | 94.2 | 63.69 | 155.39 → 63.69 = 2.44× | `69961 3296 3296 631 631 631` |
| pin48 | —（pin96→48 76.0） | 56.81 | 148.61 → 56.81 = 2.62× | `34373 3296 3296 631 631 631` |
| pin64 | 80.3 | 57.66 | 153.74 → 57.66 = 2.67× | `34373 3296 3296 631 631 603` |
| pin96 | 76.0 | 57.54 | 148.61 → 57.54 = 2.58× | `34373 3296 3296 631 631 603` |
| pin128 | 74.4 | **55.80** | 150.24 → 55.80 = 2.69× | `34373 3296 3296 631 631 603` |

- pin128 新默认 55.80 ms/token = **17.9 tok/s**；相对默认 auto（168.81）约 **3.03×**。
- reps（新默认）：auto [168.31,168.81,169.10]；pin16 [101.23,101.23,101.08]；
  pin32 [63.69,63.61,65.34]；pin48 [56.81,56.82,56.81]；pin64 [57.66,101.89,55.86]（中位）；
  pin96 [57.64,57.54,57.40]；pin128 [55.82,55.79,55.80]。pin64 有一次 101.89 的离群（同机
  其它进程占用 GPU；`nvidia-smi` 在空闲时也报 util 30% 且无我们的进程），所以用 3 次中位。
- 跨模型对照（同 A/B 方式）：Qwythos-9B-Q4_K_M 33.62/33.50（128）vs 33.87/33.63（2048）；
  DeepSeek-Coder-V2-Lite Q5_K_M 54.92/60.07 vs 53.37/55.09；Huihui-35B-Q4_K_M
  48.37/60.92 vs 49.35/40.93（噪声大，中位 54.6→45.1）；Qwen3.5-9B-Q5_K_M
  25.13/25.25 vs 25.31/25.20。均为中性或略快，生成 token 全部一致 ⇒ 默认值变更不损其它模型。
- 复现：直接 `build\engine.exe run D:\qwen4-test\trunk40-UD-IQ4_XS.gguf --ids 760,6511,314,9338,369 --n 16 --ctx 1024 --no-interactive --expert-pin-file build\q4_pin128.json --expert-pin-top 128`（新默认无额外开关；对照旧默认设 `ENGINE_TINY_SK_MAX_NOUT=128`）。
- 前提交（融合 IQ4_XS）：fba7027；本默认值变更单独提交。

## 7. Q80_TINY_SK 确定性 split-K（`gemv_q8_0_skdet`）

**问题**：默认 `deterministic=auto`（即 on）时，`run_gemv_plan` 把带 float `atomicAdd` 的
split-K 计划改道：`Q5K_SK→Q5K_X4`、`Q6K_SK→Q6K_X4`、`Q6K_DP4A_SK→Q6K_DP4A`、
`Q80_TINY_SK→Q80`。§6 把 tiny-n_out 门槛提到 2048 之后，qwen4exp 的 Q8_0 旁路矩阵都选
`Q80_TINY_SK`，但被改道回 1-warp/row 的 Q80（`gemv_q8_0`，281 calls/token 约 28 ms）——
split-K 的加速在默认配置下没有生效。实测：`ENGINE_DETERMINISTIC=off` 时 pin128 51.28
ms/token，默认（on）59.61；profile 里 `gemv_q8_0_sk` + `zero_fill` 占大头。

**改动**：
- `include/engine/kernels.h`：新增 `gemv_q8_0_skdet`（`kGemvQ8SKDet`）。每个 block（256
  线程 = 8 warp）持有 `rpb = 8/ksplit` 行；warp `w = rloc*ksplit + s` 算第 `s` 个 split
  的 k 段（与原子版相同的 per-split 循环）；lane0 把部分和写入 `__shared__ float part[32]`；
  `__syncthreads()` 后由前 `rpb` 个线程按 `k = 0..ksplit-1` 的固定次序求和写 `y[row]`。
  没有全局 float `atomicAdd`，也不需要先 `zero_fill`（少一次启动）。grid 为
  `(n_out + rpb - 1)/rpb`，总 block 数与原子版 `(n_out+7)/8 × ksplit` 相同。
- `src/runner.cpp`：deterministic 时不再把 `Q80_TINY_SK` 改道 Q80（ksplit 不是 1/2/4/8
  的显式 override 仍回退 Q80）；`Q80_TINY_SK` 分支在 deterministic 下启动
  `gemv_q8_0_skdet`（block 256，grid `(n_out+rpb-1)/rpb`）。内核源码字符串已并入 NVRTC
  源（`kGemvQ8SKDet`），`gemv_q8_skdet_` 句柄在模块装载时取。
- `tests/test_gemv_skdet.cpp`（新，`build.sh` 已接线）：合成 Q8_0 行（fp16 d + 32 int8）
  共 6 组形状（32×1024 k8、64×2048 k4、256×4096 k2、2048×4096 k2、1024×4096 k4、
  32×512 k2）。对 float64 CPU 参考 rel_l2 ≈ 8.7e-8..1.6e-7；两次启动逐位相同；
  与原子 split-K 内核（同算术、不同次序）一致；全部 PASS 6/6。

**实测**（RTX 3060，GPU 空闲，`--ids 760,6511,314,9338,369 --ctx 1024 --no-interactive
--expert-pin-file build\q4_pin128.json --expert-pin-top 128`）：

| 配置 | n | decode ms/token | tok/s | 生成 |
|---|---|---|---|---|
| 改前默认（deterministic on） | 16 | 59.61 | 17 | `34373 3296 3296 631 …` |
| 改前 `ENGINE_DETERMINISTIC=off` | 16 | 51.28 | 20 | 同上 |
| 改后默认 | 16 | 43.31 / 43.49 | 23 | 同上（逐位一致） |
| 改后默认，重复 3 次 | 24 | 43.04 / 42.87 / 42.98 | 23 | 3 次逐位相同 |
| 改后 `ENGINE_DETERMINISTIC=off` | 24 | 47.31 | 21 | 与 on 逐位一致 |

- 43.31 vs 59.61 = **1.38×**；pin128 相对默认 auto（168.81，§6）≈ **3.9×**。
  改后默认（deterministic on）比改前 off 还快（43.3 vs 51.3）：新内核省掉了 281 次
  `zero_fill`，也避免了原子争用。
- `ENGINE_KPROF=1`（n=8）：`gemv_q8_0_skdet` 19.11 ms / 281 calls（28.3%）；`zero_fill`
  361 → 80 calls（14.06 → 3.28 ms）；total GPU time 80.02 → 67.43 ms。`gemv_q8_0_sk` 不再出现。
- `build\test_gemv.exe` 回归（fixtures）：4 项 PASS（rel_l2 3e-7..5e-7）。
  Qwen3.5-9B-Q5_K_M `--ids 760,6511,314,9338,369 --n 8 --ctx 512`：prefill 233.7 ms，
  decode 23.77 ms/token，gen `11751 13 198 760 6511 314 9338 369`（smoke）。
- 复现：上述命令直接跑（默认即 on）；对照 `ENGINE_DETERMINISTIC=off`。
  内核测试：`bash build.sh test_gemv_skdet.exe && build\test_gemv_skdet.exe`。
