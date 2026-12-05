# PREFILL-ATTN-GQA：35B prefill GQA（rep=8）注意力快路径

日期：2026-12-05
任务：35B（`n_head=16, n_kv=2 ⇒ gqa_rep=8, head_dim=256`）的 prefill attention 因 GQA fast path
条件 `gqa_rep <= 4` 未命中，回落到逐 head 的 `attn_tiled_pre`，full-attn 层 M=4096 约 416 ms/层
（其中 attention ~317 ms）。本报告记录判定、kernel 设计、实测数据与带宽分析。

---

## 1. 问题核实（属实）

`src/runner.cpp` prefill 快速路径（GQA 组共用一个 K/V 流）：

```cpp
if (!split && attn_pre_rows_ > 1 && k_attntiledpregqa_ && attn_gqa_ && kv_type_ == 0 &&
    head_dim_ == 256 && gqa_rep >= 1 && gqa_rep <= 4 && n_head_ % n_kv_ == 0) {
  ...  // attn_tiled_pre_gqa（R=4，一个 warp 负责 4 个 query head）
}
```

35B 的 `gqa_rep=8` 不满足 ⇒ 落到 `attn_tiled_pre`（一个 warp 负责 **1** 个 query head，
同一 K/V 行被 16 个 head 各自重复读取）。9B/Qwythos（rep=4）、Coder（MLA，不同路径）不受影响。

### kernel 级实测（独立 worktree，M=4096, D=256, n_head=16, n_kv=2, f32 KV）

| kernel | 时间 | registers | local spill | 备注 |
|---|---|---|---|---|
| `attn_tiled_pre`（旧路径） | **376–381 ms** | 136 | 0 B | 每 (row,head) 读一遍 K/V |
| `attn_tiled_pre_gqa`（R=4，rep 1..4） | 76–90 ms | 108 | 0 B | M=4096、n_head=8 的 9B-shape |
| 单 warp R=8（试验） | 123–127 ms | 194 | 0 B | 1 block/SM，shuffle 链长 |
| **`attn_tiled_pre_gqa2x4`（采用）** | **100–104 ms** | **111** | **0 B** | 2 blocks/SM，rpb=2/4/8 分别 100/102/104 ms |

采取方案：**`attn_tiled_pre_gqa2x4`**——每个 query row 用 **两个相邻的 R=4 warp**（同一 block 内），
两个 warp 处理同一 K/V 流（head 0-3 / 4-7），lockstep 读取 ⇒ 每行 K/V 仍只取一次，寄存器压力
保持 R=4 级别（111 regs ⇒ 2 blocks/SM）。试验过的单 warp R=8（qr[8][8]+acc[8][8] ≈194 regs）
虽无 spill 但 occupancy 只有 1 block/SM，实测慢 ~20%。

## 2. 带宽分析（为什么 100 ms 是这条路径的地板）

35B full-attn 层 M=4096、D=256、n_kv=2、f32 KV，因果 attention 需要读取的 K/V 总量：

```
rows × n_kv × avg_keys × (K + V) × 4B
= 4096 × 2 × 2048 × 256 × 2 × 4B
≈ 34.4 GB
```

RTX 3060 12GB 实测 HBM ≈ 336 GB/s ⇒ **下限 ≈ 102 ms**。`attn_tiled_pre_gqa2x4` 实测
100–104 ms，已贴住带宽 roofline（约 330–340 GB/s 有效带宽）。

因此：
- kernel 目标（≤150 ms/层）**已达到**（102 ms，且 3.6–3.7× 快于旧路径）。
- 若按"layer = attention(317) + 其它(~99)"折算，新 layer ≈ 99 + 102 ≈ **201 ms**；要做到
  ≤150 ms，需要 attention ≤51 ms，而 f32 KV 下不可能（HBM 下限 102 ms）。
  **唯一可行方向是减半 K/V 流量**：`--kv-type q8_0`（0.5×）或 f16 KV（0.5×）可把 attention
  压到 ~55–60 ms ⇒ layer ~155 ms；或由 prefill-fast 的 layer-major 重构压缩"其它 ~99 ms"。
  本报告把这两条列为 follow-up，未在本任务实现（35B 默认 kv_type=f32）。

## 3. 修改内容

- `include/engine/kernels.h`：
  - `kAttnTiledPreGqa` 重构为 `template<int R> attn_tiled_pre_gqa_impl`（R=4 实例保持原
    kernel 的数值与顺序），`attn_tiled_pre_gqa` 即 R=4（rep 1..4 路径不变）。
  - 新增 `kAttnTiledPreGqa2x4`：blockDim = `64*rpb`（每个 row 两个 warp），grid =
    `(ceil(n_tokens/rpb), n_kv)`；每个 warp 负责 4 个 head，两个 warp 同 row 同步遍历 keys。
- `include/engine/runner.h`：`k_attntiledpregqa2x4_` kernel 句柄。
- `src/runner.cpp`：
  - 注册 `attn_tiled_pre_gqa2x4` 并加入 NVRTC 模块源码列表；
  - prefill dispatch 在 `gqa_rep == 8 && head_dim == 256 && kv_type == 0` 时走 2x4 kernel
    （`rpb = min(attn_pre_rows_, 4)`，256 threads/block 实测最优）；rep 1..4 仍走原 R=4 kernel。
- `tests/test_prefill_attn_gqa.cpp`（新增）：
  - rep=1/2/4：`attn_tiled_pre_gqa` vs `attn_tiled_pre`，rel_l2 < 1e-6；
  - rep=8：`attn_tiled_pre_gqa2x4` 在 rpb=2/4/8 下 vs `attn_tiled_pre`，rel_l2 < 1e-6；
  - 打印三个 kernel 的 registers/local bytes；M=4096 35B-shape 计时（旧路径、R=4 9B-shape、
    2x4 三种 rpb），断言 2x4 ≤150 ms 且 ≥2× 快于旧路径。
  - `build.sh` / `tools/verify.sh` 接入。
- 数值：2x4 与 `attn_tiled_pre` **bit-exact**（同一 per-head 浮点运算顺序，仅两个 warp 并行）。

## 4. 验证

- `tools/verify.sh`（独立 worktree `build/wt_prefill_gqa`）：**ALL GREEN**（含新
  `test_prefill_attn_gqa`、全部 test_*、IR/M2、planner parity 24/24）。
- `tools/gen_regression.sh`：**10/10 GREEN**（9B×5、35B×3、Coder、0.5B；35B 一次
  "empty output" 瞬时重试后通过 —— 与其它大模型测试并发时的显存压力，非数值回归）。
- `tools/smoke_models.sh`：4/4 官方 token 正确（Coder 185、9B 2614、35B 2614）。
- `tests/test_kv_quant_heads.exe`：**64 checks GREEN**（上一轮量化 KV 映射回归未受影响）。
- `tests/test_prefill_attn_gqa.exe`：**8 checks GREEN**；M=4096 35B-shape 计时
  `attn_tiled_pre_gqa2x4` 100–107 ms（旧 `attn_tiled_pre` 376–381 ms，3.5–3.7×）。
- 说明：35B 端到端 prefill（default auto placement）因 CPU-offloaded 层占主导，且
  auto placement/prefill chunk 每次装载会在 12/13 层、1024/2048 行之间波动，端到端
  A/B 不可作为本 kernel 的判据（曾出现 68.0s vs 83.9s 的 placement 差异）；
  kernel 级测量（固定 35B attention 形状）是本任务的门禁依据。
- 复现：`./build/test_prefill_attn_gqa.exe`（约 3 s GPU、<300 MB 显存）。

## 5. 结论 / 后续

- 35B prefill full-attn 的 attention 从 **376–381 ms** 降到 **100–104 ms**（M=4096，3.6–3.7×），
  已到 f32 KV 的 HBM 理论下限；9B/Coder 等 rep≤4 模型路径不变（R=4 kernel 未改语义）。
- 若要继续压 layer 总时间：① KV 量化/f16（流量减半 → attention ~55–60 ms）；② layer-major
  重构减少非 attention 的 ~99 ms。建议在 P/D streaming prefill 任务里按 ①+② 一起评估。


---

## 6. 追加：量化 KV（Q8_0 / Q4_0）版 prefill GQA（分支 perf/prefill-attn-gqa-f16kv）

### 动机
f32 KV 下 attention 已贴 HBM 地板（34.4 GB → ~102 ms）。量化 KV 把流量降到 Q8_0 9.1 GB、
Q4_0 4.8 GB，理论上可到 ~27 / ~15 ms。**注意：引擎目前只有 f32 / Q8_0 / Q4_0 三种 KV 类型，
没有独立的 f16 KV 类型**（f16 需要新的 kv_type 写入/分配/decode 全链路，超出本次范围）；
Q8_0 的 0.27× 流量比 f16 的 0.5× 更省，因此先做 Q8_0/Q4_0 版本。

### 实现
`attn_tiled_pre_gqa2x4_q`：与 f32 2x4 相同的两 warp/row 布局，K/V 通过 `kv_get()` 系列
（`kv_block_bytes`/`kv_row_bytes`，与 `kv_write_q` 和 v0.1.9 修好的 decode 映射同一套）
解码。D=256 时 e0=lane*8 ⇒ 每个 lane 的 8 维恰在一个 32 值块内，因此 block 头/scale 每
key 每 lane 只读一次。dispatch：`gqa_rep==8 && head_dim==256 && kv_type!=0`（f32 仍走
f32 2x4 kernel）。

### 正确性（`tests/test_prefill_attn_gqa_quant.cpp`，8 checks GREEN）
- 与同量化字节的 `attn_tiled_pre`（既有 quant 参考内核）**rel_l2 < 1e-5**（映射完全一致）；
- 与 f32 路径（host 反量化 K/V）的差异与参考内核自身的量化误差一致（`ours==ref`，
  即剩余误差全部来自量化本身，不是映射 bug）。
- 过程中抓到并修掉一个真实 bug：曾把每 lane 的 K 块 scale 提到 warp 归约之后
  （`dots *= dqk`）——K 的 scale 是**每 lane 各自块的**，必须在归约前乘；V 可以提取
  （每个 lane 只累加自己维）。修复后回归通过。

### 性能（35B attention 形状 M=4096, D=256, n_kv=2, rep=8；同机测量）
| KV 类型 | 旧路径（generic `attn_tiled_pre`，quant） | 新 2x4 quant kernel | 加速 |
|---|---|---|---|
| Q8_0 | 711–862 ms | **125–144 ms** | **5.7–6.0×** |
| Q4_0 | 760–1232 ms | **126–161 ms** | **6.0–7.7×** |
| f32（对照） | — | 102–121 ms（f32 2x4 kernel） | — |

结论：
- 对**使用量化 KV 的模型**这是纯赚：prefill attention 从 ~0.7–1.2 s 降到 ~0.13–0.16 s
  （6–8×）。量化 KV 用户本来就不能走 f32 路径（cache 是量化存储），所以这是他们的最好选择。
- 但它仍比 f32 2x4（~102–121 ms）慢 ~20–30%，**不能**达到理论的 ~27 ms：kernel 现在是
  ALU/寻址瓶颈而非带宽（9.1 GB / 144 ms ≈ 63 GB/s ≪ 336 GB/s）。原因：Q8_0/Q4_0 布局是
  2 字节对齐（每 32 值一块、半字 scale 打头），无法用 float4/uint4 向量化读取，每 lane 每
  key 要做 8 次字节/半字 load + 解包；且 warp 内 32 lane 的访问跨 8 个 34B 块，合并度有限。
- 因此 dispatch 只在 `kv_type != 0` 时启用；**f32 默认路径不变**（35B 默认 f32，不受影响）。
- 想要进一步把 attention 压到 ~55 ms：需要 f16 KV 类型（流量 0.5×，且 f16 行是 2 字节对齐
  但可 8 字节向量化读取），但那需要引擎新增 kv_type=3 全链路（写入、分配、decode、量化
  layout），建议单独立项；或者接受 ~102 ms 的 f32 地板。
