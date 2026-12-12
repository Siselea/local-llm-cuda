# GES — Grouped Expert Splitting（专家独占加速单元的单内核融合解码）

t15 设计文档。状态：原型内核已实现并实测（见 §7），**结论是"技术上成立、收益边际"**，
理由与实测数字在 §7/§8，不允许被当作 2-3× 的承诺。

- 实现：`engine/tests/test_ges_prototype.cpp`（独立 NVRTC 内核 + parity + bench）
- 原型内核名：`ges_fused_layer`
- 目标形状：Huihui-35B-A3B Q4_K_M，hidden=2048，expert_ff=512，Q4_K_M，
  每专家 gate 512x2048 + up 512x2048 + down 2048x512 = 3 x 589824 B = 1.69 MiB
- 硬件：RTX 3060 12GB（GA106，28 SM，~360 GB/s，FP32 ~12.7 TFLOP/s，sm_86）

---

## 1. GES 是什么（与已有路径的区别）

用户指令（m02796）要求："将每个专家单独拆分任务，单独分配加速单元 … 单一专家分配单一足额加速单元，
单一计算矩阵，最终汇总"。落到内核上就是三条：

1. **一个专家 = 一个独立任务**；
2. **一个专家 = 一组固定 CTA（"加速单元"）**，在 SM 阵列上静态分块，不与别的专家共享；
3. **一个专家 = 一个持久内核**：gate → up → silu → down 全在同一个 kernel 内完成，
   中间量只走一次 `act[expert][inter]`，最后按路由权重 `w_e` 汇总。

已存在的三条路径（本原型逐一对比）：

| 路径 | 每层 launch 数 | 代码 |
|---|---|---|
| A legacy 逐专家链 | 41（zero + 8x5） | `engine/include/engine/kernels.h:246` gemv_q4k + `kernels.h:106` silu_mul，调用形态见 `engine/src/runner.cpp:3567` |
| B t4 GEMV 链 | 41 | `engine/include/engine/q4km_kernels.h:108` q4km_gemv_decode |
| C 产品现役融合对 | 3（zero + gateup + down_scatter） | `kernels.h:2223` moe_gateup_silu / `kernels.h:2240` moe_down_scatter |
| D GES（本设计） | 2（zero + fused） | 本原型 `ges_fused_layer` |

**C 是真正的对手**：t6 已经把"逐专家 launch"合并成两次 launch 了，所以 GES 相对 A/B 的
"消除逐专家 launch"收益，相对 C 已经不存在。GES 相对 C 只剩两点差异：
(a) 省 1 次 launch（gateup→down 的 kernel 边界换成 CTA 组内 barrier）；
(b) 并行度形态从"整卡跑 8 个 slot 的 gateup"变成"每个专家独占 3 个 SM 的顺序链"，
    后者在 n=1 的 GEMV 上**更差**（见 §7）。

---

## 2. 硬件映射：28 个 SM 怎么分给 top-8 专家

单元粒度三级，本设计取 **CTA 组**：

- warp（32 线程）：Q4_K 一行 2048 元素 / 32 lane = 64 元素/lane，即 8 个 superblock/lane，
  是一条 dot 的最小单位（与 `gemv_q4k` 一致：8 元素/lane，每 lane 一个 8 元素切片）；
- CTA（256 线程 = 8 warp）：一次推进 8 行，是"一个专家的指令流"的最小单位；
- **CTA 组（= 一个专家）**：`ctas_per_expert` 个 CTA，固定 `blockIdx.x / ctas` 分块，
  组内用单调 ticket barrier 同步。

分配表（grid = 8 x ctas，28 SM）：

| ctas/专家 | grid CTA | CTA/SM | warp/SM | 每步推进行数 | 说明 |
|---|---|---|---|---|---|
| 1 | 8 | 0.29 | 2.3 | 8 | 20 SM 空转，纯顺序链 |
| 2 | 16 | 0.57 | 4.6 | 16 | |
| 3 | 24 | 0.86 | 6.9 | 24 | **原型默认**：24 ≤ 28，1 CTA/SM |
| 4 | 32 | 1.14 | 9.1 | 32 | 4 个 SM 上 2 CTA |
| 7 | 56 | 2.0 | 16 | 56 | 56 CTA 必须全部驻留才能过 barrier |
| 14 | 112 | 4.0 | 32 | 112 | 需 4 CTA/SM 同时驻留，**超出安全边界** |

**关键取舍（必须写清）**：barrier 要求同一专家的 `ctas_per_expert` 个 CTA
**同时驻留**。这把 grid 锁在 ≈28 x (每 SM 驻留数) 以内，于是每 SM 只有 1-2 个 CTA
（8-16 warp），而 `moe_gateup_silu` 走的是"整卡 512 CTA 打满"的形态（每 SM 8+ CTA）。
n=1 的 GEMV 是**带宽驱动**的（算术强度 3.7 FLOP/B，见 §5），需要足够多的 warps 覆盖
HBM 延迟；8 warp/SM 明显不够。这是 GES 结构性劣势，不是调参问题。

剩余 4 个 SM（28 - 24）留给：shared expert（若模型有）、router GEMM、以及下一层权重的
DMA/kernel。GES 本身不用这 4 个 SM。

---

## 3. 内核结构

```
grid  = experts * ctas_per_expert,  block = 256 (8 warps),  smem = hidden*4 (8 KiB, 驻留 x)
e = blockIdx.x / ctas;  c = blockIdx.x % ctas;  stride = ctas * 8

Phase 1（gate + up + silu，全部在本 CTA 组的行集合上）
  for i = c*8 + warp; i < inter; i += stride:
      g = ges_qrow_dot(Wg_e, i, sx, hidden)      // 8 元素/lane, warp 归约到 lane0
      u = ges_qrow_dot(Wu_e, i, sx, hidden)
      lane0: act[e*inter + i] = silu(g) * u

组内 barrier（一次，替换 gateup→down 的 kernel 边界）
  __syncthreads(); __threadfence();
  tid0: atomicAdd(&bars[e], 1); 自旋到 bars[e] >= ticket_base + ctas
  __threadfence(); __syncthreads();

Phase 2（down + 加权汇总）
  for r = c*8 + warp; r < hidden; r += stride:
      v = ges_qrow_dot(Wd_e, r, act_e, inter)    // n_in = 512 → 2 superblock
      lane0: atomicAdd(&y[r], wroute[e] * v)
```

设计要点：

- **ticket 单调**：`bars[e]` 从不清零，host 每次 launch 传 `ticket_base += ctas`，
  目标值 = `ticket_base + ctas`。好处：整层只要 2 次 launch（zero y + fused），
  不需要"清零 barrier 计数器"的第三次 launch。
- **自旋有上界**（4e6 次 + `timeouts[e]` 计数）：驻留假设被打破时变成可测的
  超时计数 + parity 失败，而不是挂死。这是原型里唯一"不可省略"的防御。
- **Q4_K 头解码的访存形态**：`p[0..1]`（d）与 `p[2..3]`（dmin）是整 warp
  同地址 broadcast；`q[i]`（8 字节/lane）在 warp 内连续 = 256 B = 2 个 sector，
  无 bank conflict；`q4k_scale_min(sub, p+4)` 的 `sub` 每 warp 只有 4 个不同值
  （g*2+half），是 4-way broadcast，也不是 conflict。
- **汇总方式**：选 atomicAdd（16384 次原子加/层）而不是两阶段归约。
  两阶段要写 `partial[8][2048]`（64 KiB）+ 一次 reduce launch，正好抵消
  "单内核"的意义。实测见 §7（原子加不是瓶颈）。
- **不做的事**：不在 kernel 内读文件、不做 H2D、不做路由（路由留在
  `moe_route`，kernels.h:2257）。GES 只消费已经驻留在显存里的专家权重。

寄存器/占用：每线程持有 8 元展开的 dot 累加器 + 指针运算，双流（gate 与 up 顺序调用，
不并行持有）约 40-48 regs；不需要 `__launch_bounds__` 也不会溢出到 local。
若把 gate/up 改成"同时 16 元素/lane"，regs 会翻到 80+，占用立刻掉一半——不采用。

---

## 4. 多层视角：同层并行 vs 跨层流水

**同层**：8 个专家 = 8 个 CTA 组 = 24 CTA，完全并行；这就是 `moe_gateup_silu`
的 `blockIdx.y = slot` 已经做到的并行形态。

**跨层：不能重叠计算，只能重叠预取**。层间依赖是硬的：
MoE 输出 → 残差 → 下一层 attention（`runner.cpp` 的 forward 循环）→ 再下一层 MoE。
所以"多层计算矩阵并行"在自回归 decode 里没有语义空间；能重叠的只有
**第 L 层 down 阶段** 与 **第 L+1 层专家权重的 H2D 预取**。

对接点（真实接口，不是示意）：

- `MoeOffloadRuntime::prefetch(int layer, int expert)` — `engine/src/moe_offload.cpp:513`
  fire-and-forget H2D，专用 copy stream，永不阻塞；
- `MoeOffloadRuntime::prefetch_next_layer(int current_layer, int n_predict)` —
  `engine/src/moe_offload.cpp:532`，用 `PrefetchPredictor`
  （`moe_offload.cpp:21` observe / `:31` predict）预测下一层热点专家；
- 深度：`cfg.prefetch_depth` 默认 2（`engine/include/engine/moe_offload.h:25`），
  staging pool = `max(2, depth+2)` 槽（`moe_offload.cpp:132`）。
  每槽 1.69 MiB → depth=2 时约 6.8 MiB pinned，H2D 在 360 GB/s 上约 9.4 µs/专家。
- GES 侧的建议挂法：在 phase 2（down）之前/之中，由 host 线程对第 L+1 层发
  `prefetch_next_layer(L)`。因为 phase 2 只读 `act`（16 KiB）+ `Wd`，
  与 copy stream 无冲突。

**persistent 多层版本（未实装，只给上限估算）**：把 8 层收进一个常驻 kernel，
每层 2 次全局 barrier（gateup→down、down→次层 gateup），共 15 次 barrier 替换
16 次 launch。收益上限 = 省下的 launch 开销 ≈ 15 x 3 µs ≈ 45 µs / 8 层
≈ 5.6 µs/层，相对每层 40 µs 量级是 10-14%。代价：barrier 要求 24 CTA 全部驻留，
层间无法用满 28 SM，且 8 层权重（108 MiB）必须全驻留显存——12GB 卡上只有 8 层
MoE 在 GPU 的现状下才勉强成立。**不建议在没有 A/B 收益前实装。**

---

## 5. 诚实边界（本节不可删改）

1. **GES 只加速"已在 GPU 上的专家计算"。** 现状 8/40 层 MoE 在 GPU，31/40 层在 CPU，
   每 token 约 471 MB 权重文件读。GES 对这部分**一个字节都改变不了**——它是算力侧优化，
   不是 I/O 侧优化。
2. **端到端上限可算**：每层 8 专家 x 1.69 MiB = 13.5 MiB，按 360 GB/s 的理想下限是
   **39.3 µs/层**；8 层 GPU MoE = 315 µs = 0.315 ms。相对现状 45.35 ms/token，
   即使 GES 把 8 层做到 0（不可能），端到端也只能从 45.35 → 45.04 ms（1.007×）。
   合理预期（假设 1.1× 于现役 C 路径）≈ 0.03 ms ≈ 0.07%。
   **所以 GES 不是端到端优化，它是"顶层 GPU 常驻算子何时能变快"的局部研究。**
3. **decode n=1 是带宽天花板**：每层 13.5 MiB / 50.3 MFLOP → 算术强度 3.7 FLOP/B，
   3060 的拐点约 35 FLOP/B，所以 n=1 的 GEMV 永远卡在 ~360 GB/s。
   实测能买回来的只有"离 39.3 µs 还有多远"这一项：
   - legacy 41 launch 链：launch 开销 ≈ 40 x 3 µs ≈ 120 µs，是计算量的 3 倍
     —— 这是 t4/t5 实测"逐专家 launch 是瓶颈"的来源；
   - 现役 C 路径（3 launch）：已经贴着带宽走，GES 只省 1 次 launch；
   - 结论：**GES 相对 A/B 能买 1.5-3×（但那是 t6 已解决的问题），
     相对 C 只能买 ~1.0-1.1×。不许承诺 2-3×。**
4. **prefill 不适用**：n=256 的批量必须走张量核 GEMM
   （`q4km_gemm_prefill`，`engine/include/engine/q4km_kernels.h:167`），
   GES 的"每 token 一遍融合内核"在 n=256 时是 256 次 launch，实测慢一个数量级（§7.3）。
5. **收益外推只用实测**：§7 的所有倍数都是本机 RTX 3060 + 合成 Q4_K_M 权重实测，
   不是理论值；§8 的"本机能买回多少"直接引用 §7。

---

## 6. 失败模式（原型里都能复现/量化）

| 失败模式 | 机理 | 原型里的观测手段 |
|---|---|---|
| 活跃专家 < 单元数 | top-4 或 batch 小 → 一半 CTA 组空转，利用率 50% | grid 固定 8 组；本原型取 top-8=8（最优情况），空转情形未测 |
| 单元数 > 可驻留数 → barrier 死锁 | 自旋等一个永远不会被调度的 CTA | `timeouts[e]` 计数 + 4e6 上界；parity 会失败而不是挂死 |
| 寄存器溢出 | 双流 16 元素/lane 展开 → 80+ regs → local spill | 保持 8 元素/lane 单流；未用 `__launch_bounds__` |
| Q4_K 头 bank conflict | d/dmin 是 broadcast，sc/mn 4-way broadcast，q[i] 连续 256B/2 sector —— 均无 conflict；但若改成"每 lane 读整条 144B 头"就会出现 8-way 重复读 | 与 `gemv_q4k` 完全同构的访存序，parity 位级可比 |
| 原子加热点 | y[2048] 每行 8 个专家写同一地址 → 8-way 串行化 | 与两阶段方案的差异体现在 §7 的 D vs C 数字 |
| act 跨 CTA 可见性 | 同 SM 上两个 CTA 属同一专家时依赖写穿 L2 | `__threadfence()` + 单调 ticket；parity 未观测到误差 |
| 权重不连续 | 真实 GGUF 里 gate/up/down 是三个独立 tensor，不是连续 slab | 原型用三块连续 slab（每专家偏移 = e*589824），与 t5 grouped 的视图一致 |

---

## 7. 实测（RTX 3060，本原型，合成 Q4_K_M 权重）

运行：`cd engine && bash build.sh test_ges_prototype.exe && ./build/test_ges_prototype.exe [seed] [ctas] [iters]`

### 7.1 parity（seed=20261212, ctas=3, iters=100；exit 0，5/5 PASS）

| 对比 | rel_l2 | 阈值 | 结果 |
|---|---|---|---|
| GES vs A（gemv_q4k 链，41 launch） | 6.58e-08 | 1e-05 | PASS |
| GES vs C（产品融合对，3 launch） | 6.53e-08 | 1e-05 | PASS |
| GES vs CPU f64 参考 | 7.27e-08 | 1e-04 | PASS |
| A vs CPU f64 参考 | 6.26e-08 | 1e-04 | PASS |
| GES barrier 共驻留（spin timeouts） | 0 | 0 | PASS |

非退化性：||y_ref|| = 4.23e+05（y[0] = 7929.17）；max|y_A − y_ref| = 1.95e-03，
即 f32 累加顺序差异（ULP@7929 ≈ 4.9e-4；512 项点积重排 + 8 专家 atomicAdd）。
f64 参考是独立实现（test_ges_prototype.cpp:494-524）。

**生成器修复注记（诚实记录）**：原版 Rng::unif() 用 `next()>>8`，但 next() 只有 31 位
（s>>33），>>8 后仅 23 位 → unif 恒在 [0, 0.5)（跨 6 个种子 × 10 万抽样验证，结构性、
与种子无关）。叠加"旧生成器 dmin ≤ 0 → deq ≥ 0"，x 全负使所有 gate 预激活 g ≤ 0 且
|g| ~ 1000，exp(−g) 上溢、silu 全部下溢为 −0 → 所有输出为零、parity 空转过。
输出探针（||y_ref||、||y_A||、非退化检查）抓到后修复：unif 改 `>>7`（24 位 → [0,1)）、
dmin 带符号（deq 可负）、幅度缩小（db ∈ [2e-4, 5.2e-3]，|g| < ~70，f32 exp 在 g < −88
上溢）。修复后两次独立运行 parity 同量级（6.2e-08 ~ 7.3e-08），bench 数值与修复前
（零输出但计时有效）一致（±5%）。同一 unif 缺陷也存在于 engine/tests/test_q4km_kernels.cpp
（同 Rng），但其对照是"内核对自身 dequant 参考"，无激活函数，parity 结论仍有效。

### 7.2 decode（n=1，top-8/8，单层，100 iters，RTX 3060）

| 路径 | launches | µs/层 | GB/s | 等效 tok/s* |
|---|---|---|---|---|
| A gemv_q4k 链（legacy，runner.cpp decode 调用方式） | 41 | 476.4 | 28.3 | 262 |
| B q4km_gemv_decode 链（t4） | 41 | 438.3 | 30.8 | 285 |
| C gateup_silu + down_scatter（产品，t6） | 3 | **178.6** | 75.6 | 700 |
| D GES 融合（本内核，ctas=3） | 2 | 424.1 | 31.8 | 295 |

* tok/s = 1e6/(µs×8)：假设 8 个 GPU MoE 层全走该路径的投影 decode 速率。
速度比：**D/A = 1.12x，D/B = 1.03x，D/C = 0.42x（GES 比产品路径慢 2.38×）**，C/A = 2.67x。

### 7.3 GES 单元扫描（ctas = 每专家 SM 槽位；28 SM，4 CTA/SM 上限）

| ctas | grid | µs/层 | GB/s | vs D(ctas3) | parity rel |
|---|---|---|---|---|---|
| 1 | 8 | 1339.0 | 10.1 | 0.32x | 7.4e-08 ok |
| 2 | 16 | 720.8 | 18.7 | 0.59x | 6.4e-08 ok |
| 3 | 24 | 396.0 | 34.1 | 1.00x | 7.1e-08 ok |
| 4 | 32 | 319.0 | 42.3 | 1.33x | 6.3e-08 ok |
| 7 | 56 | 199.8 | 67.6 | 2.12x | 7.1e-08 ok |

性能随 ctas 近线性扩展（0.32x → 2.12x），"专家独占单元"思想本身可扩展；
但最优配置（ctas=7）199.8 µs 仍输给 C 的 178.6 µs。67.6 GB/s 仅为 360 GB/s
标称的 19%——n=1 GEMV 卡在延迟/占用率，不是带宽（§5.3）。
扫描中 ctas=3（396.0 µs）与 §7.2 的 D（424.1 µs）差异来自迭代数/预热不同；
与修复前独立运行（402.3 vs 399.1 µs）同模式。

### 7.4 prefill（n=256 tokens，单层）

| 路径 | launches | µs/batch | tok/s | TFLOP/s |
|---|---|---|---|---|
| q4km_gemm_prefill ×8（+silu/axpy） | 41 | **5352.2** | 47831 | 2.41 |
| GES 融合逐 token 发射 | 512 | 101113.4 | 2532 | 0.13 |

批量张量核 GEMM 快 **18.9×** → GES 是 decode-only 形态，prefill 维持张量核路径
（§5.4、§9.4）。

### 7.5 测量环境注记

strata.exe 常驻 ~10 GB 显存时，一次运行中 GPU 处于空闲时钟（645 MHz、util 3%）
导致扫描/prefill 数字劣化 7-10×；上表取自正常状态运行，且与修复前干净运行
（GPU 10.75 GiB free）逐项一致（±5%），可复现。原型自身分配 ~14 MiB 权重 +
少量缓冲，远低于 500 MB 上限。

---

## 8. 结论：GES 在本机能买回什么、不能买回什么

实测（§7 全部为本机 RTX 3060 合成 Q4_K_M 实测，seed=20261212，两次独立运行一致）：

**能买回的：**
1. **正确性成立**：GES 融合内核（Q4_K_M dequant + gate/up GEMV + silu + down GEMV +
   原子汇总，2 launch）与 legacy gemv_q4k 链和产品融合对位级可比（rel 6.5e-08 ≪ 1e-05），
   与独立 f64 参考一致（7.3e-08 ≪ 1e-04），barrier 共驻留 0 超时。
   "单一专家 → 单一足额单元 → 单一计算矩阵"的形态在 GA106 上可执行。
2. **vs legacy A 链：1.12×**（476.4 → 424.1 µs/层，41 → 2 launch，净赚 52 µs）。
   消除逐专家 launch 的卖点真实但小：A 的 ~120 µs launch 开销确实省掉了，
   但融合内核自己的 ticket-barrier 自旋 + 24 CTA 低占用把大部分吃了回去。
3. **可扩展性成立**：性能随每专家 CTA 数近线性（ctas 1→7：0.32x→2.12x，
   1339→200 µs/层），"独占单元"思想本身是好的。

**不能买回的：**
1. **产品现役 C 路径比 GES 快 2.38×**（178.6 vs 424.1 µs/层，75.6 vs 31.8 GB/s）。
   t6 的 moe_gateup_silu + moe_down_scatter 已经用 3 次 launch 贴着带宽跑；
   GES 的核心卖点（消除逐专家 launch）已被 C 解决——**这是本设计最重要的负面结论**。
   即使 GES 最优配置（ctas=7，199.8 µs）也仍输 C 1.12×。
2. **端到端 ≈ 0**：8 个 GPU 层即使全走 C，上限 0.315 ms / 45.35 ms ≈ 0.7%（§5.2）；
   绝对主体是 31/40 层在 CPU + 每 token 471 MB 文件读。GES 一个字节都改变不了。
3. **prefill 不适用**：批量 GEMM 快 18.9×（§7.4），融合形态与批量语义互斥。
4. **带宽天花板不动**：最优 67.6 GB/s vs 360 GB/s 标称；n=1 算术强度 3.7 FLOP/B
   （拐点 ~35）决定 GEMV 永远卡在延迟侧，GES 改变不了这个物理。

**一句话结论**：GES 原型证明了专家独占单元形态的正确性与可扩展性
（vs A 1.12×，自扩展 2.12×），但产品 C 路径已比它快 2.4×，端到端收益被
offload I/O 钳死在 <0.7%——**不建议进产品主路径**（§9.1）。唯一值得继续的形态
是 §4 的 persistent 多层内核 + prefetch_next_layer 重叠（把 8 层 16 次 launch
收成 1 次，上限 10-14%），且应先由 captain 用真实模型 A/B 验证"每层 launch
开销是否仍有 3 µs 量级"再决定投入（§9.3）。

---

## 9. 建议

1. **不把 GES 放进产品主路径**：现役 C 路径（`moe_gateup_silu` +
   `moe_down_scatter`）已经是 2 次有效 launch 贴着带宽跑，GES 只省 1 次 launch，
   却换来每 SM 只有 1-2 个 CTA 的低并发。实测倍数见 §7。
2. **真正该动的是 I/O 侧**：31/40 层在 CPU + 471 MB/token 的读盘是 45.35 ms 的绝对主体。
   任何 GPU 算子层面的收益上限都被 §5.2 的 0.3-0.7% 钳死。
3. **如果要继续这条线，唯一有意义的形态**是 §4 的 persistent 多层内核 +
   `prefetch_next_layer` 重叠，目标是把 8 层的 16 次 launch 收成 1 次；
   上限 10-14%，且要求 8 层权重全驻留。应先由 captain 用真实模型 A/B 验证
   "每层 launch 开销"是否真的还有 3 µs 量级，再决定是否投入。
4. prefill 维持 `q4km_gemm_prefill`（张量核 + 内核内 dequant）；
   GES 的融合形态与 prefill 的批量语义互斥。

---

## 附：与既有工作的关系

- t4（GEMV 融合，1.32×）：`q4km_gemv_decode` 是 GES 的单专家版；GES 把"8 个单专家"
  收进一个 kernel，但并发形态反而差。
- t5（grouped GEMM，理想 9.1 TFLOP/s）：prefill 侧的正解；GES 不与其竞争。
- t6（产品集成）：引入了 C 路径（`kernels.h:2223/2240`），这使 GES 的
  "消除逐专家 launch"卖点失效——**这是本设计最重要的负面结论**。
- t9（moe_offload 懒文件源 + 共享 pinned 池）：GES 的预取对接点就在
  `MoeOffloadRuntime::prefetch` / `prefetch_next_layer`（§4）。
