# GES Rotation 设计文档（t18）

> GES = Grouped Expert Splitting（t15 交付，engine/docs/GES-DESIGN.md）：每个专家一个
> 融合内核（Q4_K_M dequant + gate/up GEMV + silu + down GEMV），专家各占一组 CTA
> （"加速单元"），最后加权 atomicAdd 汇总。本文档是它的**旋转扩展**：当"单一专家→
> 单一足额单元"的静态分配不成立时（单元不够、或权重放不进显存），怎么轮转。
>
> 所有实测数字来自 engine/tests/test_ges_rotation.cpp（seed=20261212, ctas=3），
> 测量环境见 §6。**本文不承诺任何倍数**——只给实测数字 + 物理下限。

## 0. 模型与硬件常量（Huihui-35B-A3B Q4_K_M）

| 量 | 值 | 来源 |
|---|---|---|
| hidden / expert_ffn | 2048 / 512 | engine/docs/sprint-12gb/*.json |
| 专家数 / top-k | 256 / 8（每 token 激活） | 同上 |
| 每专家权重 | gate+up+down = 3×589824 B = 1.6875 MiB | Q4_K_M 144B superblock |
| 每层 top-8 权重流量 | 8×1.6875 = 13.5 MiB | |
| MoE 层数 / GPU 常驻 | 40 / 8（现状 8/40 split） | runner.cpp 现状 |
| 全部 40 层流式下限 | 40×13.5 = **540 MiB/token** | |
| GPU | RTX 3060 12GB（GA106，28 SM，~360 GB/s 峰值） | |
| 现状 decode | 45.35 ms/token（8/40 层 GPU，其余 CPU） | t7 基准 |

t15 静态 GES 实测（同形状合成权重，8 专家 top-8，一层）：D 静态融合 = 424 µs/层
（31.8 GB/s），产品 C 路径 = 179 µs/层（75.6 GB/s），legacy A = 476 µs/层。
**C 比 D 快 2.38×** —— 静态 GES 已经输给产品路径，旋转扩展必须先回答"它能不能
把差距追回来"，再谈别的。

## 1. 变体 a：层内波次轮转（resident weights）

**动机**：静态 GES 给每个专家固定 ctas_per_expert 个 CTA。28 SM、top-8 时
ctas=3 → 24 CTA，接近占用上限；但若 ctas 必须更小（寄存器压力、或要留 SM 给
非 MoE 算子），每专家分到的单元就"不足额"。变体 a 不增加单元总量，而是把
**时间切片**：S 个槽位（每槽 ctas 个 CTA），W = 8/S 个波次，槽位算完当前专家
（"卸载"）立即接受调度表里的下一个专家（"预备专家顶上"）。

**内核结构**（ges_rot_layer，test_ges_rotation.cpp）：
- grid = S × ctas_per_expert，block = 256，shared = 8 KiB（x[2048] f32）；
- 调度表 sched[s*W+w]（wave w 槽位 s 处理专家 w*S+s），一次 launch 跑完整层；
- 每槽单调 ticket barrier（bars[s]，wave w 目标 = ticket_base+(w+1)×ctas），
  有界 spin 4e6 → timeouts[s]（违反共驻假设变成可计数超时而不是死锁）；
- 数学与 ges_fused_layer 逐位同构（同一 ges_qrow_dot），parity 只受 atomicAdd
  顺序影响（实测 ~1e-7）。

**什么时候赢/输**（实测见 §6.2）：
- 赢面：只有当"每专家单元数"是瓶颈时。t15 sweep 已证明 ctas 1→7 是 2.12× 
  自扩展（1339→200 µs），即单元数才是 decode GEMV 的并行度来源；波次轮转
  不增加单元，只重新分配时间 → **预期不优于同总 CTA 数的静态布局**，实测确认。
- 输面：每波多一次 barrier + 波次循环开销；S 越小波次越多、barrier 越贵。
- 适用场景：专家数 > 槽位数且**权重常驻**（如 256 专家模型每 token 只激活 8 个、
  但槽位组要服务多层）——本模型 top-8 = 全部槽位活跃，轮转没有空闲专家可轮。

## 2. 变体 b：跨层专家流式（expert streaming）

**动机**：显存装不下全部专家权重时（256 专家 × 1.6875 MiB = 432 MiB/层 × 40 层
= 17 GiB > 12 GB 卡），GPU 只持有 S 个专家槽位，权重按需从 host/磁盘流入，
算完即弃，槽位轮转给下一批专家。**这是 moe_offload 的"设备侧专家缓存"形态**：
- 对接点 1：MoeOffloadRuntime::prefetch(layer, expert)（engine/src/moe_offload.cpp:513）
  —— HostOnly 条目 copy_in(warm_tier=true, CopyMode::AsyncFire, wait_for_slot=false)，
  正是"预备专家提前入槽"的现有接口；
- 对接点 2：prefetch_next_layer(current, n_predict)（moe_offload.cpp:532）——
  predictor 预测下一层 top-k，跨层预取；
- 对接点 3：共享 pinned 池（moe_offload.cpp:108-110，max(2, prefetch_depth+2) 槽，
  PinnedBuffer = cuMemHostAlloc，moe_offload.cpp:397）—— 本测试的 host arena
  用同一原语。

**双缓冲机制**（test_ges_rotation.cpp stream_bench 实测）：
- 设备侧 2 套槽位 arena（2×S×1.6875 MiB）；波次 w 用 set w&1；
- 拷贝流 C1 + 计算流 C2（显式 stream：legacy 默认流会与 C1 互相串行化，
  用默认流测"重叠"是假结果）；
- Event::record_on/stream_wait（cuda.h:191-194，cuStreamWaitEvent）做跨流排序：
  拷贝(w)→ev_copy[w]→C2 等待→launch(w)→ev_comp[w]；set 复用前 C1 等 ev_comp[w-2]
  （"算完立即卸载"的硬件级表达）；
- 上传用 Buffer::upload_async（cuda.cpp:553，g_stream 上的 cuMemcpyHtoDAsync）。

**物理下限（先于一切收益讨论）**：
每 token 全部 40 层都要 540 MiB 权重流量。变体 b 不能消灭这个流量，只能决定
它从哪来、以及能否与计算重叠：
- 全 host-pinned 流式：540 MiB ÷ 实测 pinned H2D 带宽 = §6.3 数字；
- 全磁盘流式：540 MiB ÷ 实测文件读带宽 = §6.3 数字；
- 与现状 45.35 ms/token 对比：见 §6.4 结论。

## 3. 失败模式

1. **barrier 共驻违反**：槽位 CTA 必须共驻（spin 等齐）。S×ctas ≤ 28 SM 时可保证；
   超卖 → 有界 spin 超时（timeouts[]），测试断言 == 0。
2. **ticket int32 溢出**：bars[] 单调累加，每 launch +ctas（rot_stream）或 +W×ctas
   （rot_layer）。~22 token/s × 8 层 × 3 = ~528/s，int32 需 ~130 年——实际安全，
   但长驻进程应定期重建 bars（或改 int64）。
3. **Q4_K_M 块头 bank conflict**：ges_qrow_dot 每 lane 读不同 superblock 的
   scale/min 字节（p[4..12]），32 lane × 4B 跨度 → 无冲突（每 lane 独立 144B 块）；
   t15 已验证 67.6 GB/s 上限不是 bank conflict 而是 DRAM/PCIe。
4. **寄存器溢出**：ges_qrow_dot 与 ges_fused_layer 同构，t15 无 spill 报告。
5. **双缓冲竞态**：set 复用必须等上一波计算完成（ev_comp[w-2]）；漏等 → 
   读到半新半旧权重（数值错但不崩）。测试用 parity + 重叠/串行双路对比兜底。
6. **WDDM 同步开销**：本主机 pinned copy→kernel 依赖延迟 ~25-35 µs（cuda.cpp:406
   注释，产品实测）；小传输（1.69 MiB/专家）的流水线收益会被它吃掉一部分。
7. **共享 bars[] 的陈旧槽位 bug（实测发现并修复）**：首版让 fn_fused（8 个专家
   bar，每次 launch 各 +ctas）与 ges_rot_layer（S 个槽位 bar，每次 +W×ctas）共用
   同一 bars[] 与同一 host ticket。ROT2（S=2）只推进 bars[0..1]，bars[2..7] 停留在
   fn_fused 的旧值；随后 ROT8 的目标 tb+ctas 对槽位 2-7 不可达 → **确定性 18 次
   spin 超时（6 槽 × 3 CTA），每次 launch 白烧 0.26 s**（4e6 × nanosleep(64)），
   bench 被拖成分钟级。结果仍正确（超时 break 远晚于 ~0.2 ms 的 phase-1 工作，
   竞态窗口未兑现），但计数与时间全污染。修复：每个 S 独立 bar 区域 + 每族独立
   ticket（engine/tests/test_ges_rotation.cpp bar_b 48 ints 布局），并在 burn 后加
   内容性探针（10× GES launch 计时，idle ~450 µs，>2 ms 打 WARN 提示 GPU 被共享）。
   教训：**单调 ticket barrier 的 host 侧 ticket 必须与 kernel 侧 bar 的推进量按
   区域一一对应；共用数组 + 不同 S 的 launch 序列 = 陈旧槽位**。

## 4. 与产品路径的关系（诚实边界）

- GES/旋转**只加速 GPU 常驻专家的计算**。现状 31/40 层在 CPU，每 token 471 MB
  文件读 + CPU 计算才是 45.35 ms/token 的主项（t7/t9 实测）。变体 a 对现状
  端到端的影响 = 0（8 层 GPU 部分本来就用产品 C 路径，且 C 比 GES 快 2.38×）。
- 变体 b 改变的是"offload 的 GPU 侧形态"：把 copy_in 的专家放进轮转槽位、
  与计算重叠。它的收益上限 = 现状 offload 等待时间中被重叠掉的部分，
  **不可能超过 H2D/文件读带宽下限**（§2）。
- t9 已实测：moe_offload 真实 A/B 是 30× 回退（懒加载文件源），瓶颈在文件读
  与回退逻辑，不在 GPU 侧调度。变体 b 若要对现状有贡献，前提是权重已在
  pinned RAM（注册过 register_expert）——而本机 RAM 现状见 §6.5。

## 5. 结论（实测后填写）

**变体 a（层内槽位轮换）：对本机配置无收益。** 实测 R8（W=1）≈ 静态 D
（1.04×，run3）；R4/R2/R1 严格按 D×(8/S) 缩放（run3：2.05×/3.39×/6.94×；
run4 seed=7：1.89×/3.51×/6.76×）——轮转不增加计算单元，只把同样 8 个专家的
工作分给更少 CTA，延迟 ∝ 波数。轮转的价值场景是"装不下全部专家 CTA"
（256 专家大模型、SM 预算 < 24 CTAs、或需限制常驻占用率）；top-8 + 28 SM
下静态 D 即最优旋转形态。产品 C 路径仍比 D 快 1.85–2.68×（run 间变动），
轮转没有缩小这个差距（R8 比 C 慢 1.75–2.56×）。

**变体 b（跨层专家流式）：机制有效，物理不许可。** 双缓冲重叠实测 −35%
（run3 S=2：4652.8→3006.6 µs）/ −47%（run4 seed=7：5566.8→2937.9 µs），
证明 C1/C2 双流 + 事件链设计正确；S=4 时 copy >> compute，重叠无隐藏空间
（run3 ON 反而更差 4319.7 > 3539.4）。但 H2D 是绝对主导项：实测 3.9–6.4
GB/s（两次 run 间波动），540 MiB/token 流式下限 = **88.3–144.3 ms/token**，
比现状产品 45.35 ms/token 差 **1.9–3.2×**；即便按理想 12 GB/s PCIe 也只
47.2 ms ≈ 打平，不可能大幅赢。磁盘直读流式下限 440–820 ms/token（差
10–18×）。且主机 RAM 仅 0.42 GiB 可用（strata 占用），21.8 GB 权重根本无法
驻留 RAM——"host-pinned 流式"前提在本机现状下不成立。t9 实测 A/B（30×
回退）同样证明 offload 瓶颈在文件读，不在 GPU 调度。

**GES 轮转在本机能买回什么：什么都买不回。** 在当前 8/40 层 GPU +
CPU/offload 的产品配置下，变体 b 的流式下限与变体 a 的波次缩放都打不过
现状。**不能买回什么：** ① 471 MB/token 的文件读 offload 瓶颈（变体 b
只会更糟）；② PCIe/H2D 带宽上限（实测 ≤ 6.4 GB/s）；③ 产品 C 路径已有的
融合收益。**剩余价值：** ① 验证 ticket barrier / 槽位轮换机制正确性
（parity 5.1–7.1e-08、co-residency 0、双 seed 复现、超时 bug 修复闭环）；
② 留下实测 H2D/磁盘下限，供未来硬件升级（PCIe 5.0、RAM 充足）时重估
变体 b——届时 88–144 ms 的流式下限就是可达性能上界；③ §3.7 的 stale-bar
bug 与修复作为团队资产（"单调 ticket barrier 的 host ticket 必须与 kernel
bar 推进量按区域一一对应"）。

## 6. 实测数据（test_ges_rotation.cpp，seed=20261212 ctas=3）

### 6.1 parity

run3（seed=20261212 ctas=3，空闲 GPU，6/6 PASS，EXIT=0）：

| 检查 | rel_l2 | 阈值 | 结果 |
|---|---|---|---|
| rotation S=2 vs legacy A（gemv_q4k 41 launches） | 5.137e-08 | 1e-5 | PASS |
| rotation S=8 vs legacy A | 6.329e-08 | 1e-5 | PASS |
| rotation S=2 vs CPU f64 reference | 6.717e-08 | 1e-4 | PASS |
| rotation S=2 vs static GES fused (D) | 5.943e-08 | 1e-5 | PASS |
| legacy A vs CPU f64 reference | 6.255e-08 | 1e-4 | PASS |
| barrier co-residency（spin timeouts） | 0 | 0 | PASS |

输出探针：||y_ref||=4.230469e+05，||y_R2||=4.230469e+05，max|y_R2−y_ref|=1.953e-03
（与 t15 完全一致——同一合成权重/seed）。rel 差异 ~1e-7 量级全部来自 f32
atomicAdd 顺序，与 t15 相同结论。

**修复前（run1/run2）parity 数值同样正确**（R2 vs A 5.09–5.19e-08）：bar 陈旧
bug 只污染 timeouts 计数与时间（每 launch 白烧 0.26 s），不产生数值错误——
超时 break（0.26 s）远晚于 phase-1 实际工作（~0.2 ms），竞态窗口从未兑现。
这本身是 §3.7 的教训：靠超时兜底的 barrier 在"超时 >> 工作"时数值上无害、
性能上致命。

**seed=7 复跑（run4，iters=30，引擎日志 ges_rot_run4.log）：ALL PASS 6/6，
EXIT=0**——parity R2 vs A 5.646e-08、R8 vs A 6.913e-08、R2 vs f64
7.147e-08、R2 vs D 6.809e-08、A vs f64 6.931e-08，timeouts 0，||y_ref||=
1.319961e+05，内容性探针 598.6 µs（无 WARN）。结论与 seed 无关。

### 6.2 decode µs/layer（resident，一层 top-8）

run3，60 iters，一层 top-8，空闲 GPU（内容性探针 445.3 µs ≈ idle 基准）：

| path | launches | µs/layer | GB/s | tok/s* |
|---|---|---|---|---|
| A gemv_q4k chain (legacy) | 41 | 586.3 | 23.0 | 213 |
| C gateup+down_scatter (product) | 3 | **183.0** | **73.8** | **683** |
| D GES fused static (t15) | 2 | 489.8 | 27.6 | 255 |
| R rotation S=8 (W=1) | 2 | 469.1 | 28.8 | 266 |
| R rotation S=4 (W=2) | 2 | 1003.2 | 13.5 | 125 |
| R rotation S=2 (W=4) | 2 | 1658.7 | 8.1 | 75 |
| R rotation S=1 (W=8) | 2 | 3400.2 | 4.0 | 37 |

speedups：D/A=1.20×，R8/D=1.04×，R2/D=0.30×，R1/D=0.14×，**D/C=2.68×**，R2/C=0.11×

读数：
- **波次延迟严格按 R_S ≈ D×(8/S) 缩放**（R4=2.05×D，R2=3.39×D，R1=6.94×D）——
  barrier/调度开销可忽略，起决定作用的是每 CTA 的工作量 ∝ W = 8/S。这精确
  证实 §1 的预期：波次轮转不增加计算单元，槽位减半 = 每单元工作翻倍。
- R8（W=1，无波次）≈ D（1.04×）：纯轮转内核结构与静态融合等价。
- 产品 C 路径仍比最好的旋转快 2.56×（比静态 D 快 2.68×）——与 t15 的 2.38×
  同向（run3 绝对值比 t15 高 5–15%：A 586 vs 476、D 490 vs 424，主机环境
  差异；比值 D/C 2.68 vs 2.38 一致）。

### 6.3 H2D 带宽 + 文件读 + 流式下限

run3，upload_async+sync，20 iters：

| 传输大小 | pinned (GB/s) | pageable (GB/s) |
|---|---|---|
| 1 expert (1.69 MiB) | 6.12 | 4.89 |
| 1 layer (13.5 MiB) | 3.92 | 5.40 |
| 32 MiB | 4.81 | 5.90 |

文件读：../1401-install/downloads/1401-Windows-2.7.2.zip，272.2 MiB / 222.0 ms =
**1.29 GB/s**（page-cache 状态未知；strata.exe 在活跃的主机上，按"warm-ish
上界"对待，不是冷读保证）。

**流式下限（40 层 × 13.5 MiB = 540 MiB = 566.2 MB / token）**：
- 全 host-pinned 流式：540 MiB ÷ 3.92 GB/s = **144.3 ms/token**
- 全磁盘流式：540 MiB ÷ 1.29 GB/s = **440.3 ms/token**
- 现状产品 decode（8/40 层 GPU + CPU/offload 其余）：**45.35 ms/token**
- 计算下限（D 静态，仅 GPU 常驻 8 层）：8 × 489.8 µs = **3.92 ms/token**

环境警告：实测 H2D 3.9–6.1 GB/s 远低于 PCIe 4.0 x16 能力（~12–20 GB/s），
原因：strata.exe 持有 CUDA 上下文 + 主机 RAM 仅 0.42 GiB 可用（pinned 分配
受限）+ WDDM。**run4（seed=7）复测：pinned 6.06/6.41/6.43、pageable 5.03/6.00/6.15
GB/s，文件读 0.69 GB/s（272.2 MiB/413.6 ms）→ 下限 88.3 / 820.3 ms/token。**
H2D 在两次 run 间波动 3.9–6.4 GB/s（主机环境噪声），但结论不变：流式下限
比现状差 1.9–3.2×，且**即便按理想 12 GB/s 算，540 MiB = 47.2 ms ≈ 现状
45.35 ms——全专家流式最好情况也只是打平，不可能大幅赢。**

### 6.4 流式轮转模拟（变体 b 机制）

run3，pinned host → VRAM 槽位 arena，每层延迟（µs，含 per-iter sync，nit=30）：

| cell | µs/layer |
|---|---|
| stream S=2 overlap OFF（copy+compute 串行） | 4652.8 |
| stream S=2 overlap ON（双缓冲） | **3006.6**（−35%） |
| stream S=4 overlap OFF | 3539.4 |
| stream S=4 overlap ON | 4319.7（**更差**） |
| 组件：S=2 copies only（H2D 13.5 MiB） | 2280.8 |
| 组件：S=2 compute only（resident） | 1666.2 |
| 组件：S=4 copies only | 3838.0 |
| 组件：S=4 compute only | 832.3 |
| 参照：D 静态 resident | 489.8 |

读数：
- 双缓冲重叠机制本身有效：S=2 时 copy(2280.8) 与 compute(1666.2) 量级相当，
  ON 把串行 4652.8 压到 3006.6（隐藏了 ~35%）。
- **S=4 时 ON 反而更差**（4319.7 > OFF 3539.4）：copy-only 3838 >> compute-only
  832，拷贝完全主导，重叠无隐藏空间，只剩事件/流同步开销。重叠收益的前提是
  copy ≈ compute。
- 最好的流式 cell（S=2 ON = 3006.6 µs/层）仍比 resident D（489.8）慢 **6.1×**——
  H2D 是绝对主导项。流式变体在本机打不过 resident 计算，更打不过现状产品
  （见 §6.3 下限）。

### 6.5 环境

- GPU：RTX 3060 12GB（GA106，28 SM），测量时空闲（util 0%）；strata.exe
  （PID 8712，产品 0.1.77 engine）持有 ~10 GB 显存上下文，空闲 2.03 GiB。
- RAM：MemTotal 31.9 GiB，**MemAvailable 仅 0.42 GiB**（strata 占用）→ 21.8 GB
  权重不可能驻留 RAM，变体 b 的"host-pinned 流式"前提在本机现状下不成立。
- 污染事件：run1 期间 strata 转为活跃（GPU 100%，3 次采样持续），parity 耗时
  ~4 min（正常 ~10 s），decode bench 17 min 无输出 → kill。run2（GPU 0%）暴露
  bar 陈旧 bug（确定性 18 timeouts）。run3 = 修复后 + 空闲 GPU → 干净完整。
- 内容性探针（run3 新增）：GES launch 445.3 µs ≈ idle 基准 450 µs → run3 数据
  可信；>2 ms 会打 WARN。
