# MoE 专家 offload 设计（t3 交付）

状态：**已实现为 `moe_offload` 运行时（t5）、已接线（t6/t9）**；默认关闭，原因见
[`reports/T7-BENCHMARK.md`](reports/T7-BENCHMARK.md)。本文记录设计取舍，事实以代码为准：
`include/engine/moe_offload.h`、`src/moe_offload.cpp`。

## 1. 问题

35B-A3B 级 MoE 在 12 GB 显存上无法全量驻留：层数 40、每层 256 专家，单层专家权重约 1.2–1.5 GiB
（Q4_K_M），全部驻留需要约 20 GiB 以上。现有引擎的两条专家路径：

| 路径 | 位置 | 代价 |
|---|---|---|
| GPU 常驻专家 | `L.q_experts[e]` 设备指针，`src/runner.cpp:~4617-4653` | 需要显存；放不下就整层下移 CPU |
| CPU 专家 | `L.host_gate/up/down[e]`（host 反量化为 f32），`src/runner.cpp:~4565-4595` | 逐 token 朴素三重循环，decode 主导项 |

实测（t7，Huihui-35B-A3B Q4_K_M，9/40 层在 GPU）：decode 44.6 ms/token，其中 CPU 专家路径占大头；
纯内核优化（Q4_K_M 融合 GEMV）端到端无可测收益，因为时间不在 GEMV 上。结论：要提速必须让
**CPU 专家也在 GPU 上算**，而显存只够放少量专家 → 需要"按需把专家搬进显存 + 缓存复用"。

## 2. 目标与非目标

目标：
1. 显存预算内（可配置 hot/warm 上限）让被调度的 CPU 专家的矩阵乘走 GPU 内核。
2. 拷贝与计算重叠：一次 H2D 不能被 decode 关键路径同步阻塞（除首用必修）。
3. 缓存命中率靠路由局部性（同一层 top-k 专家在相邻 token 上高度重复）。
4. 失败一律降级为既有 CPU 路径，不中断生成。

非目标：跨请求/跨会话的专家热度持久化；量化格式转换；多卡。

## 3. 方案总览

```
router ──► ids ──► observe()  ──► 预测器（按层衰减频率）
                      │                    │
                      ▼                    ▼
              refs/last_use/freq     prefetch_next_layer()
                      │                    │
                 ┌────┴────────────────────┴────┐
                 │  MoeOffloadRuntime           │
                 │  ┌─────────┐  ┌───────────┐  │
   acquire() ────┼─►│ hot 层  │  │ warm 层   │  │
                 │  └─────────┘  └───────────┘  │
                 │  淘汰评分 0.4·LRU+0.3·LFU     │
                 │          +0.2·recency        │
                 │          +0.1·layer_affinity │
                 └────────────┬─────────────────┘
                              │ pinned staging → cudaMemcpyAsync（专用 stream + event）
                              ▼
                       设备专家 blob（gate|up|down 量化切片）
                              │
                              ▼
                 QTensor 视图 → 既有 GPU 专家序列
                 gather → gate/up → silu → down → scatter
```

关键点：offload 槽位里放的是**量化字节**（与 GGUF 文件里逐字节相同），不是 f32 反量化副本。
这样 1 个专家 1 份数据（gate|up|down 融合），显存占用与常驻专家一致，且反量化复用既有内核。

## 4. 放置：host/device router 混合

沿用引擎既有放置决策（`expert_layer_fits_vram()`、`gpu_moe_layers`、`gpu_experts`），
offload 只接管"被判定为 CPU"的专家子集：

- `L.cpu_begin`：该层第一个放在 CPU 的专家下标（`-1` = 未决定）。
- forward 时 `e >= L.cpu_begin` 的专家先尝试 offload 快路径，失败再走 host matvec。
- 已 GPU 常驻的专家（`e < cpu_begin`）不经过 offload，避免与既有缓存重复管理。

这样 offload 不改变放置算法的结果，只改变"落在 CPU 上的那部分"的执行位置。

## 5. 两级缓存

两档容量（MiB，可配）：`hot`（默认 384）、`warm`（默认 192）。语义：

- **hot**：刚被 miss 插入或从 warm 晋升的条目，优先保留。
- **warm**：预取进入的条目；被 `acquire()` 命中 `promote_after`（默认 4）次后晋升 hot。
- 引用计数 `refs > 0` 的条目**永不淘汰**（正在计算中）；预算超限且无受害者时计
  `evictions_overshoot` 而不是越界分配。

淘汰评分（在同一档内选最小分淘汰）：

```
score = 0.4 · lru_norm + 0.3 · lfu_norm + 0.2 · recency_norm + 0.1 · layer_affinity
```

- `lru_norm`：距上次使用的逻辑时钟，归一化；
- `lfu_norm`：访问次数倒数（次数越少越先淘汰），归一化；
- `recency_norm`：与 LRU 的"近期"口径分开统计（预热期的条目不被立即视为旧）；
- `layer_affinity`：若该专家属于"下一层"，权重降低（保住预取目标）。

为什么不用纯 LRU：decode 的访问是"每层 top-k、层间轮转"，纯 LRU 会把上一层刚用完的专家立刻淘汰，
而它们在下一个 token 还会被再次选中；LFU 部分负责"长期热门不被打扰"，layer_affinity 负责
"下一层要用的别动"。

## 6. 拷贝管线

- host 侧使用**页锁定（pinned）** staging，`cudaMemcpyAsync` 才能真正异步；分页内存的
  `cudaMemcpyAsync` 会退化为同步。
- 专用 copy stream + `cudaEvent` 记录完成；计算 stream 通过 `stream_wait(event)` 等待，
  避免整条 stream 的 `cudaDeviceSynchronize`。
- 首次访问（`acquire` miss）必须等到位（否则算子读到脏数据），计 `acquire_misses`；
  若该槽已有在飞拷贝，`acquire` 等事件并计 `acquire_blocked`。
- 预取走 `allow_async=true` 路径，不等待，只投递。

## 7. 预取

按层维护"路由命中的衰减频率"（`PrefetchPredictor`，可选指数衰减）。每次 `observe(layer, ids, n)`
更新该层 trace；`prefetch_next_layer(current)` 取 `current+1` 层历史上的 top-`prefetch_depth`
（默认 2）投递预取。

选择"下一层"而不是"本层剩余专家"的原因：本层剩余专家在同一个 token 内马上就要用，
提前量不足；下一层有整层的计算时间可用来掩盖 H2D。

去重：已驻留或在飞的预取直接跳过（`prefetch_dedup`），避免同一专家重复拷贝。

## 8. 目标与实测

设计目标：offload 开销（拷贝+管理）占 decode 时间 **< 8%**。

t7 实测（eager 注册版）：**未达成可评价值**。原因不是开销，而是装载阶段就把 13,818 MiB 全量
pin 进 host staging，12 GB 机器直接 `cuMemAllocHost` OOM。因此当时默认值改为
`moe_offload=false`。

t9 已消除该阻塞并补上 forward 消费：

- 注册改为**惰性文件源 + 共享 pinned 池**：加载期只登记 `(layer, expert) → 路径/偏移/长度`
  三元段描述符，不读专家字节；pinned staging 槽数 = `max(2, prefetch_depth+2)`，按最大专家
  尺寸懒分配（35B 上约单专家字节数 × 4 槽），host 占用 O(pool) 而非 O(model)。
- `acquire()/`release()` 已接进 CPU 专家 forward：命中时把 gate|up|down 三片 QTensor 视图
  喂给与 GPU 常驻专家完全相同的 gather→gate/up→silu→down→scatter 序列，数学不变，只换权重
  位置；失败（含无 dequant scratch 的模型）一次性降级回 host 路径。

**诚实结论**：t9 宿主（成员）只在 tiny Q8_0 fixture 上做了端到端正确性验证
（mixed placement rel_l2 2.6e-05，全 CPU 降级 rel_l2 2.7e-07，见 §7 架构摘要），
**没有在 21.8 GB 的 Huihui-35B-A3B 上重跑**。所以 "<8% 开销" 仍未实测，默认值维持 false，
是否转正必须先用真实模型测 decode 吞吐与 `acquire_misses`/`bytes_h2d`。

## 9. 失败模式与降级

| 场景 | 行为 |
|---|---|
| runtime 构造失败（显存不足） | 打印警告，`moe_offload_rt_` 置空，全走既有路径 |
| 槽未注册 | `acquire` 返回 nullptr，调用方走 host 路径 |
| 预算压力无受害者 | 计 `evictions_overshoot`，本次退化为同步/直拷，不越界 |
| 拷贝未完成时被淘汰 | 拒绝淘汰（refs/在飞保护），返回 false |
| safetensors 容器 | 跳过注册（GGUF-only），专家计算不受影响 |
| 惰性文件源读失败 | `acquire` 返回 nullptr，计 `source_read_errors`，走 host 路径 |
| 模型无密集量化张量（多 token 量化 GEMM 无 dequant scratch） | 首次抛出的异常被捕获，告警一次并置 `moe_offload_math_ok_=false`，本进程其余专家全部走 host 路径 |

## 10. 被否方案

1. **全专家常驻 host + 每 token 全量 H2D**：H2D 带宽 ~12 GB/s，单层 1.3 GiB 级，一个 token 就是
   数十毫秒级，直接否。
2. **mmap 文件 + 页错误驱动**：无法控制预取与淘汰，且 pinned 缺失导致同步拷贝；否。
3. **f32 反量化副本进缓存**：显存占用 ×3.5（Q4_K_M→f32），缓存命中率暴跌；否。
4. **只做 CPU 端 SIMD 优化**：t7 已证明 CPU 专家路径的瓶颈是访存与逐 token 串行，SIMD 收益有限；
   否（保留为兜底）。
5. **把 expert 权重切成更细粒度（按 K 分块）流式**：拷贝次数爆炸、cuBLAS 无法高效利用；否。

## 11. 与既有 prefill 流式的关系

`prefill_stream_*`（`src/runner.cpp:6185+`）解决的是 **prefill**：一次性把整层专家搬进显存、
双缓冲重叠，按层轮转。offload 运行时解决的是 **decode**：显存只放少量专家、按访问热度复用。
两者不共享状态；prefill 流式激活时 `cpu_begin=ne`，offload 快路径自然不被触发。

## 12. 开放问题

- 惰性源（文件读 + 共享池）会引入 page cache 依赖，冷启动首 token 抖动需要测量。
- `observe()` 目前只在 host router 路径有现成的 int ids；device router 路径需要额外回读或近似。
- 跨 token 的专家热度是否值得持久化到磁盘（同一 prompt 分布下），需要 trace 数据支撑。
