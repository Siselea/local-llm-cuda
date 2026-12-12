# MoE 专家 offload 架构与实现摘要（t3 交付）

配套设计文档：[`moe_offload_design.md`](moe_offload_design.md)（为什么这么设计）；
实测报告：[`reports/T7-BENCHMARK.md`](reports/T7-BENCHMARK.md)（为什么默认关）。
本文是**代码地图**：每个结论都能落到文件与行号。

## 1. 文件

| 文件 | 作用 |
|---|---|
| `include/engine/moe_offload.h` | 公共 API：`OffloadConfig`、`SlotInfo`、`PrefetchPredictor`、`MoeOffloadRuntime`、`ExpertStats` |
| `src/moe_offload.cpp` | 实现：槽表、两级缓存、淘汰评分、pinned staging、copy stream + event、预取 |
| `tests/test_moe_offload.cpp` | 单测（8 个用例，含 GGUF Q8_0 逐位往返） |
| `src/runner.cpp:3567-3672` | `DenseRunner::wire_expert_offload()`：装载期把每个专家注册进运行时 |
| `src/runner.cpp`（MoE 专家循环） | forward 消费点：`offload_expert()`（t9，见 §6） |
| `include/engine/runner.h:690-694` | runner 侧字段：`moe_offload_on_`、`moe_hot_mb_`、`moe_warm_mb_`、`moe_prefetch_depth_`、`moe_offload_rt_` |
| `src/config.cpp` | 4 个配置项注册与校验 |
| `docs/CONFIG.md` §3.2.2 | 配置表 |

## 2. API

```cpp
struct OffloadConfig {
  size_t hot_budget_bytes  = 384 << 20;
  size_t warm_budget_bytes = 192 << 20;
  int    prefetch_depth    = 2;
  int    promote_after     = 4;
};

class MoeOffloadRuntime {
  void register_expert(int layer, int expert, const void* host_bytes, size_t bytes);
  const void* acquire(int layer, int expert, bool allow_async = true); // nullptr = 未注册
  void release(int layer, int expert);
  bool prefetch(int layer, int expert);
  int  prefetch_next_layer(int current_layer, int n_predict = -1);
  void observe(int layer, const int* expert_ids, int n_experts);
  bool evict(int layer, int expert);
  void wait_copies();
  SlotInfo slot_info(int layer, int expert) const;
  const void* device_ptr(int layer, int expert) const;
  const ExpertStats& stats() const;
};
```

语义契约（与实现一致）：

- `acquire` 返回**设备指针**，调用方用完必须 `release`；两者按 (layer, expert) 配对。
- `acquire` 命中常驻 → `acquire_hits`；需要拷贝 → `acquire_misses`；等已投递拷贝 →
  `acquire_blocked`。
- 未注册的槽返回 `nullptr`，不抛异常（forward 侧据此降级）。
- `register_expert` 是"拷贝进 pinned staging"的语义（在内存中复制）；重复注册会替换源。
- 单线程：decode 循环独占；`cuda::` 图捕获期间不得使用（拷贝助手在捕获期跳过）。

## 3. 数据布局

一个槽 = 一个专家的 `gate | up | down` 三段量化字节，首尾相接：

```
blob[0 .. qg)            gate  (n_out=expert_inter, n_in=hidden)
blob[qg .. qg+qu)        up    (expert_inter, hidden)
blob[qg+qu .. qg+qu+qd)  down  (hidden, expert_inter)
qg = tg->nbytes / n_expert，等等（wire_expert_offload 已按此切分）
```

因此 forward 侧只需用 `QTensor{type, block_bytes, block_elems, n_out, n_in, raw=device_ptr+偏移}`
建三个视图，即可复用既有量化 matmul（`src/runner.cpp:5026` 起）。这是"offload 不改算子"的关键：
缓存里存的就是内核本来要吃的字节。

## 4. 缓存结构

`Impl` 内维护 `std::unordered_map<(layer,expert), Slot>`：

```cpp
struct Slot {
  SlotState state;      // HostOnly / CopyInFlight / Device
  size_t bytes;
  bool warm;            // false = hot
  int refs;             // >0 不可淘汰
  uint64_t last_use;    // 逻辑时钟
  uint32_t freq;
  cuda::Buffer dev;     // 设备缓冲
  cudaEvent_t ev;       // 拷贝完成事件
  // host 源（t5：pinned staging；t9：文件描述符 + 共享池）
};
```

两级预算：hot 满 → 只在 hot 内淘汰；hot 有空间时 warm miss 插入 hot（miss-insert 进 hot）。
warm 条目被 `acquire` 命中 `promote_after` 次晋升 hot。

## 5. 统计项（`ExpertStats`）

`acquire_hits/misses/blocked`、`evictions/evictions_warm/evictions_overshoot`、`promotions`、
`prefetch_issued/dedup/hits`、`copies_async/copies_sync`、`bytes_h2d`、
`resident_hot_bytes/resident_warm_bytes`；t9 新增 `prefetch_skipped`（共享池无空槽，预取跳过而非阻塞）、
`source_read_errors`（惰性文件读失败）、`staging_reuses`（pinned 槽内存复用次数）。
诊断时优先看 `acquire_misses` 与 `bytes_h2d`：前者决定 PCIe 压力，后者决定是否值得继续调预算。

## 6. 接线状态

| 环节 | 状态 |
|---|---|
| 配置项 + 默认值（`moe_offload=false`） | 完成（t6/t7） |
| 装载期注册（`wire_expert_offload`） | 完成（t6，eager）→ 完成（t9，**惰性描述符**：`register_expert_source` + `set_layer_layout`，加载期 0 pinned） |
| planner `OffloadBudget`/`OffloadPlan` + `--plan` 输出 | 完成（t6） |
| forward 消费（CPU 专家走上 offload） | 完成（t9）：`runner.cpp` `offload_expert()` 重放 GPU 专家序列；失败降级 host |
| 惰性源（文件 + 共享 pinned 池） | 完成（t9）：池槽 `max(2, prefetch_depth+2)`，`acquire` 时读文件，`release` 只放引用 |
| 端到端 A/B（decode 吞吐、命中率） | 已测（2026-12-12，Huihui-35B 21.8 GB）：decode 45.35 → **1,372 ms/token**、prefill 782 → **32,599 ms**，约 30x 回退；默认值维持 false，见 `reports/T7-BENCHMARK.md` §3.4 |

## 7. 测试

`bash build.sh test_moe_offload.exe && ./build/test_moe_offload.exe` —— 9 个用例（前 8 个为 t5，最后一行为 t9）：

1. 注册/命中/释放；
2. 未注册返回 nullptr；
3. refcount 保护下不可淘汰；
4. 预算压力下淘汰且不越界（`evictions_overshoot`）；
5. warm→hot 晋升（`promote_after`）；
6. 预取去重（`prefetch_dedup`）；
7. 预测器衰减频率与 top-k 顺序；
8. GGUF Q8_0 专家 blob 下载后逐位一致。
9. `lazy_file_sources`（t9）：临时文件里放带填充的 gate/up/down 三片、6 专家、2 槽池——逐位比对
   `download_expert`，staged 峰值 ≤ 池容量，`staging_reuses>0`，淘汰后重新 `acquire` 仍逐位一致，
   不可读源返回 nullptr 且 `source_read_errors` 递增，预取从不超过池槽数。

## 8. 已知缺口

1. **默认仍关闭**：装载 OOM 已由惰性源消除，但真实 A/B 是 **30x 回退**（§6 末行）。转正的前提不是调预算，
   而是批量化 staging + 整 token 级异步预读 + mmap/page cache：当前实现每 token 同步读 ~471 MB。
2. **真实模型未验证 fast path**：t9 的端到端证据来自 tiny Q8_0 fixture；35B 上 mixed placement 是否
   如预期全部命中 GPU 序列，取决于该模型有密集量化张量（有 dequant scratch）。
3. `observe()` 在 device-router 路径缺少现成的 int ids（host router 路径有）。
4. 惰性源依赖 OS page cache，冷启动首 token 的抖动未测量。
5. `acquire()` 的冷读是调用线程上的同步 `std::ifstream`，冷 miss 会阻塞该 token 的专家计算。
6. 无跨进程/跨请求热度持久化。
