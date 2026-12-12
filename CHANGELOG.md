# Changelog

从 v0.1.14 起在此记录面向使用者的变更。更早版本见 git tag（`v0.1.13` 及以前）与
`docs/reports/INDEX.md` 中的报告。

## v0.1.14 — 2026-12-12

### 新增

- **Q4_K_M 融合内核**（t4/t6）：decode 用融合 GEMV（`q4km_decode`），prefill 用融合
  dequant+GEMM（`q4km_prefill`）。decode 默认开、与既有 `gemv_q4k` 逐位一致；prefill 默认关。
  单测 `tests/test_q4km_kernels.cpp`（25/25：8 个 GEMV 形状、6 个 GEMM 形状，rel_l2 对 f64 参考）。
- **MoE 专家 offload 运行时**（t3/t5）：两级 hot/warm 缓存、评分淘汰（LRU+L FU+recency+layer
  affinity）、pinned staging、独立 stream 异步拷贝、次层预取；单测 `tests/test_moe_offload.cpp`（8/8，
  含 GGUF Q8_0 逐位往返）。**默认关闭**（见“变更”）。
- **MoE offload 惰性源 + forward 消费**（t9）：装载期只登记 `(layer, expert)` 的三段文件描述符
  （gate/up/down 各自偏移），不再把全量专家 pin 进内存；pinned staging 缩成
  `max(2, prefetch_depth+2)` 个共享槽，按最大专家尺寸懒分配。CPU 侧专家被路由到时由
  `offload_expert()` 取槽、把三片 QTensor 视图喂给与 GPU 常驻专家相同的
  gather→gate/up→silu→down→scatter 序列，数学不变；失败/无 dequant scratch 一次性降级 host 路径。
  单测 9/9（新增 `lazy_file_sources`），并在 tiny Q8_0 fixture 上做端到端验证（mixed placement
  rel_l2 2.6e-05、全 CPU 降级 rel_l2 2.7e-07）。
- **规划器 offload 预算/计划**（`OffloadBudget`/`OffloadPlan`，`--plan` 输出）。
- **6 个新配置项**写入配置注册表（严格校验），见 `docs/CONFIG.md` §3.2.2。
- **属性测试 backlog**：`docs/PROPERTY-TEST-BACKLOG.md`（I1–I16 不变量 + bug→测试缺口矩阵）；
  I12 Event 惰性创建属性测试 `tests/test_prop_event.cpp`。
- **集成/裁剪计划**：`docs/INTEGRATION-PLAN.md`（受行为不变前提约束的可达裁剪面）。

### 变更

- `moe_offload` **默认值 true → false**。本机实测：35B（40 层）全量注册需 13,818 MiB host
  staging（pinned），装载时 `cuMemAllocHost` 直接 OOM；默认开会让“显存够就能跑”的模型装载失败。
  需要实验时显式 `--moe-offload 1`。（t9 已把注册改为惰性描述符、消除该 OOM，但真实模型的
  decode 开销未测，默认值暂不转正。）
- `q4km_prefill` 保持默认关：本机 35B 2000-token prefill，融合 GEMM 15.98 s vs 基线 12.76 s
  （**慢 25%**），保留 cuBLAS 路径。

### 修复（v0.1.13 之后的 hotfix）

- 启动器在引擎崩溃/模型列表为空时不再静默失败（`启动.bat` 检测并给出原因）。
- 构建固定 x86-64-v3 基线，并在发布门禁中加入 AVX-512 防御性检查（避免 v0.1.12/v0.1.13 的
  发布二进制在旧 CPU 上崩溃）。

### 实测结论（t7，详见 `docs/reports/T7-BENCHMARK.md`）

| 场景 | 结果 |
|---|---|
| decode，q4km 开/关（Huihui-35B，9/40 层 MoE 在 GPU） | 44.63 vs 44.77 ms/token —— 噪声内，无增益（瓶颈在 CPU 专家路径） |
| prefill 2000 token，基线 / 融合 GEMM | 12.76 s（156.7 tok/s）/ 15.98 s（125.2 tok/s） |
| `moe_offload=1` | 注册 7,680 专家 / 13.8 GiB staged 后装载 OOM |

### 已知限制（本轮新增）

- offload 的 decode 收益**尚未在真实 35B 模型上测过**：t9 只证明装载不再 OOM、fast path 数学正确
  （tiny fixture），所以默认值维持 false，转正需真实 A/B。
- `acquire()` 对冷文件源是调用线程上的同步读，冷 miss 会阻塞当前 token 的该专家。
- 未在 device-router 路径采集 `observe()` 所需的 int 专家 id（host router 路径已接）。
- `qwen4exp`（Qwen4-35B-A3B GGUF）与 MXFP4 专家（gpt-oss-20b）仍不可加载。
