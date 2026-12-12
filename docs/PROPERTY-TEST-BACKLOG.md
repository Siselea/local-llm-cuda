# 属性测试与不变量清单（PROPERTY-TEST BACKLOG）

> 生成：2026-12-11，领导层会话（单一对话约束下）。目的：把每个修过的 bug 变成属性测试；
> 把隐含不变量形式化——能证明的证明，不能证明的找反例。
> 方法：来源 = git 历史 93 个 fix/feat 提交 + docs/reports 审计 + docs/GRAPH-INVARIANTS.md + 记忆库。
> 判据：每条不变量给出「形式化陈述 / 来源 bug / 现有防线 / 缺口 / 验证策略」。

## 0. 现状盘点（2026-12-11 实测）

- 跟踪代码：C/C++/CUDA/头文件 55,945 行；Python 24,914 行（含 tools/pyref/tests）。
- 行为相关 fix 提交 66 个中仅 16 个同提交触碰 tests/；其余靠 tools/*_probe.py、
  verify.sh（51 项）、gen_regression.sh、check_clean_build.sh 兜底。
- 已有测试资产：tests/*.cpp 40 个（loader/kernel/kv/fp16/json/launcher/moe/...），
  tools/fuzz_gguf.py、webui_e2e.py、serve_edge_cases.py、graph_cache_regression.sh 等。
- 树内垃圾（不计入跟踪 LOC 但污染检索）：*.pre* 备份 60+ 个（gitignore 覆盖）、
  build/ 8.5GB 快照与日志、nohup.out、tools/patch_*.py 一次性补丁脚本 7 个。

## 1. 不变量目录

### I1 graph 缓存代数失效（已形式化、已有回归）
陈述：设 G 为 cuda::g_graph_launches 代数计数器。任何"按发射计数判活"的宿主缓存 C，
其判活谓词必须包含 C.graph == G；即一次 Graph::launch() 必然使全部此类缓存失效。
来源：2026-11-21 DeepSeek-V2 quant_reuse_ 误复用上一 token int8 暂存（重复 token 发散）。
防线：docs/GRAPH-INVARIANTS.md 不变量1 + tools/graph_cache_regression.sh。
缺口：无（模板化自检清单已写入文档）。

### I2 capture 期间宿主操作静默跳过
陈述：录制期内 Buffer::upload/download(_async)、copy_d2d_async、stream_sync 不执行；
被录序列不得依赖其语义；诊断 env（ENGINE_DUMP*/PROFILE/PIPE_PROF/KPROF）须先关 graph。
防线：GRAPH-INVARIANTS.md 不变量2。缺口：靠文档约定，无自动检查 → 建议加静态扫描脚本
（grep 诊断 env 读取点是否都在 graph 关闭分支）。

### I3 replay 语义与录制期宿主状态无关
陈述：capture 只记录不执行；逐 token 变化的量（位置 pos_dev_、ctx 相关 launch 配置、
指针）不得冻结进图；懒捕获 = 首 token 正常执行 + 同调用内录制。
防线：GRAPH-INVARIANTS.md 不变量3；qwen35.cpp / MLA 段实现。
缺口：无自动检查 → 属性测试候选：对同一输入跑 graph on/off 两路径，逐 token + logits 逐字节一致
（graph_cache_regression.sh 已覆盖开关组合，可推广到全部图化段）。

### I4 测量账本口径
陈述：一次性捕获成本不属于稳态（ENGINE_DEC_SKIP=2 或单独口径）；ENGINE_DBG_LAYERMS 不入账；
发射计数下降用 ENGINE_PIPE_PROF 证明。
防线：GRAPH-INVARIANTS.md 不变量4。缺口：纯流程约定。

### I5 加载器边界（loader bounds）
陈述（合取）：
  (a) 分片路径解析后必须落在模型目录内（path containment，防 ../ 逃逸）；
  (b) GGUF 字符串数组元素数 ≤ 上限（DoS #3，审计 v0.1.9）；
  (c) 元数据 n_elements 不溢出（#6）；
  (d) 多分片不重复计入 overlap（#2）。
来源：667d203 fix(loader)、审计 #2/#3/#4/#6。
防线：tests/test_loader_bounds.cpp（663 行）、test_gguf.cpp。
缺口：属性测试化——对随机畸形 GGUF 头（fuzz_gguf.py 已有骨架）断言：要么加载成功且
元数据自洽，要么以可诊断错误拒绝；永不崩溃/永不越界读。

### I6 量化 KV lane→block 映射
陈述：对任意 head_dim ∈ {64,128,256,...} 与任意 kv_type ∈ {q8_0,q4_0,f16}，
kernel 内 lane→block 索引映射与参考 dequant 逐元素一致。
来源：审计 #1（5e544b9）。防线：tests/test_kv_quant_heads.cpp、test_kv_f16.cpp、test_prefill_attn_gqa_quant.cpp。
缺口：head_dim 枚举是否全？→ 属性测试：对 head_dim 全集 × kv_type 全集做随机偏移对拍。

### I7 f32→f16 次正规单源转换
陈述：全引擎 f32→f16 转换只经单一实现；对次正规数/边界值（±0、min_normal、min_subnormal、
inf/nan）该实现与参考（llama.cpp ggml 转换）逐位一致。
来源：审计 #5（9c64b18）、cc2907c。防线：tests/test_fp16.cpp。
缺口：是否覆盖全部调用点？→ 静态扫描：grep 所有 __float2half/手动位转换，断言单源。

### I8 解码确定性
陈述：相同输入 + 相同 flag ⇒ 逐 token id 与 logits 逐字节可复现；归约顺序固定
（MoE down-scatter、split-K GEMV 无 atomicAdd）。
来源：f8c90d0、af0c100（atomicAdd 根因）、17f93cf。
防线：gen_regression.sh（10/10）、VERIFY-DETERMINISM.md。
缺口：MTP 路径 batch-verify ≠ serial 仍是已知反例（见 I17）。

### I9 HTTP 服务边界
陈述（合取）：
  (a) accepted socket 有 SO_SNDTIMEO=10s 上界（慢读者不挂死）；
  (b) 关停期间排队连接得 503，不悬挂；
  (c) 非 stream JSON 的非法 UTF-8 尾 ⇒ 仍输出合法 JSON（8ef33b1 保证）。
来源：87ac6ea、26a7776、30e041e 审计。
防线：tools/serve_edge_cases.py（slowloris/断连/并发）、serve_send_timeout_probe.py、
serve_rst_shutdown_probe.py、test_json_utf8.cpp、test_json_strict.cpp、test_json_depth.cpp。
缺口：基本齐；补属性：随机坏请求矩阵（截断/深嵌套/坏 UTF-8/超大 header）→ 4xx/503，永不 500 悬挂。

### I10 tokenizer 严格性
陈述：严格 UTF-8 校验；token 预算边界；特殊 token 原子性；emoji ZWJ/CJK 扩展 B/RTL/组合字符
与参考实现逐 id 一致。
来源：e9a041e、check_tok_edges.py。防线：tools/check_tok_edges.py、tests/test_json_utf8.cpp。
缺口：无（已属性化程度较高）。

### I11 专家路由容量与一致性
陈述（6267417 之后）：
1. expert_count 1..4096 一律走 device router（动态 smem 上限 4096），>4096 与 0 被拒；
   ">256 走 host 回退"是已废弃的旧契约，测试若按旧契约写会在 257 组失败。
2. 对同一 logits，device 路由内核与浮点行为等价的 host 参考必须选出同一 top-k
   （集合、顺序、权重、归一化和一致）。
来源：5ead6ef、6267417。
防线：`tests/test_prop_moe_router.cpp`（已写，种子驱动，`build.sh` 已接线）：
168 组 ne∈{1,8,255,256,257,512,1024} × topk{1,4,8} × sigmoid/norm × n_tokens{1,8} 对拍
真实 `moe_route` 内核（`include/engine/kernels.h:2257-2302`，NVRTC 前缀 = `kQuantCommon`+`kMoeFused`）；
342 checks，种子 0x51D11；另 1 与 0xDEADBEEF 也绿。`runner::device_route_supported` 的 4096/4097 边界已断言。
未覆盖：>4096 的 host 路由**执行**（只断言谓词）、n_tokens>8（`src/runner.cpp:4474-4475` 的 gate）、
Q4_K/Q5_K 真实专家上的已知数值差（`src/runner.cpp:4457-4460`）。

### I12 cuda::Event 懒创建
陈述：任何 cuda::Event 成员可在 cuda::init() 之前构造；首次使用时懒创建；
init 后所有 Event 可用且不重复创建。
来源：3e56899（f16 KV 接线时 Event 成员先于 init 崩溃）。
缺口：已写 tests/test_prop_event.cpp（种子驱动 P1–P4：init 前构造/init 后可用/elapsed 合法/未用析构 no-op），build.sh 已加目标；待运行许可后纳入 verify.sh。

### I13 流式 prefill 等价性（split-prefill equivalence）
陈述：对任意分块切分 {c_i}，streaming prefill 产出的 KV/状态/后续 token 与整体 prefill
逐 token 一致（4096 token 实测 10.46× 且 token identical）。
来源：ced293c（预取游标 bug）、6518145、PD-SPLIT gate。
防线：`tests/test_prop_prefill_stream.cpp`（已写，种子驱动，`build.sh` 已接线）：组件级等价证明——
f32 rep=8/4/1、Q8_0/Q4_0 rep=8 × T∈{1,2,7,19,37,64} × 切分{整块, 均匀, 1+rest, 随机}，
K/V 缓存逐字节相等、每块注意力与整段一致，720 checks，种子 0x5EA11（另 1 与 0x12345678 也绿）；
输出先 NaN 毒化 + 反空洞断言（毒化区必须被真实写入），并有"故意改坏 pstart 必然失败"的负控制。
未覆盖：runner 级 4096-token 真模型 A/B（需装载模型）、kv_type=3 f16、rep 非 1/4/8、
`DenseRunner` rows_ 分块循环。

### I14 放置决策收敛与 pyref 平价
陈述：auto 档放置计划对同一（显存,内存,模型）输入是确定函数；与 pyref/cli.py 18 字段逐字段一致；
收敛到实测空闲 VRAM（cuMemAlloc 失败回退链存在）。
来源：e4a1cf2、388106a、b67fdeb。防线：tools/diff_plan.py（M2 门槛）。
缺口：属性测试——随机 (vram,ram,model) 三元组扫描断言确定性 + 平价 + 无越界放置。

### I15 CPU 基线可移植性
陈述：发布二进制在 x86_64_v3（无 AVX-512）机器上不得触发非法指令（0xC000001D）；
编译基线固定 -mcpu=x86_64_v3，CI 与本地 gate 一致。
来源：b9ea73c（CI -mcpu=native 事故）、12902b9。
防线：tools/check_cpu_baseline.py、check_clean_build.sh。缺口：无（已 gate 化）。

### I16 MTP batch-verify ≠ serial（已知未闭合反例）
陈述（待否证/待修复）：投机解码 batch-verify 与 serial 逐 token 一致——已知 4 个 token-fork 反例。
来源：MTP 负结果记忆、af0c100。现状：MTP 默认关闭。
行动：这是"找反例"任务的活案例——把 4 个 fork case 固化为最小复现夹具，
形式化差异来源（atomicAdd 已修 f8c90d0 后是否仍 fork？需重测），决定修复或永久关闭。

## 2. Bug→测试缺口矩阵（行为相关、无同提交测试的 fix）

| 提交 | 修复 | 现有防线 | 缺口动作 |
|---|---|---|---|
| ced293c | prefill 流预取游标 + 真重叠 | gen_regression(4096) | I13 随机分块属性测试 |
| 3e56899 | Event 懒创建 | 无 | I12 单元测试 |
| 089b36b | launcher 滚动裁剪 | test_launcher.py? | 视覆盖补 UI 夹具 |
| d04d755 | launcher ctx 数值框/IME | test_launcher.py | 同上 |
| 95db1f2 | webui 双重转义 | webui_render_check.py | 已覆盖 |
| 87ac6ea | SO_SNDTIMEO | serve_send_timeout_probe | 已覆盖 |
| 26a7776 | 关停 503 | serve_rst_shutdown_probe | 已覆盖 |
| e4a1cf2 | planner KV 布局/平价 | diff_plan.py | I14 扫描属性化 |
| 388106a | 放置收敛实测 VRAM | 无直接 | I14 扫描 |
| b67fdeb | serve VRAM 预留 | 无直接 | I14 扫描 |
| 5ead6ef/6267417 | >256 专家 | 部分 | I11 双路径对拍 |
| d0eff70/a780408 | f16 KV 全链 | test_kv_f16 | 补 kv_type=3 × ctx 边界矩阵 |
| f212034 等确定性文档 | 固定序归约 | gen_regression | 已覆盖 |

## 3. 属性测试 harness 计划

1. 复用 tests/ 现有 C++ 夹具生成器（make_tiny_*.py）做随机化种子扫描：
   每个不变量一个 property 脚本，输入 = (随机种子, 结构参数)，断言 = 不变量谓词。
2. Python 侧（serve/tokenizer/GGUF）复用 tools/fuzz_gguf.py + serve_edge_cases.py 骨架，
   加 seed 矩阵与崩溃/悬挂/越界三类否定断言。
3. 形式化：能在注释/文档中给出证明梗概的（I1/I3/I5a/I15）写证明梗概；
   不能的（I16）以反例夹具收尾；其余以"随机对拍 + 否定断言"作为经验性验证并标注级别。
4. 全部纳入 verify.sh / check_clean_build.sh，保证回归。

## 4. 与"代码减半"目标的关系

减半是跟踪 LOC 目标（55.9K C++ → ~28K）。候选杠杆（按实测重复度排序，待量化）：
- dequant 多副本：q4km.cpp(50 处)/cpu_matvec.cpp(42)/kernels.h(4)/tests/dequant_proto.h(9)
  → 单源化（记忆 engine-moe-grouped 已有 kMoeGrouped 多源 dequant 组件可复用）。
- *.pre* 备份与 build/ 快照：清理树（不影响跟踪 LOC，但减少检索/审计噪声）。
- 测试 harness 样板合并；tools/ 一次性 patch_*.py 归档。
- 死代码扫描（legacy KV 路径 retire_legacy_kv.py 已存在未跑）。
注意：100× 性能提升在本硬件物理不可达（历史最好实测 11.4× serve）；
按诚实纪律只报告实测数字，目标改为"逐项 gate 化 + 实测最优"。
