# Changelog

从 v0.1.14 起在此记录面向使用者的变更。更早版本见 git tag（`v0.1.13` 及以前）与
`docs/reports/INDEX.md` 中的报告。

## 未发布

### 代码精简（约 -52%）

- 删除与推理无关的周边：Win32 启动器（`launcher.cpp` / `serve.cpp` 的 HTTP 服务与 WebUI /
  `http_server.cpp` / `webui_select.cpp` / `webui/`）、GES（`ges.*` / `ges_energy.*` / 相关测试）、
  MTP 投机解码（`mtp.cpp`）、MoE 专家 CPU 卸载（`moe_offload.*`）以及 `tools/` 下的 Python 工具链。

### 新增

- **`cuda-check` + Windows CUDA 依赖预检**（`include/engine/cuda_precheck.h` /
  `src/cuda_precheck.cpp`）：不 `cuInit`、不分配显存，只读检查 NVIDIA 驱动（版本 ≥ 527.41）、
  NVRTC、同目录的 builtins、cuBLAS、cuBLAS Lt 与可选 cudart；逐项给出状态、路径、版本、
  Win32 错误码（126/127/193）与安装建议，`--json` 可机读。候选 DLL 先做 PE 校验（x64 位数、
  CUDA 12 版本、导出符号），不兼容的候选跳过不加载；带 `builtins` 版本不一致检测。
  `cuda::init()` / `cublas::init()` 在实际加载前先跑同一份预检，失败抛出可读错误
  （`run`/`serve` 打印后退出码 3），不再裸 `LoadLibrary` 失败。新增
  `tests/test_cuda_precheck.cpp`（81 checks）并入 `build.sh`。README §1.1 记录用法。
  实测：本机 `cuda-check` 全绿（driver 621.47 / API 13.5、NVRTC 12.9.86 + builtins 129、
  cuBLAS 12.9.2、cuBLAS Lt 12.9.2、cudart 12.9.79 可选）；把 PATH/用户目录屏蔽并在
  `DSH_NVRTC_PATH`/`DSH_CUBLAS_DIR` 放入伪造 DLL 与不存在路径后，`cuda-check` 退出码 1、
  `run` 退出码 3 并打印缺失/不兼容组件与修复建议。

- **属性测试 I11/I13**：`tests/test_prop_moe_router.cpp`（专家路由容量 + device/host top-k 一致性，
  168 组 / 342 checks，种子 0x51D11）与 `tests/test_prop_prefill_stream.cpp`（分块 prefill 等价性，
  f32/Q8_0/Q4_0 × 4 种切分，720 checks，种子 0x5EA11）。两者已接入 `build.sh`，默认种子与额外种子均绿。

- **GES — GPU Energy Super（实验特性，默认关闭，实测负结果）**：按提示词落地的 expert-slot 级
  逻辑 CTA 预算 + 反馈控制——`include/engine/ges.h` / `src/ges.cpp`（Scheduler / FeedbackController /
  Profiler / estimate_work，纯逻辑）、`include/engine/ges_energy.h` / `src/ges_energy.cpp`
  （NVML 功率采样 + 梯形积分 + J/token）、`kernels.h` 新增 `moe_gateup_silu_ges` /
  `moe_down_scatter_ges`（per-slot CTA 预算 + grid-stride 行循环，每行仍精确算一次）、
  `runner.cpp` 接入 host 路由融合 decode、`config.cpp` 新增 `ges_mode`（off 默认 /
  performance / balanced / energy）、`ges_credit`、`ges_feedback`、`ges_energy`（默认 false）、
  `ges_report`（JSON）。新增 `tests/test_ges_core.cpp`（73 checks）、`tests/test_ges_energy.cpp`
  （426 checks）、`tests/test_ges_kernel.cpp`（45/45）、`tools/ges_bench.py`（A/B/C/D 编排）与
  `docs/GES-PHASE0-AUDIT.md` / `GES-ENERGY-DESIGN.md` / `GES-ENERGY-REPORT.md`。
  实测（RTX 3060，3 次重复）：DeepSeek-Coder-V2-Lite-Q5_K_M decode 43.84 → performance 46.34
  （+5.7%）/ balanced 46.61（+6.3%）/ energy 59.68（+36%，含 NVML 逐层采样）；Huihui-35B
  Q4_K_M 40.63 → 42.47 / 42.75（+4.5% / +5.2%）；生成 token 与基线逐 token 相同。微基准
  172.6 µs 基线 vs GES budget 32→186.7、8→224.3、1→906.0 µs：**任何受限预算都更慢**。
  结论：单 token decode 每槽工作量相同且 memory-bound，没有可再平衡的空间；默认保持 off，
  仅作可观测性/实验用途。详见 `docs/GES-ENERGY-REPORT.md`。

- **Qwen4-35B-A3B (qwen4exp) 架构移植**（`src/qwen4exp.cpp`、`include/engine/qwen4_kernels.h`、
  `src/ir.cpp`、`src/runner.cpp`、`src/config.cpp`）：hyper-connection（4 stream）、
  PLE（NGram embedding 表 + 9 行 conv state）、QSA indexer、GatedDeltaNet、MoE 的前向与加载；
  `--ple-table-file` / `ENGINE_PLE_TABLE_FILE` 探测 shard2 的 `per_layer_token_embd.weight`；
  `ENGINE_Q4_SPARSE_MIN_CTX` 默认 2051。新增 IQ4_XS / IQ4_NL 的 CPU 反量化
  （`include/engine/quant_iq.h`、`src/quant_iq.cpp`、`tests/test_quant_iq.cpp` 70737 checks）。
  `engine info` 通过，`engine run` greedy 输出 `220 3296 14 14`；逐层与 HF transformers 一致。
  **注意**：18.55 GiB 模型在 12 GiB RTX 3060 上只有 8–14/40 层 MoE 专家在显存，其余走 CPU
  专家离载（≈5 tok/s，prefill 308 ms / decode 186 ms/token）；与 strata 参考仍不一致（未关闭）。
  详见 `docs/reports/QWEN4EXP-PORT.md`。

- **qwen4exp 融合 MoE 内核支持 IQ4_XS**（`include/engine/kernels.h` 的 `qrow_dot` /
  `qrows4` 新增 T=5，`src/runner.cpp` 的 `type_id` 映射 `IQ4_XS`，`iq4nl_lut` 移入
  `kQuantCommon`）：qwen4exp 专家 gate/up 是 IQ4_XS，此前融合 decode 因类型不在 0..4 而关闭，
  decode 每专家走 `dequant_iq4_xs` + cublas sgemm。现在 pin / `gpu_n<ne` 路径的
  `n_tokens==1` decode 走 `moe_gateup_silu` + `moe_down_scatter` 融合内核。新增
  `tests/test_moe_fused_iq4.cpp`（合成 IQ4_XS/Q4_K 权重，7 checks ALL PASS）。实测
  RTX 3060 `--ids 760,6511,314,9338,369 --n 16 --ctx 1024`：pin32 155.39→94.22 ms/token
  （1.65×）、pin64 153.74→80.26（1.92×）、pin96→48 148.61→76.00（1.96×）、pin128→64
  150.24→74.42（2.02×）、pin16 164.85→130.92（1.26×）；生成 token 与融合前逐位一致。
  默认 auto 的满 GPU 层走 per-layer CUDA graph（`can_fuse` 要求 `!layer_graph_mode_`），
  不受影响（197.42→205.21，噪声）。pin48/64 对默认 auto 约 2.6×。详见
  `docs/reports/QWEN4EXP-HOT-PIN.md` §5。

- **Q8_0 tiny-n_out split-K 门槛默认 128 → 2048**（`src/config.cpp` 的 `tiny_sk_max_nout`，
  `docs/CONFIG.md`）：qwen4exp 的 Q8_0 旁路矩阵（shexp / hc / ssm / attn k·v·o）n_out 只有
  4..2048，旧 128 门槛让它们走 1-warp/32-row 的 block-major GEMV（n_out=512 时只有 2 个
  block），SM 大量闲置；放宽后走 `Q80_TINY_SK` split-K。pin32（n16 ctx1024）3 对交替：
  旧 128 中位 82.8 ms/token → 新默认 64.2（1.29×）。新默认下 pin128 中位 55.80 ms/token
  （17.9 tok/s）：对默认 auto 168.81 约 3.0×、对融合前 pin 150.24 约 2.69×；生成 token 不变。
  跨模型对照 Qwythos-9B / DeepSeek-Coder-V2-Lite / Huihui-35B / Qwen3.5-9B 中性。详见
  `docs/reports/QWEN4EXP-HOT-PIN.md` §6。

- **`Q80_TINY_SK` 确定性 split-K**（`include/engine/kernels.h` 的新内核 `gemv_q8_0_skdet`，
  `src/runner.cpp`）：默认 `deterministic=auto`(on) 会把用 float atomicAdd 的 split-K 计划
  改道到非 split 的 `gemv_q8_0`（Q80），抵消了上一项的 tiny-n_out 提速（59.6 ms/token）。新内核
  每个 block 持 `8/ksplit` 行、每个 warp 算一个 split 部分和，在 shared 中按 k=0..ksplit-1
  固定次序相加（无全局原子、无 zero_fill 启动），`deterministic` 下 `Q80_TINY_SK` 保留原计划；
  ksplit 不整除 8 的显式覆盖仍回退 Q80。qwen4exp pin128 `--n 16 --ctx 1024`：59.61 →
  43.31 ms/token（17 → 23 tok/s），生成 token 逐位一致，3 次重复逐位相同。新增
  `tests/test_gemv_skdet.cpp`（6 组形状，rel_l2 ≈1e-7，重复启动逐位相同）。详见
  `docs/reports/QWEN4EXP-HOT-PIN.md` §7。

### 修复

- **qwen4exp prefill 非确定性**（`include/engine/kernels.h` `gd_norm_qk`）：GDN 的 q/k
  归一化原来让 4 个 warp 各自 `atomicAdd` 到 shared 的平方和，求和次序由调度决定。
  改为固定序归约（`part[8][2]` 由 thread 0 累加）。修复后 T=5 prompt 的 prefill logits
  两跑逐位一致；`--expert-pin-file` 热专家 pin 的结果也可重复。顺带新增
  `ENGINE_DUMP_LOGITS=1`（`src/main.cpp`，把生成前最后一行 top-8 logits 打到 stderr）。
  实测：qwen4exp 热专家 pin48/64 约 148–150 ms/token，默认 auto placement 197.4 ms/token
  ⇒ 1.33×；详见 `docs/reports/QWEN4EXP-HOT-PIN.md`。

- **WebUI 思考块状态恢复与稳定消息 ID**（`webui/app.html`）：会话消息现在持久化
  `thinkOpen` / `thinkTouched`，`normalizeSession` 为缺失或重复的 message id 重新分配
  稳定 id；`renderMessages` 不再按“第几个助手消息”的下标去对齐 `<details data-think>`，改为
  每条消息按自己的 id / `thinkOpen` 渲染。刷新、切换/切回会话、编辑保存截断、重新生成后，
  各条思考块的开合状态跟随消息本身；流式 `reasoning_content`/`<think>` 只自动展开用户
  未手动操作过的块（手动收起后不再被后续推理重新弹开）；details toggle 写回
  `thinkOpen` + `thinkTouched`。新增 `tools/webui_state_race_check.py`（headless Edge/CDP +
  本地 mock engine，无需 GPU）：Task3 34 项断言全绿（含切换/删除会话、编辑截断删除后续消息）。
- **WebUI HTTP 请求取消竞态**（`webui/app.html`）：用单调 `requestSeq` +
  `activeRequest {id, sessionId, controller}` 取代单个 `controller` 全局。`generate()` 的
  `finally` 只有在自己仍是 `activeRequest` 时才清 `busy`/`activeRequest`；`stopGen()` 只取走并
  abort 当前请求，`busy=false`、隐藏停止按钮、恢复输入框。旧请求的迟到 `finally`
  不再清掉新请求的 busy/controller，Stop 只取消当前请求。`webui_state_race_check.py`
  Task4 15 项断言全绿（同任务内 stop+send 竞态探针、HTTP 500 错误后恢复、竞态后再次 Stop、
  mock 侧观察到 abort）。

- **WebUI 文件与发行包一致性**：`webui/index.html`（llama.cpp 官方单文件 UI，tag b6000，MIT，
  4,413,949 B）及 `webui/LICENSE.llama.cpp.txt` 现在随仓库/源码包一起提供，`--webui llama`
  不再需要先 `fetch_webui.py`；`tools/make_source_archive.py` 把 `webui/app.html` /
  `webui/index.html` / 许可证列为缺失即失败的必需文件。
  `--webui ours|llama` 缺文件或不可读、`ENGINE_WEBUI_FILE` 不可读、未知 `--webui` 取值，
  现在都会在加载模型前打印 `[serve] ERROR: ...`（尝试路径 + 修复建议）并以退出码 1 结束，
  不再静默回退到内置极简页；只有显式 `--webui builtin` 才使用内置页。选择逻辑抽到
  `src/webui_select.cpp`（`include/engine/webui_select.h`），新增
  `tests/test_webui_select.cpp`（51 checks）；README / docs/WEBUI.md / docs/SERVE.md /
  THIRD-PARTY.md 的说明与发行内容对齐；`webui/README-APP.md` 同步。
- **最终 norm 解析可诊断**：`DenseRunner::load_weights()` 不再硬编码 `output_norm.weight`，改用
  `include/engine/norm_resolve.h`（候选序 + hidden 形状校验 + 全局 norm 兜底 + 歧义报告）。
  真实 `qwen4exp` 文件仍会正确拒绝加载（其唯一全局 norm `output_hc_norm.weight` 是
  8192 = 4×hidden 的超连接 norm，形状校验拦下，绑定它只会产生垃圾 logits），但错误消息会列出
  全部 90 个 `*norm*` 张量及元素数。新增 `tests/test_norm_resolve.cpp`（9/9）。缺口清单见
  `docs/design/qwen4exp-loader-gaps.md`（超连接 / PLE 20.5 GB / indexer / 融合张量切分四类，均非改名可解）。

### 实测补充（t9 之后的真实模型 A/B）

- `moe_offload=1` 在 Huihui-35B Q4_K_M（21.8 GB，ctx 2048）上端到端实测：惰性注册 10,240 源仅占
  7.8 MiB pinned staging，可正常装载；但 prefill 782 → **32,599 ms**、decode 45.35 → **1,372 ms/token**，
  约 **30x 回退**（每 token ~248 个 CPU 专家的同步文件读）。默认值继续为 false。
  详见 `docs/reports/T7-BENCHMARK.md` §3.4。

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

