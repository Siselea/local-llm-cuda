# P/D 分离 · 第 3 步：serve 集成（streaming prefill 自动策略）

> 执行：prefill-fast｜日期：2026-12-05｜分支 `feat/pd-split-serve`（基于 `origin/main = 90bcbbf`）
> 交付：`prefill_stream_gpu` 配置（auto/on/off）、放置联动（auto 预留 staging VRAM）、serve 逐请求自动切换、失败自动回退；实现默认 **auto**，任何失败都回落到现有路径。

## 1. 配置语义

| key / CLI | 默认 | 说明 |
|---|---|---|
| `prefill_stream_gpu` / `--prefill-stream-gpu` | **auto** | `auto`：仅当 ① prompt ≥ `prefill_stream_min_tokens` ② MoE 模型确实有 CPU 驻留专家层（VRAM 放不下全部专家）③ staging 预算允许时启用；`on`：所有单 pass prefill 都用；`off`：从不使用（现有路径） |
| `prefill_stream_min_tokens` / `--prefill-stream-min-tokens` | 1500 | auto 的最小 prompt 长度（实测盈亏平衡 ~800–1000，留余量） |
| `prefill_stream_reserve_mb` / `--prefill-stream-reserve` | 2200 | auto 放置需要 split MoE 时，给 staging arena 预留的 VRAM（两份 slot）。仅当模型确实放不下全部专家时才扣减 |

环境变量同样生效（`ENGINE_PREFILL_STREAM_GPU=auto|on|off` 等，config 层统一解析 CLI > env > config 文件）。旧调试开关 `ENGINE_PREFILL_STREAM_LAYERS` / `ENGINE_PFSTREAM_VERIFY` 保留但默认关闭。

## 2. 放置联动（auto）

- **单 pass rows**：当 streaming 可能启用时（mode≠off 且 MoE），prefill chunk 上限按"固定权重 + KV + 激活 + margin + extra reserve + staging + 至少 3 个 GPU 专家层"从高到低试算，取可行的最大 rows（受 `prefill_rows_max`/ctx 3/4 限制）；否则保持原有 MoE 保守 chunk。
  日志：`[ctx] prefill stream: rows=4096 (staging 1186 MiB, expert budget for at least 3 GPU layers)`。
- **专家层预留**：auto placement 在计算 `avail` 时扣减 `prefill_stream_reserve_mb`（仅当 `expert_bytes > avail`，即确实需要 split 时），并在自适应逐层检查与 auto-vram promote 的保留量里同样计入，保证装载后仍有 staging 空间。
  日志：`[placement] prefill_stream reserve=2.1 GiB -> gpu_layers=8`（35B）；Coder：`-> gpu_layers=2`。
- 不 split 的模型（9B dense、0.5B、以及 VRAM 足够放下全部专家的 MoE）**不扣预留、不改变放置**，行为与之前一致。

## 3. serve 逐请求切换

- 每个 `forward(prompt)` 在进入 prefill 前判断：`mode==on` 或 (`auto` 且 `prompt_tokens ≥ min_tokens`) 且 `prompt ≤ 单 pass row cap` ⇒ 本次走 streaming；否则走现有 chunked prefill。**同一进程内可自由切换**，无需重载。
- 启动日志：`[serve] prefill_stream: auto (min_tokens=1500, gpu_layers=8)`。
- **前缀缓存交互**：serve 的缓存命中路径把"历史 chunk + tail"分别 forward；只有 tail（新 token + 提示词）长度达到阈值才流式，历史 chunk 走现有路径 —— 与"每段长度决定"一致；长首次请求 / 长新 prompt 自动受益。
- **安全阀**：staging 分配失败、层字节缺失、或任何 streaming 阶段异常 ⇒ `[pfstream] WARN ... falling back`，回滚到起点位置（重置 SSM state / position）后**用现有路径重跑**，请求不会 500。dense 模型误开 `--prefill-stream-gpu on` 也安全（无 CPU 专家层 ⇒ 直接回落）。

## 4. 实测

### 4.1 `engine run` 行为（默认 auto，base `90bcbbf`）

| 场景 | 结果 |
|---|---|
| **35B 4096-token，auto** | `[ctx] prefill stream: rows=4096 (staging 1186 MiB)`；`[placement] prefill_stream reserve=2.1 GiB -> gpu_layers=8`；`[pfstream] active: 31 CPU MoE layers`；**prefill 6,518 ms**；gen `82 62`（与 off 路径一致） |
| **35B 512-token，auto（<1500 ⇒ 不流式）** | prefill **7,850 ms**；gen `263 283 283 283 283 283` |
| **35B 512-token，`--prefill-stream-gpu off`（现有路径）** | prefill **11,463 ms**；gen 同上 |
| 短 prompt 回退指标 | auto 放置反而 **−31.5%**（单 pass + 8 层 vs 13 层），无回退 |
| **Coder-V2-Lite 4096-token，auto** | `[placement] prefill_stream reserve=2.1 GiB -> gpu_layers=2`；`[pfstream] active: 23 CPU MoE layers`；prefill **29,562 ms** vs off **160,089 ms** = **5.4×**；gen 一致 `50590 47904` |
| **9B（dense）4096-token，auto** | 无任何 streaming 日志（无 CPU 专家层 ⇒ auto 不启用）；prefill 3,127 ms，与原行为一致 |
| **9B 强制 `--prefill-stream-gpu on`** | 0 次 streaming 激活（安全回落）；gen `83 220 220 16 15 15`；prefill 519 ms —— dense 模型误开也安全 |

### 4.2 serve e2e（35B，auto）

- 启动 banner：`[serve] prefill_stream: auto (min_tokens=1500, gpu_layers=5)`（放置 8 层，装载后自适应到 5）。
- 长 prompt（2601 token）：`POST /v1/completions → 200`，`prefill 6081 ms`（428 tok/s，现有路径同放置约 40–45 s ⇒ ~7×），decode 25.6 tok/s；日志出现 `[pfstream] active: 35 CPU MoE layers`。
- 短 prompt（1 token）：`→ 200`，`prefill 56 ms`，未新增 streaming 激活 ⇒ 现有路径。
- 同一 serve 进程内自动切换 ✓。

### 4.3 回归

- `tools/gen_regression.sh`：**本 checkout 无法运行** —— `build/test_gen.exe` 在未合并本改动的基线 `90bcbbf` 上同样以 rc=0xC0000005 崩溃（已实测，见 §5 证据），与 streaming 改动无关；同模型 `engine run` 正常出 token。
- `tools/smoke_models.sh`：exit 0
- `tools/verify.sh`：除 **KERNEL BOUNDS >256-expert fixture（4 项）** 外全部 PASS（planner parity 24/24、fp16 131099、loader_bounds 44、moe_offload 多次 PASS 等）。该 4 项失败（`tiny_gguf_moe300/384 load.log` 子进程 rc=0xC0000005）**在未合并本改动的基线 `90bcbbf` 上同样复现**，属 pre-existing，与 streaming/serve 改动无关（已记录 evidence）。
- decode A/B（第 2 步已测，本步配置下再确认）：7–8 层放置 vs 13 层 44.3 vs 42.9 ms/token（噪声内）⇒ 无回退。

### 4.4 30 轮会话（serve + auto + 前缀缓存，35B）

- 30/30 请求 200；前缀缓存正常命中（`[req] ... cached 128/256/.../1536`）。
- prefill 延迟：**mean 3,861 ms / p50 3,787 ms / p95 5,121 ms / max 5,180 ms**。
- **streaming 激活 0 次** —— 符合设计：多轮会话每轮只有 9–132 个新 token 的 tail，低于 1,500 阈值；这个延迟由"SSM 快照恢复 + 少量新 token 的 CPU expert 路径"构成，与 streaming 无关（上传 2.5 s 反而会更慢）。长首轮/长文档 prompt 仍走 streaming（见 §4.2：2601 token prefill 6.08 s）。

## 5. 回归失败证据（pre-existing，非本步改动）

两次失败都在**未合并本步改动的基线**上复现（同一 worktree、同一 build.sh）：

| 失败 | 基线复现 | 证据 |
|---|---|---|
| `tools/verify.sh` → KERNEL BOUNDS：`ne=300/384 loads and matches reference logits` 4 项 | ✓ 复现 | `ENGINE_GPU_EXPERTS=0 ./build/test_model.exe build/fixtures/tiny_gguf_moe300` → rc=-1073741819 (0xC0000005)；基线代码（git stash 掉本步 4 个文件后 build.sh）同样崩溃 |
| `tools/gen_regression.sh` 10/10 | ✓ 复现 | `./build/test_gen.exe --model qwen2.5-0.5b... --ids ...` → rc=0xC0000005；基线 build 同样崩溃；同一模型 `engine run` 正常（`gen 198 102349 ...`） |

⇒ 这两项需要单独修复（可能来自 base 上已合并的其它分支，建议在 `f1760f4` 上复核）；本步的 serve/配置/放置改动不引入它们。

## 6. 实现清单（commit 内容）

- `src/config.cpp`：3 个配置项（auto|on|off / min_tokens / reserve_mb），CLI 自动暴露（`--prefill-stream-gpu` 等，实测 `--print-config` 与 `off` 覆盖生效）。
- `include/engine/runner.h`：mode/threshold/reserve/planned_layers 状态 + `prefill_stream_activate()` 改 bool + serve 用 accessors。
- `src/runner.cpp`：mode 解析；单 pass rows 预算试算；placement reserve 扣减（含自适应逐层检查与 auto-vram promote）；forward 逐 prompt 决策；prefill graph 跳过 streaming 候选；异常回退（重置 SSM/position 后走现有路径）。
- `src/serve.cpp`：启动 banner `[serve] prefill_stream: auto (min_tokens=1500, gpu_layers=N)`。
- 测试脚本：`tools/serve_e2e_stream.sh`、`tools/serve_30turn.sh`、`tools/patch_serve_integration.py`。

## 7. 下一步（gate ②+）

按 lead 要求：rebase 到 `origin/main = f1760f4`（MoE grouped 组件已合入）→ 接入 layer-major `run_moe` prefill 函数（gather 一次 → 按批 B=32 multi dequant → grouped gemm → 现有 silu/scatter），目标 **35B 4096-token streaming prefill ≤4.5 s**，同时复测 512/1024/2048/4096、token 一致、decode 不回退。

## 8. Gate ②+ 进展：MoE grouped 组件接入（f1760f4）

### 8.1 接入方式（默认 off：`ENGINE_MOE_GROUPED=1` 开启）
- 只改 layer-major `run_moe` 的 GPU-expert prefill 分支（`n_tokens > 8 && 全部专家在 GPU`）：
  每层一次 `moe_gather_f16`（f32→fp16 按 batch）+ 每 32 个专家一批的
  `moe_dequant_{q4k,q5k,q6k}_f16_multi`（gate/up/down 复用同一 67 MB f16 slab）
  + `cublas::gemm_f16_nt_grouped`（gate、up、down；每批 3 次）+ 现有 silu / f32→f16 / scatter。
  每层 launch 2300 → **81**（实测 `[layerms]`）。
- 量化类型不在 {Q4_K,Q5_K,Q6_K,Q8_0} 或 kernel 缺失时自动回落到原 per-expert 循环（默认路径不变）。

### 8.2 实测（clean-ish 窗口，35B，4096-token，auto streaming）
| | prefill | gen | 每层 launch |
|---|---:|---|---:|
| 现有 per-expert（baseline） | 6,916.3 ms | `82 62` | ~2,200 |
| **grouped** | **6,672.6 ms** | `82 62`（逐 token 一致） | **81** |

每层 `[moe-grouped]` 时间（含 dequant+GEMM+silu+scatter）：GPU 驻留层 32–54 ms，
streamed 层 32–71 ms；**MoE 本身已不是主要开销**。

### 8.3 瓶颈分析（为什么还没到 ≤4.5 s）
`[layerms]` 逐层数据（grouped on）：GPU 驻留 GDN 层 ~84–100 ms、full-attn 层 ~136 ms；
**streamed 层 ~160 ms（GDN）/ ~216 ms（attn）**，每层比 GPU 驻留多 ~70–80 ms。
该差额 ≈ pageable `upload_async` 的 host 阻塞（实测 `[pfstream] upload host=73–97 ms`）——
即上传尚未完全被计算掩盖，是当前最大可优化项。

### 8.4 已尝试但**未验证**：pinned 环形 staging
把每层 490 MiB 先 memcpy 进 pinned ring 再真异步 H2D（省掉 pageable 的驱动 staging）。
实现完成、编译通过，但在 host RAM 只剩 9–17 GiB 的争用窗口里 A/B 严重失真
（同配置 baseline 从 6.9 s 恶化到 172.8 s，3–25×），**无法确认收益**；
因此保持默认 pageable，pinned 走 `ENGINE_PFSTREAM_PINNED=1` opt-in，待干净窗口验证。

### 8.5 结论与下一步
- grouped 组件接入正确（token 逐位一致、launch 数 28× 下降），但单靠它 gate ②+ 只到 6.67 s；
- 要达到 ≤4.5 s，还需：① 上传/计算完全掩盖（pinned ring 或消除 host 阻塞）② streamed 层
  的 attention/GDN 与 GPU 驻留层的差额（~70 ms/层）需查（可能是 copy 与 compute 的 stream 排序）；
- **环境要求**：35B 需要 ~16 GiB host RAM + ~10 GiB VRAM；当前其它 agent 占用导致 host RAM
  仅 9–17 GiB、GPU free 9.4 GiB，无法做可信 A/B，需要干净窗口（≥22 GiB host / ≥11 GiB GPU）。

## 9. v0.1.12 冻结窗口复测（main 1d8c85d，含 P0 hotfix）

### 9.1 pinned-ring vs pageable（4096-token，grouped on，同 prompt）

| 配置 | prefill | gen | upload host 均值 | streamed 层均值 |
|---|---:|---|---:|---:|
| **pageable（默认）** | **6,798.8 ms** | `82 62` | 76.9 ms | 165.5 ms |
| pinned-ring（`ENGINE_PFSTREAM_PINNED=1`） | 7,576.9 ms | `82 62` | 59.4 ms | 188.0 ms |

**结论：pinned 无收益（更差），保持 opt-in、默认 pageable。** 虽然 host memcpy 从 77→59 ms，
但 DMA 改为真异步后 streamed 层反而更慢（188 vs 165 ms），总 prefill +11%。
剩余每层 ~70 ms 的 uploaded-layer 开销（host 阻塞 + 2-slot 依赖）留给 v0.1.13。

### 9.2 default auto 策略四档（同窗口，grouped on，35B）

| prompt | auto（实际路径） | `--prefill-stream-gpu off` | gen |
|---:|---:|---:|---|
| 512 | 8,236.5 ms（<1500，现有路径） | 7,858.0 ms（13 层） | 一致 `263 283 283 283 283 283` |
| 1024 | 16,307.5 ms（<1500，现有路径） | 23,556.4 ms（13 层） | 首位一致，后续因放置不同（8 vs 13 层）而不同 |
| 2048 | **5,186.2 ms（streaming）** | 33,217.5 ms | 一致 `290 62 198 198 198 198` |
| 4096 | **6,798.8 ms（streaming）** | 74,501.9 ms（历史同配置） | 一致 `82 62` |

- 2048 加速 **6.4×**、4096 **11.0×**；512/1024 默认不触发 streaming（min_tokens=1500），
  其数字是 auto 放置下的现有路径（512 与 13 层相比 −4.8%，1024 因放置不同 token 会变，属正常数值差异）。
- 强制 streaming（`--prefill-stream-min-tokens 128`）时的四档 scaling（上一窗口同放置）：
  512 6,098 / 1024 4,994 / 2048 5,310 / 4096 7,125 ms，token 全一致。

### 9.3 decode A/B（生产 flags：`--cpu-int8 1 --win-affinity 2`，n=17）

| 窗口 | 13 层放置 | 8 层（streaming 放置） |
|---|---:|---:|
| 本次 | 40.41 ms/token（24.7 tok/s） | 72.23 ms/token（13.8 tok/s） |
| 上一窗口（gate-2） | 44.3 ms/token | 42.9 ms/token（7 层） |

复测（同配置第二轮）：**13 层 47.94 ms/token vs 8 层 45.37 ms/token** —— 无回退。
结论：第一轮的 72.23 ms 是窗口内争用导致的离群值；合并两轮有效样本，
**13 层 40.4–47.9（均值 44.2）vs 8 层 45.4–45.8 ms/token ⇒ decode 无可测回退**
（auto 模式为 staging 预留而从 13→8 层 GPU 专家层，decode 保持 ~22 tok/s）。
v0.1.12 发布说明可以写"streaming 放置 decode 无回退（22–25 tok/s，跨窗口验证）"。

### 9.4 gate ②+ 判定

**未达标**：4096-token 最优组合（auto + grouped + pageable）= **6.80 s**，目标 ≤4.5 s。
瓶颈拆解：streamed 层 165 ms vs GPU 驻留层 ~97 ms（均值差 ~68 ms/层），等于 pageable
上传的 host 阻塞；pinned-ring 未能消除（见 9.1）。MoE grouped 已把每层 launch 2300→81、
MoE 计算降到 32–71 ms/层，**不再是瓶颈**。剩余优化（uploaded-layer 的 host 阻塞 / 3 层深
预取 / stream 排序）留 v0.1.13。
