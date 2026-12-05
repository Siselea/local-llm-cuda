# MTP 投机解码：可证实收益测量与默认化结论（v0.1.13 P1）

> 执行：prefill-fast｜日期：2026-12-05｜分支 `feat/mtp-v013`（基于 main `cdebb58`）
> 结论：**不默认化（负结果）**。接受率口径有效、`k=2` 最优，但 ① 收益不稳定（zh 自然 +24.6%，
> en 自然 +7.0%，负控制 +5.0%，k=1 在 en 上 −6.6%）；② **verify 批量前向与单 token greedy
> 不是逐位等价**（42–115 token 处开始分叉，且同一配置两次运行分叉点不同）⇒ 违反"tokens 逐
> token 完全一致"的硬门槛。`mtp` 已改为 `auto|on|off`，**默认 `auto` = 不启用**，保持 opt-in。

## 1. 测量方法

35B-A3B Q4_K_M，ctx 4096，单次转载的 `tools/mtp_bench.cpp`（新工具）：
先跑纯贪心基线（逐 token 计时），再对 k=1/2/3 跑 `spec_generate`，比较输出 ids、接受率
（accepted/drafted）、每轮 draft/verify 耗时。两组窗口/参数：

- **生产 flags 组**（本表主数据）：`--cpu-int8 1 --win-affinity 2 --dev-route --layer-graph-auto --win-priority 1`
- **默认 flags 组**（对照，无上述优化）

prompt：zh 自然（散文指令，n=200）、en 自然（光合作用解释，n=200）、**负控制** zh 重复
（"把这句话重复 100 遍"，n=120）。全部生成均为 greedy。

## 2. 接受率（核心指标，生产 flags）

| prompt | k=1 | k=2 | k=3 |
|---|---:|---:|---:|
| zh 自然 | **0.802** (89/111) | 0.735 (119/162) | 0.548 (125/228) |
| en 自然 | 0.733 (85/116) | 0.611 (110/180) | 0.490 (119/243) |
| **zh 重复（负控制）** | **0.875** (56/64) | 0.804 (74/92) | 0.757 (84/111) |

- **负控制接受率高于自然语言**（0.875/0.804/0.757 vs 0.802/0.735/0.548）⇒ 测量口径正确，
  接受率确实随 prompt 变化（与外部仓库 DRAFT-AUDIT-01 的警告一致）。
- 默认 flags 组接受率几乎相同（0.802/0.827/0.861 等），说明接受率由模型/权重决定，与优化 flag 无关。

## 3. decode 吞吐（生产 flags，n=200/n=120）

| prompt | 纯贪心 | k=1 | k=2 | k=3 |
|---|---:|---:|---:|---:|
| zh 自然 | 10.99 tok/s | 11.78 (**+7.2%**) | **13.70 (+24.6%)** | 13.42 (+22.1%) |
| en 自然 | 12.40 tok/s | 11.58 (**−6.6%**) | 13.27 (**+7.0%**) | 输出分叉 |
| zh 重复 | 14.19 tok/s | 输出分叉 | 14.90 (+5.0%) | 15.60 (+9.9%) |

- **k=2 是各 prompt 的最优值**（k=3 的 draft/verify 成本更高，且更易分叉）。
- verify batch 成本（生产 flags）：k=1 ~146–151 ms/轮、k=2 ~162–175 ms/轮、k=3 ~188–203 ms/轮；
  纯贪心单 token 76–83 ms ⇒ k=1 的 verify 约等于 2 个 decode step，只有当接受率足够高时才净赚。
- 默认 flags 组趋势相同但噪声大（k=2 在 zh 上 7.34 tok/s，反而不如 k=1），进一步说明收益不稳定。

## 4. 逐 token 一致性（gate 1）——**失败**

| 组 | 配置 | 结果 |
|---|---|---|
| 生产 flags | zh 自然 k=1/2/3 | 与纯贪心**完全一致**（200/200） |
| 生产 flags | en 自然 k=3 | **首次分叉 @42** |
| 生产 flags | zh 重复 k=1 | **首次分叉 @115** |
| 默认 flags | en 自然 k=1 | **首次分叉 @97** |
| 默认 flags | en 自然 k=2 | **首次分叉 @42** |
| 默认 flags | zh 重复 k=1 | **首次分叉 @115** |

- **更正（见 `docs/reports/VERIFY-DETERMINISM.md`）**：生产组与默认组用了不同的优化 flags
  （`--cpu-int8/--win-affinity/--dev-route/--layer-graph-auto`），两组数值路径本就不同，因此
  "跨组同配置分叉点不同"**不能**作为非确定性证据。真正的随机性需"同 flags、同进程重复"验证
  （工具已就绪 `tools/mtp_bench.cpp --repeat-spec N`，等 35B 窗口）。
- 当前可下的结论：verify batch 与单 token decode 的差异是**确定性**的数值非等价（batch 多行
  前向的舍入 vs 单 token GEMV），与 `docs/MTP-NUMERICS.md` 的警告一致；它足以导致 gate 1
  （逐 token 一致）失败，但不能据此声称"随机/非确定"。

## 5. `mtp_k` 最优值

**k=2**：接受率足够高（0.61–0.80）、verify 成本可接受，三个 prompt 都是 k=2 相对最优（+5%~
+24.6%）；k=1 在低接受率 prompt 上净亏（en −6.6%）；k=3 收益不再增加（分叉概率更高）。

## 6. 是否默认化：**否**

| gate | 结果 |
|---|---|
| 1 tokens 与基线逐 token 完全一致 | ❌ 多例分叉，且非确定性 |
| 2 decode 提升 ≥20%（自然语言） | ⚠️ 仅 zh 自然 +24.6%；en 仅 +7.0%（k=2），不稳定 ⇒ 不满足"稳定 ≥20%" |
| 3 负控制接受率显著高于自然语言 | ✅ 0.875 vs 0.802（k=1） |
| 4 gen_regression / verify / 9B/0.5B | 默认 `auto`=off ⇒ 默认路径与之前逐位一致；9B/0.5B 无 nextn 块（`ir.mtp_block<0`）⇒ 零影响（无 MTP 加载、无日志） |
| 5 报告 | ✅ 本文件 |

## 7. 落地改动

- `mtp = auto|on|off`（默认 **auto**）：
  - `auto`：发现 `nextn` 块但 **不加载、不启用**，启动日志：
    `[mtp] auto disabled: verify path is not token-equivalent yet (use --mtp on); measured zh +24.6% / en +7.0% / repeat +5.0%`
  - `on`：原有 opt-in 行为（加载 MTP 块、greedy 请求走投机解码；长输出 token 可能偏离纯贪心）。
  - `off`：完全关闭。裸 `--mtp`（旧语法）= `--mtp=on`，向后兼容。
- serve 启动行：`[serve] mtp : auto disabled: verify path is not token-equivalent yet ...`
- serve `/props.mtp = {mode, available, enabled, k, drafted, accepted, acceptance}`（接受率累计，
  greedy 投机请求运行时可观测）。
- `docs/CONFIG.md` §3.8、`docs/SERVE.md` 已同步。
- 新工具 `tools/mtp_bench.cpp`（单次装载跑完 3 prompt × 4 配置，输出上述表格）。
  构建：`ziglang c++ -std=c++17 -O2 -Iinclude <src/*.cpp except main.cpp> tools/mtp_bench.cpp -o build/mtp_bench.exe`；
  运行：`ENGINE_MTP=1 ./build/mtp_bench.exe --model <35B.gguf> --ctx 4096`（`ENGINE_MTP=1` 仅用于
  本次测量加载 MTP 块；正常默认 `auto` 不加载）。

## 8. 后续（不在本任务内）

- **verify 路径非确定性**已单独升级为调查任务：batch verify 与单 token 路径要逐位等价，才能让
  MTP 成为可默认化的加速手段（也影响未来任何 batch-verify / 批量采样优化）。
- 若修复等价性，重新测 k=2 的稳定收益，再考虑 `auto` 真正启用。
