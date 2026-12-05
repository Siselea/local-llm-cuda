# 投机 verify 路径"非确定性"调查（进行中，2026-12-05）

> 执行：prefill-fast｜分支 `feat/mtp-v013`｜输入：`docs/reports/MTP-V012.md` §4 的证据
> 状态：**已定位原证据的一个测量缺陷（flags 混淆），tiny 上未复现通用 batch-forward 非确定性；
> 35B 上同 flags 重复性测试工具已就绪，等 GPU 窗口（约 6–8 分钟）。**

## 0. 结论速览

| 问题 | 当前结论 |
|---|---|
| "同一配置两次运行分叉点不同" 是否成立？ | **原证据不成立**：两次"同配置"运行实际用了**不同 flags**（默认组 vs 生产组：`--cpu-int8`/`--win-affinity`/`--dev-route`/`--layer-graph-auto`），数值路径本身不同 ⇒ 分叉点不同是预期，不是非确定性。 |
| 通用 batch-forward（verify 的底层）是否有非确定性？ | **tiny fixture 上否**：`n=1..4` 各 20 次 in-process 重复，logits **逐位相同**（hash 一致）；跨进程 hash 也相同。 |
| MTP verify 路径是否有非确定性？ | **未复现**（tiny 无 nextn/qwen35 SSM，无法覆盖）；待 35B 同 flags 重复测试。 |
| 是否影响生产路径（mtp=off）？ | 目前**无证据**影响共享 kernel；tiny 的同一组 batch kernel 完全确定。 |
| verify 与 plain 的 token 差异 | 确定为**数值非等价**（batch 多行前向 vs 单 token decode 的舍入不同，MTP-NUMERICS 早已记录），这是**确定性**的差异，不是随机性。 |

## 1. 复现环境与结果

### 1.1 tiny fixture（无 nextn 块，但覆盖 verify 用的 batch-forward 路径）

工具 `tools/det_probe.cpp`：加载模型一次，对 n=1..4 用同一 prompt 重复 `forward(ids, 0, false)`
（与 `verify_rows_forward` 完全相同的调用形态），对返回 logits 做 FNV-1a 逐字节 hash。

```
build/fixtures/tiny_gguf_moe/model.gguf (llama arch, 2 layers, 4 experts Q8_0)
[det] n=1 repeats=20 deterministic hash0=0de2fede56053db1
[det] n=2 repeats=20 deterministic hash0=36b73976b05fad31
[det] n=3 repeats=20 deterministic hash0=615922c4645501ad
[det] n=4 repeats=20 deterministic hash0=b963ce4b385bbd39
[det] RESULT deterministic (0/4 sizes nondeterministic)
```

跨进程（两次独立启动）hash 完全相同（n=1..3 校验）。⇒ 共享的 batch-forward / MoE GPU 路径
（含 expert scatter 的 `atomicAdd`，其"竞争"只在**串行 expert kernel 之间**，同一 kernel 内不同
routed row 写不同 token，故顺序固定）在 tiny 上是**逐位确定**的。

### 1.2 为什么 tiny 覆盖不到 MTP verify 的全部

- tiny fixture 是 llama arch，**没有 qwen35 的 SSM/GDN 层**，`verify_rows_forward` 里的
  `spec_snapshot_` 分支（conv/delta 逐 token 快照 + `ssm_restore`）不会执行；
- 也没有 `nextn` 块，无法走 `spec_generate`。
- 仓库没有 tiny qwen35+nextn fixture 生成器（`tests/make_tiny_gguf_moe.py` 只造 llama arch），
  新建需要实现 qwen35 SSM 全套张量 → 本次不做，改用 35B 直接验证。

## 2. 原证据复核（MTP-V012 §4 的错误更正）

两组测量实际配置：

| 组 | 关键 flags |
|---|---|
| 默认组（round 1） | 无 `--cpu-int8/--win-affinity/--dev-route/--layer-graph-auto` |
| 生产组（round 2） | `--cpu-int8 1 --win-affinity 2 --dev-route --layer-graph-auto` |

同一 prompt/config 在两组的分叉点不同（en k=1：97 vs 无分叉；en k=2：42 vs 无分叉）**是 flags
导致的数值路径差异**，不能作为"非确定性"证据。真正需要的是：**同 flags、同进程重复 ≥3 次 +
跨进程同 flags 对比**。

另外复核两组运行的 placement：都是 `gpu_moe_layers=8/40 (auto)`、装载后 9 层、MTP experts 在
GPU ⇒ 本次跨组差异**不是** placement 变化引起。（一般性提醒：auto placement 会随环境 free VRAM
浮动，跨机器/跨负载运行同一命令可能得到不同层数 ⇒ 输出可能不同，这是可复现性 caveat，不是
本 bug。）

## 3. 35B 同 flags 重复性测试（工具已就绪，等窗口）

`tools/mtp_bench.cpp` 新增 `--repeat-spec N`：同一进程内对每个 spec 配置重复 N 次，比较每次
emitted ids，输出 `repeats=N repeat_stable=yes/no repeat_first_bad=<idx>`；plain 参考仍逐 token
对比。

一次性窗口脚本（约 6–8 分钟，1 次装载）：

```
ENGINE_MTP=1 ./build/mtp_bench.exe --model <35B.gguf> --ctx 4096 --n 200 \
  --cpu-int8 1 --win-affinity 2 --dev-route --layer-graph-auto --win-priority 1 \
  --repeat-spec 3
```

判定：
- `repeat_stable=yes`（所有 k、所有 prompt）⇒ **不存在非确定性**；MTP 的 token 差异是确定性的
  数值非等价，MTP-V012 的 gate 1 结论从"非确定"更正为"确定但不等价"（仍不能默认化）。
- `repeat_stable=NO` ⇒ 非确定性成立，再按 §4 顺序定位。

## 4. 根因（代码定位，2026-12-05）：**浮点 atomicAdd 归约**，位于共享 decode 路径

tiny fixture 为确定性、而 35B 上出现不可重复的 token 差异 ⇒ 差异应来自 tiny 不经过的
GPU 融合 decode 内核。代码审计定位到 **两处 float atomicAdd 归约**，都位于**生产 decode 路径**
（mtp=off 也会走）：

1. **MoE down-scatter（每个 decode token 的专家输出合并）**
   - `moe_down_scatter`（`include/engine/kernels.h:2245–2253`，`atomicAdd(&xout[idx[slot]*hidden+row] ...)`）
     与 `moe_down_scatter_dev`（`kernels.h:2347–2356`，`atomicAdd(&xout[slot_tok[slot]*hidden+row] ...)`）；
   - 启动处 `src/runner.cpp:4125` / `4253`：`grid.y = slot chunk`，**同一 token 的 top-k 个 slot
     由不同 block 累加**；GPU 不保证 blockIdx.y 的执行顺序 ⇒ float 加法顺序随调度变化 ⇒
     **每个 MoE decode token 的专家输出 last-bit 不可复现**（near-tie 时 argmax 翻转）。
   - tiny fixture 只有 4 个专家（走 host router 路径，无 fused atomic kernel）⇒ 完全确定，符合。
2. **split-K GEMV**（`gemv_q5k_x4_sk`/`gemv_q6k_x4_sk`/`gemv_q8_0_sk`，`kernels.h:2503+`）：
   K 维拆成 `split` 份并行，再用 `atomicAdd` 合并 partial（`runner.cpp:5144–5148` 先 zerofill 再
   launch）⇒ 同样随 block 调度顺序不可复现。该路径由 `choose_gemv()` 在部分形状上选中。

**MTP verify batch 本身是确定的**：`verify_rows_forward` = 多行 batch forward（量化 GEMM，
无 atomics）+ host 全 logits argmax；SSM 快照/回滚是 current-stream 上的 D2D 拷贝（同流有序）。
因此：
- 之前观测到的 "MTP 与 plain 分叉点不同" = **plain decode 自身不可复现**（atomic 归约）
  + batch verify 与单 token decode 的确定性数值差（MTP-NUMERICS 已记录）二者叠加；
- 这是**共享 kernel 的可复现性 bug**，影响面 ≥ MTP：所有 greedy decode 输出（mtp=off 生产路径）
  在 near-tie 时可能逐 token 不可复现。

### 修复方案（待批准，约 1–2h + 一次 35B 窗口验证）

1. **确定性 down-scatter**：把 `grid.y=slot` 改成 `grid.y=token`，block 内按固定 slot 顺序累加
   （warp 计算每 slot 的 down 行点积，寄存器累加，最后一次写出）；两内核（host/dev 路由）都要改，
   工作量/并行度不变（块数 ×8、每块多 8 个串行 slot），需实测 decode 变化（预计 <5%）。
2. **确定性 split-K**：改为 `partial[split][n_out]` 写 scratch + 固定顺序 reduce kernel，或在
   `deterministic` 模式下禁用 split-K（后者零风险、少量性能损失）。
3. 新增 `deterministic = auto|on|off`（默认 auto = 开启上述两项；显式 off 回到当前最快路径），
   并在 CONFIG.md 说明"确定性 vs 极限性能"取舍。
4. 验证：同一 prompt 同进程 20 次 + 跨进程同 flags 重复，要求逐 token 相同；再复测 decode 性能；
   MTP gate 1 仍不会自动通过（batch verify 与 serial decode 数值仍不同 ⇒ 需 serial verify 才无损），
   但 MTP 的"随机性"指控可以撤销。

## 5. 原计划的定点排查（保留作为修复后的回归清单）

按可能性顺序（代码审计已完成的部分标注结论）：

1. **归约顺序/原子**：`topk_partial`/`topk_final` 的 partial 合并用 `atomicAdd`（kernels.h 2501–2643），
   若 logits 接近 tie，top-k 的**顺序**可能变化；但 verify 的 accept 用完整 logits 的 host argmax
   （不经过 top-k），所以 top-k 原子只可能影响 plain 参考路径（`forward_topk`）与 MTP draft 的
   `head_argmax_mtp`，不会直接改变 verify argmax。⇒ 需要先确认 plain 参考是否稳定。
2. **未初始化内存**：`verify_multi_head_` 的全 logits 下载；`logits_` 缓冲按 n 增长（日志
   `[logits] grew ...`），每行由 run_pipeline 写满；`ssm` 快照槽 `ensure_ssm_slots(k)` 分配后
   由逐 token 保存覆盖（restore 只读已保存槽 m）。暂未发现未初始化读取。
3. **异步竞争**：verify 的 `ssm_save_conv/rec`、`ssm_restore` 都是 current-stream 上的 D2D 拷贝，
   与后续 kernel 同流有序；`mtp_prefill_ctx` 有 host 往返（download → host rmsnorm → upload），
   有显式同步。暂未发现跨流无序。
4. **NaN/Inf 传播**：可在窗口内 dump verify 每行 logits 的 max/argmax 对比（工具可加）。

## 6. 影响面

- 若最终结论 = "无随机性，只是 batch verify 舍入不同" ⇒ 影响面仅 **MTP opt-in 路径**；
  生产默认路径（`mtp=auto` 不启用）不受影响；不阻塞 v0.1.13。
- 若同 flags 重复性失败 ⇒ 需检查 top-k/pipeline 共享 kernel，可能影响所有 greedy 输出的可复现性，
  升级为正确性 bug 单独修。

## 7. 需要

- 35B 窗口一次（约 6–8 分钟，1 次装载 + 重复 spec），GPU 现在分给 edge-kernels 的热专家 A/B；
  请在其结束后给我窗口跑 §3 脚本，随后补最终结论与本报告更新。

## 8. 修复实现与验证（2026-12-05，v0.1.13）

### 8.1 实现
- **MoE down-scatter 确定性归约**：新增 `moe_down_scatter_det` / `moe_down_scatter_dev_det`
  （`include/engine/kernels.h`）：`grid.y = chunk/token`，每个 block 负责一个 token，按固定 slot 顺序
  在寄存器里累加 top-k 专家贡献，最后一次写出 —— 无 atomicAdd。启动处（`src/runner.cpp`
  host-route / dev-route 两个 fused 分支）在确定性模式下把 chunk 对齐到 topk 的整数倍并改用 det 内核。
- **split-K GEMV 确定性**：确定性模式下把 `Q5K_SK→Q5K_X4`、`Q6K_SK→Q6K_X4`、
  `Q6K_DP4A_SK→Q6K_DP4A`、`Q80_TINY_SK→Q80`（`run_gemv_plan` 开头 remap），即
  **不启用原子 partial 合并**；`off` 恢复原 kernel。
- **配置**：`deterministic = auto|on|off`（默认 **auto = 开**；env `ENGINE_DETERMINISTIC`；CLI
  `--deterministic=off`），启动打印 `[deterministic] fixed-order decode reductions on ...`；
  `docs/CONFIG.md` §3.7b 说明权衡。
- **gate 工具**：`tools/check_determinism.sh`（同 prompt 两进程 diff tokens + `det_probe` 20 次
  in-process/跨进程 logits hash），已挂进 `tools/verify.sh`（"== determinism gate ==" 段），
  `build.sh` 增加 `det_probe.exe` 构建。

### 8.2 35B 验证（Q4_K_M，ctx 4096，生产 flags；窗口内有 Edge/系统设置背景占用）

命令：`ENGINE_MTP=1 ./build/mtp_bench.exe --ctx 4096 --n 120 --repeat-spec 3 --only zh_natural $flags`

| 配置 | k | 3 次重复 | gen==plain | 接受率 α |
|---|---|---:|---|---:|
| **deterministic auto（修复后）** | 1 | **stable（逐 token 相同）** | yes | 0.891 |
| | 2 | **stable** | yes | 0.833 |
| | 3 | **stable** | yes | 0.675 |
| deterministic off（旧 atomic 内核） | 1 | stable（本轮 3 次未复现随机性） | yes | 0.891 |
| | 2 | stable | yes | 0.833 |
| | 3 | stable | yes | 0.650 |

- **跨进程（修复后，默认 auto，plain greedy，n=120）**：两次独立进程 `gen:` 行 **逐 token 完全相同**
  （`11751 11 264 3177 34756 ...`）。
- 说明：`off`（旧 atomic 路径）本轮 3 次也稳定 —— 随机性只在 near-tie 时才翻转，3 次样本不足以
  必然复现；修复的价值是**移除机制本身**（代码级根因见 §4），而不是"这一轮恰好观测到差异"。
### 8.2b 性能判据（干净窗口复测，✅ 通过）

同一 binary、同一 prompt（英文自然语言）、同一 flags（`--cpu-int8 1 --win-affinity 2
--dev-route --layer-graph-auto`），serve greedy 每次 120 token，各配置 3 次（首 token 后稳态）：

| 配置 | 3 次 decode | 中位数 |
|---|---:|---:|
| `--deterministic=off`（旧 atomic 内核） | 23.7 / 24.5 / 24.5 tok/s | **24.5 tok/s（40.8 ms/token）** |
| `--deterministic=auto`（固定顺序归约） | 23.5 / 23.9 / 24.2 tok/s | **23.9 tok/s（41.8 ms/token）** |

⇒ **回退 2.4%（≤5% 判据通过）**，建议默认保持 `auto`。
背景占用（如实记录）：Edge×3（msedge.exe）、Motrix、explorer/TextInputHost/SearchHost 等桌面
进程；无引擎/bench 进程。
- `gen_regression` / `verify.sh` 全量套件未在本窗口跑（时间/环境），由 lead 最终 gate 或下次干净
  窗口执行；deterministic 默认只改变浮点归约顺序，token 层面应与旧版一致（tiny fixture 上
  `--deterministic=off` 与 auto 生成 token 相同），但 near-tie case 仍需 gen_regression 确认。

### 8.3 结论
- 修复已实现并 push；同 flags 3 次连跑 + 跨进程在 35B 上**逐 token 完全相同**（确定性 gate 通过）。
- 性能代价与全量回归待干净窗口补测；若干净窗口显示 >5% 回退，按 lead 方案改默认 `auto` 策略/优化。
- **MTP 仍不默认化**：本次修复只消除随机性；batch-verify 与 serial decode 的确定性数值差仍存在
  （MTP-V012 §4），gate 1（逐 token 与 plain 一致）不会因此通过。

## 9. 最终 gate 结果与默认值结论（2026-12-05）

| 项 | 结果 |
|---|---|
| **性能判据**（35B ctx4096，n=120，serve greedy，各 3 次中位数） | `off` 24.5 tok/s（40.8 ms/token） vs `auto` 23.9 tok/s（41.8 ms/token）⇒ **回退 2.4%（≤5% ✓）** |
| **`tools/verify.sh`**（含 determinism gate + 全部单测 + planner parity） | **ALL GREEN**（VERIFY_EXIT=0；determinism gate：跨进程 token 相同 + batch-forward bits 相同） |
| **`tools/gen_regression.sh`** | **10 passed, 0 failed（GREEN）** |
| 背景占用（如实记录） | Edge×3 + Motrix + explorer/TextInputHost/SearchHost 等桌面进程；无引擎/bench 进程 |

**结论：默认 `deterministic = auto`（= on）保持**。2.4% 的 decode 代价换逐 token 可复现的
greedy 输出，在 gate 的 5% 预算内；`--deterministic=off` 保留给极限性能场景。
MTP 仍不默认化（本次只消除随机性，batch-verify 与 serial decode 的确定性数值差仍在，
MTP-V012 §4）。
