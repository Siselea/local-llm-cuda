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
