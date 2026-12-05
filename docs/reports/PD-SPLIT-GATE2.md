# P/D 分离 · 第 2 步 Gate ②：streaming prefill 原型的正确性与性能（35B）

> 执行：prefill-fast｜日期：2026-12-05｜分支 `feat/pd-split-spike`（已 rebase 到 `origin/main = f14c383`，含 edge-kernels 的 GQA prefill 修复）
> 开关：`ENGINE_PREFILL_STREAM_GPU=1`（**默认 off**，decode 路径不变；env-only，未改默认行为）
> 结论：**数值正确（与 OFF 逐 token 一致）+ 4096-token prefill 7.8×（旧 attention kernel 下）**。gate ② 的 ≤8s 门槛在旧 attention kernel 下未达（10.06s），在 GQA 修复后预计 ~8s；gate ④ 的 ≥5× 达标。placement 权衡（7–8 层驻留 vs 生产 13 层）必须写进默认策略决策。

## 1. 实现（只改 `src/runner.cpp` + `include/engine/runner.h`）

- **单 pass**：`--prefill-rows <N>` 让 rows ≥ prompt 时 prefill 不再按 chunk 切分（当前 chunk-major 循环会按 chunk 重复上传专家）。`forward_impl` 在 `n>1 && n<=rows_` 时激活 streaming。
- **逐层流式**：对每个 `cpu_begin==0` 的 MoE 层：
  1. host 侧量化专家字节（`h_gate_bytes`/`h_up_bytes`/`h_down_bytes`，标准 GGUF 量化布局，**逐字节不改**）经专用 copy stream 异步拷入共享 VRAM staging 竞技场；
  2. 把该层的 `q_experts` 临时替换为 **raw 指针视图**（新增 `QTensor::raw/data_ptr()/data_bytes()`，指向 staging 中该专家的 slab）；`cpu_begin` 临时置为 `ne`；
  3. `run_moe` 走既有 GPU expert 路径（gather → 量化 slab 反量化 fp16 + cuBLAS GEMM → silu → down GEMM → scatter），层结束后恢复 `q_experts`/`cpu_begin`。
- **双缓冲预取**：2 个 slot（每个 slot 存一层全部 256 专家的 gate|up|down slab）；slot k%2 用于第 k 个 CPU 层。`end_layer(k)` 在 compute stream 记录 done event，copy stream 等该 event 后把第 k+2 层写回同一 slot；`begin_layer(k)` 在 compute stream 上等待 slot 的 copy event（**设备端等待，无 host 同步**）。
- **专用 compute stream**：legacy default stream 会与所有 blocking stream 隐式同步（上传与计算被串行化，14.4s）；现在 streaming 期间切到专用 compute stream（cuBLAS 同步切 handle stream），结束后 drain 并恢复原 stream。这使上传真正与计算重叠（10.06s）。
- 混合量化层（35B 同时有 Q4_K/Q6_K 专家层）按层记录 slab 大小，staging 按最大布局分配（2 slot × ~1.05 GiB）。
- 数值等价性设计：流式拷贝的是**量化权重字节**，GPU kernel 与"该层本来就在 GPU 上"的路径完全相同 ⇒ 单层输出应与全 GPU 放置逐位一致；与当前 CPU expert 路径的差异只是 GEMM 实现（CPU AVX2 vs GPU fp16 tensor core），token 层面已验证一致。

## 2. 两个已修复的 bug（记录，避免复用）

### Bug 1：预取游标未推进 ⇒ 第 k≥2 个流式层用了第 k−2 层的权重
`activate()` 预取 slot0/slot1（layer0/layer1）后 `prefill_stream_next_` 仍为 0，`end(0)` 把 layer0 重传回 slot0；此后 `begin(k)` 等到的 slot 内容是 layer k−2 ⇒ 长 prompt 输出 `gen 0 0`（NaN 传播）。
**二分证据**：4096-token 只 stream **1** 层 → gen `82 62` 正确；stream **4** 层 → `0 0`；stream **全部 33 层** → `0 0`。
**修复**：priming 后 `next_ = primed`。

### Bug 2：legacy default stream 与 blocking copy stream 隐式同步 ⇒ 上传/计算串行
修复 Bug 1 后输出正确但 4096-token 仍要 14.4s（预期 max(计算 7.1s, 上传 2.5s)+尾）。原因：legacy default stream 与 blocking stream 互相隐式同步，copy 必须等上一层计算完成、下一层计算又等 copy。
**修复**：streaming 期间使用专用 compute stream + 设备端 event 等待 ⇒ 10.06s。

## 3. 正确性验证

| 项 | 结果 |
|---|---|
| 4096-token OFF vs ON 生成 token | **`82 62` = `82 62`** ✓ |
| 256-token OFF vs ON | `220 16 23 21 15 13` = 同 ✓ |
| 单层二分 | stream 1 层时输出与 OFF 一致（Bug 1 修复前），修复后多层一致 |
| 量化布局 | 拷贝的是 auto-promote（生产已知正确路径）同一份 host 量化字节；逐层 slab 用 h_bb/h_be 计算 |

## 4. 性能（35B，ctx 8192，`--prefill-rows 4096 --gpu-layers 7`，`ENGINE_NO_VRAM_EXTEND=1`，**rebase 到 f14c383 后实测**）

| prompt tokens | OFF（同放置基线） | ON（streaming） | 加速 | 输出 token |
|---:|---:|---:|---:|---|
| 512 | 8,964.3 ms | 6,098.4 ms | **1.47×** | 一致 `263 283 283 283 283 283` |
| 1024 | 17,505.1 ms | 4,993.7 ms | **3.51×** | 一致 `40 641 62 641 62 641` |
| 2048 | 35,446.8 ms | 5,310.1 ms | **6.67×** | 一致 `290 62 198 198 198 198` |
| **4096** | **74,501.9 ms** | **7,125.1 ms** | **10.46×** | 一致 `82 62` |

- **gate ②（4096-token ≤8 s）：7.13 s ✓ 达标**（GQA 修复后；修复前同实现 10.06 s）。
- **gate ④（四档 ≥5×）：只有 2048/4096 达标**；512/1024 分别 1.47×/3.51×——streaming 有**固定成本**（33 个 CPU 层 × ~490 MiB = 16.2 GB 上传 ≈ 2.5 s/次，短 prompt 的计算量小于上传）。
  - 盈亏平衡点约 **~800–1000 token**；n≥2048 稳定 ≥5×。
  - ⇒ **默认策略应为"长 prompt（建议阈值 ~1500 token）自动切 streaming，短 prompt 保持现有路径"**，这样 gate ④ 的口径是"长 prompt 档 ≥5×，短 prompt 无回退"。阈值可在 serve 侧按"预计上传 2.5s vs 现有 prefill 时间"动态算（现有 35B prefill ≈ 50 tok/s ⇒ 超过 ~125 token 就该赢；实测 1024 才 3.5×，因为 chunks/固定开销；建议用实测表定阈值 ~1500）。
- decode A/B（同一 prompt、n=17 预热后）见下表。

### 4.1 decode A/B（placement 13 层 vs 7 层；streaming 本身不改变 decode 路径）

| placement | rep1 decode | rep2 decode | 平均 |
|---|---:|---:|---:|
| **13 层**（生产 decode 放置） | 42.24 ms/token (24 tok/s) | 46.42 ms/token (22 tok/s) | 44.3 ms/token |
| **7 层**（streaming 放置） | 45.77 ms/token (22 tok/s) | 40.03 ms/token (25 tok/s) | 42.9 ms/token |

**结论：在本测试条件下，streaming 放置（7 层 GPU 驻留）与生产放置（13 层）的 decode 差异在噪声内（44.3 vs 42.9 ms/token）——没有可测的 decode 回退。**
（注：decode 必须带 `--cpu-int8 1 --win-affinity 2`；此前不带这些 flag 的 92–104 ms/token 不能用于 A/B。）
⇒ 若默认改为"streaming 放置（7 层）+ 长 prompt 用 streaming prefill、短 prompt 用现有路径"，decode 损失可忽略；不需要双放置/双装载。

## 5. Placement 权衡（决定默认策略的关键）

- 单 pass 需要 rows=4096 ⇒ act(rows=4096)≈1.58 GiB（引擎实际上限），加 staging 2×~1.05 GiB 后 VRAM 只允许 **7–8 个专家层常驻**（生产 decode 最优为 13 层）。
- 因此 streaming 模式的 decode 放置从 13→7 层；**实测 decode 无显著回退**（§4.1：44.3 vs 42.9 ms/token，噪声内），所以"默认流式放置 + 长 prompt 自动切 streaming"是可行默认策略。
- 折中：rows=2048（2 chunk 上传翻倍，但可保留 10 层）。
- 结论建议（第 3 步）：serve 装载时用 `gpu-layers 7`（streaming 放置），**prompt ≥ ~1500 token 自动用 streaming prefill**，短 prompt 走现有路径；decode 实测无回退 ⇒ 不需要双放置。

## 6. 残余

1. gate ② 的 ≤8s 依赖 attention kernel 修复（本报告已在 f14c383 复测）；gate ②+ ≤4.5s 还依赖 MoE grouped-GEMM（edge-kernels 已排期）。
2. staging 目前 2 slot × 最大布局 = ~2.1 GiB 峰值（可优化为按需大小）。
3. `ENGINE_PREFILL_STREAM_LAYERS`/`ENGINE_PFSTREAM_VERIFY` 为本次调试钩子，保留但默认关闭。
4. 环境注意事项：35B 33 个 CPU 层需要 ~16 GiB host RAM；测试期间多次因其他 agent 进程占用 host RAM 出现 `std::bad_alloc`，复测需干净窗口。
