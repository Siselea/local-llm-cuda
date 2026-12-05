# P/D 分离 · 第 2 步 Gate ② 进展（streaming prefill 原型，WIP）

> 执行：prefill-fast｜日期：2026-12-05｜分支 `feat/pd-split-spike`
> 状态：**原型已实现并跑出首轮性能数据（4096-token 8.5×）；长 prompt 输出 token 数值 bug 定位中；环境 host RAM 争用导致复测间歇失败。**

## 1. 实现（`ENGINE_PREFILL_STREAM_GPU=1`，默认 off，decode 不动）

- 单 pass：`--prefill-rows <N>` 使 rows ≥ prompt，prefill 不再按 chunk 切分；`forward_impl` 在 n>1 且未超过 rows 时激活 streaming。
- 每个 CPU 驻留 MoE 层：把该层 host 侧的量化专家字节（gate|up|down 三个 slab，逐字节不变）用**专用 copy stream** 异步拷入共享 VRAM staging 竞技场（双缓冲，两 slot，每 slot 为该层全部 256 专家的 slab），随后把该层的 `q_experts` 临时替换为指向 staging 的 **raw 指针视图**、`cpu_begin` 临时置为 ne，复用现有 GPU expert 内核（gather → 量化 fp16 反量化 GEMM → silu → down GEMM → scatter）；层结束恢复原状态。
- 预取：slot k%2 用于第 k 个 CPU 层；`end(k)` 在主流记录 compute-done event，copy stream 等该 event 后再把第 k+2 层写回同一 slot，形成两级流水。
- 为支持 raw 指针：`QTensor` 增加 `raw`/`data_ptr()`/`data_bytes()`，`matmul`/GEMV 的 slab 取址全部走该接口（4 处）；非 streaming 路径行为不变。
- 混合量化层（35B 的 Q4_K/Q6_K 层）按层记录 per-expert slab 大小，staging 按最大布局分配。

## 2. 首轮实测（35B，ctx 8192，`--gpu-layers 7`/`--prefill-rows 4096`，`ENGINE_NO_VRAM_EXTEND=1`）

| 项 | 实测 |
|---|---|
| 4096-token prefill：OFF（同放置基线） | **78.5 s** |
| 4096-token prefill：ON（streaming） | **9.22 s** ⇒ **8.5×** |
| 4096-token（rows 被限 2048 → 2 chunk）ENV ON | 11.54 s（vs 68.1 s 基线 = 5.9×，上传双倍） |
| 上传/计算重叠 | 每层 begin 的 copy-event 等待 **0.00–0.01 ms** ⇒ 上传完全被上一层计算掩盖 ✓ |
| staging | 30–33 层 × ~465–498 MiB，双 slot ≈ 1.0–1.1 GiB VRAM |
| 读数确认 | `[ctx] activation buffers sized for 4096 rows`、`[pfstream] active: 33 CPU MoE layers` |

## 3. 已知问题（定位中）

1. **长 prompt 输出 token 错误**：4096-token OFF `gen: 82 62`，ON `gen: 0 0`（NaN/argmax-0 特征），说明 streaming 路径数值或内存有 bug（吞吐已达标但结果不可信）。短 prompt（16 token）此前的 OFF/ON token 完全一致，但当时 streaming 因布局检查被禁用，不能算验证。
2. **host RAM 争用**：33 个 CPU 层需要 ~16 GiB host 侧量化专家字节；35B 装载时多次 `std::bad_alloc`（其他 agent 的 engine/bench 进程占用 host RAM），导致 256/512/1024 档复测间歇失败。需要在干净窗口重跑。
3. **放置权衡（重要设计结论）**：单 pass 需要 rows=4096 ⇒ act(4096)≈1.6 GiB，加上 staging 1.1 GiB 后 VRAM 只允许 **~7–8 个**专家层常驻（生产的 13 层放不下），因此 streaming 模式下 decode 的 GPU 层数下降（decode 可能回退，需 A/B 量化）；备选是 2-chunk（rows 2048，11.5 s=5.9×）保留 10 层。

## 4. 下一步

1. 修数值 bug：在 16/64/256 token 档、`--gpu-layers 13`（host 需求 12.2 GiB）下与 OFF 逐 token 对照，定位是 staging 指针/事件还是 GPU expert 路径状态泄漏。
2. 干净窗口复测 512/1024/2048/4096 四档 + decode A/B。
3. 视需要与 edge-kernels 的 attention/GQA 修复合并复测（gate ②+）。

## 5. 复现

```bash
ENGINE_NO_VRAM_EXTEND=1 ENGINE_PREFILL_STREAM_GPU=1 ENGINE_PREFILL_STREAM_DBG=1 \
  ./build/engine.exe run <35B.gguf> --ids <4096 ids> --n 2 --ctx 8192 \
  --prefill-rows 4096 --gpu-layers 7 --dev-route --layer-graph-auto
```
