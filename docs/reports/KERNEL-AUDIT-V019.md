# KERNEL-AUDIT-V019：量化 KV 注意力映射 + f32→f16 转换修复

日期：2026-12-04
范围：v0.1.9 源码外部审计中由 edge-kernels 负责的两条内核问题（#1 高、#5 中）。
交付：每项单独 commit + 测试；本报告记录**判定、现网命中分析、修法、验证数据**。

---

## #1【高】量化 KV 缓存注意力的 lane→量化块映射错误（潜在 GPU 越界读）

### 缺陷（属实）
`attn_tiled`（decode）、`attn_tiled_gqa`（GQA decode）、`attn_tiled_pre`（prefill）三个内核
对量化 KV（`kv_type=1` Q8_0 / `=2` Q4_0）用同一段 lane 映射：

```cpp
const int EL = D / 32;            // 每 lane 负责的 head_dim 元素数
const int e0 = lane * EL;         // 该 lane 的起始维
const int grp = 32 / EL;          // 每个量化块由几个 lane 覆盖
const int qblk = lane / grp;      // lane 所在量化块
const int qoff = (lane % grp) * EL;  // 块内偏移
```

Q8_0/Q4_0 的量化块是**每 32 维一块**。上面的映射只在 `32 % EL == 0` 时正确，
即 `D ∈ {32,64,128,256}`；其余 `D % 32 == 0` 的 head_dim 会截断：

| D | EL | grp=32/EL | 越界 lane | qblk 越界值（块号只到 EL-1） | 每块漏掉的维 |
|---|---|---|---|---|---|
| 96 | 3 | 10 | 30, 31 | 3（块 0..2） | 30,31 |
| 160 | 5 | 6 | 30, 31 | 5（块 0..4） | 30,31 |
| 192 | 6 | 5 | 30, 31 | 6（块 0..5） | 30,31 |
| 224 | 7 | 4 | 28..31 | 7（块 0..6） | 28..31 |

后果：越界 lane 读到行边界外的量化块（OOB read，读到相邻 KV 行/下一 head 的数据），
且每块最后 `32 - grp*EL` 维从不参与 dot / V 累加 ⇒ 输出错误。`~qk(0)` 兜底在 DTK 上
仅对 128 的倍数有效，见 `kv_quant_ok()`：`head_dim % 32 == 0 && head_dim <= 256` ⇒
**96/160/192/224 被放行**。

### 现网命中判定：**未命中（当前发布模型），但为真实潜在风险**
- Qwen3.5-9B / Qwythos-9B / Qwen3.6-35B-A3B：attention `key_length = 256` ⇒ D=256，
  EL=8，32%8==0 ⇒ 安全（且这三者默认 `kv_type=f32`）。
- DeepSeek-Coder-V2-Lite：MLA，`kv_quant_ok()` 对 `variant=="mla"` 直接返回 false，
  量化 KV 不可用 ⇒ 安全。
- qwen2.5-0.5b：head_dim=64，EL=2，32%2==0 ⇒ 安全。
- **gemma4 家族**：`tools/gemma4_ref.py` 读取 per-layer `attention.key_length` /
  `attention.key_length_swa`；外部审计指出其 sliding-window 层 head_dim=96
  （本机 `${MODEL_DIR}` 下当前没有 gemma4 checkpoint，无法本地复跑确认）。若用户对
  gemma4 开启 `--kv-type q8_0|q4_0`，D=96/160/192/224 的层会进入缺陷路径 ⇒
  **必须修**（本修复覆盖）。
- 另外 `head_topk`/`head_dim` 泛化后任何自定义模型都可能出现这些 head_dim。

### 修法（两条都做）
1. **正确映射**：保留 `32 % EL == 0` 的原始 fast path（D=32/64/128/256 的指令与
   数值路径完全不变），新增 `kv_fast` 分支之外的通用路径：每个 lane 的 EL 个元素
   逐个用 `kv_get(kv_type, row, e0 + e)` 解码。`kv_get` 是 `kv_write_q` 写入时使用的
   同一映射（`block = i>>5`, `elem = i&31`），因此编码/解码严格一致，且对任意
   `D % 32 == 0, D ≤ 256` 都正确。fast path 判定为 `(32 % EL) == 0`（编译期常量，
   无运行时开销）。
2. **dispatch 守卫**：`kv_quant_ok()` 的 shape 条件保持 `head_dim % 32 == 0 &&
   head_dim <= 256`（这是量化块本身的要求）。映射修好后该条件即充分；
   报告保留判定说明，不再额外禁止 96/160/192/224（否则通用性回退）。
   > 若后续想更保守，可在 `kv_quant_ok()` 加 nblk=EL 白名单；当前不需要，
   > 因为 `test_kv_quant_heads` 已覆盖全部 8 个 D（含 96/160/192/224）且对拍通过。

### 测试
新增 `tests/test_kv_quant_heads.cpp`（64 checks）：
- head_dim `{32,64,96,128,160,192,224,256}` × `kv_type {Q8_0,Q4_0}` × 4 条路径：
  `attn_tiled` decode (nsplit=1)、`attn_tiled` split-K+combine (nsplit=2)、
  `attn_tiled_gqa` decode (GQA rep=2)、`attn_tiled_pre` prefill；
- 参考值 = 同一内核喂 `kv_type=0` + **host 侧按 kv_get 规则反量化**的 f32 K/V；
- 要求 rel_l2 < 1e-5（实际全部 ~1e-7 量级）；旧映射会在 96/160/192/224 越界/漏维，
  该测试会显著失败。
- 结果：**KV QUANT HEADS: GREEN (64 checks)**。

---

## #5【中】f32→f16 转换把次正规数刷成 0（数值精度）

### 缺陷（属实）
`kernels.h` 的两处私有实现：
- `kF32ToHalf` 内核里的 `f32_to_f16_bits()`（约 1900 行）：
  `if (e <= 0) return (unsigned short)sign;` ⇒ 所有 half 次正规（|v| < 2^-14 ≈ 6.1e-5）
  一律变 0；正常数路径 `mant >> 13` 是**截断**而非 round-to-nearest。
- `kTransposeF16` 内核里的内联副本（约 1960 行）：同样问题。
两者与 `include/engine/fp16.h` 的单一源实现（host+device，`float_to_half_bits`，
round-to-nearest-even + 次正规支持）不一致。

### 现网命中判定：**命中路径，但可见影响小（精度级，非崩溃）**
- `k_f32tohalf_` 用于 **FP16 prefill 路径（默认启用）**：激活 `x_half_`、以及
  dequant 后的权重 slab → f16 tensor-core GEMM（`matmul` 的 `dq_*_f16` / `half_t`
  分支，默认 `prefill_f16_min_macs_` 以上触发）。所以 prefill 数值会受影响：
  - 次正规值（|v|<6.1e-5）旧实现=0，新实现=正确次正规 ⇒ 差异最大的一类；
  - 正常数值旧实现截断尾数（最多 1 ulp 向下），新实现 RN ⇒ 约一半的转换结果差 1 ulp。
- `transpose_f16` 仅 `--half-t`（默认 false）opt-in 路径使用；`dequant_q8_0_f16`
  是 prefill f16 权重 slab 的解码路径（默认启用）。
- 四个发布模型的 decode 不走 f32→f16（CPU GEMV / CUDA GEMV 均 f32），prefill 走；
  症状是 prefill 数值轻微偏移（更接近 fp32 参考），不会崩溃。

### 修法
- `include/engine/fp16.h` 的 `kDeviceSrc` 增加 **device 版 `float_to_half_bits`**
  （与 host 版逐位一致：RN-even、次正规、inf/NaN/overflow 处理），成为 device 侧
  唯一实现；
- `kernels.h`：删除 `kF32ToHalf` 里历史 `f32_to_f16_bits`，`f32_to_half` 直接调用
  `float_to_half_bits`；`dequant_q8_0_f16` 与 `transpose_f16` 同样改用共享实现，
  删除内联副本。

### 测试
扩展 `tests/test_fp16.cpp`（131099 checks PASS）：
- device `float_to_half_bits` vs host 参考：**1,000,000 个随机 32-bit pattern
  （覆盖全部 exponent 类、次正规、NaN/inf）+ 边界值（±0、±inf、NaN、half max 65504、
  2^-14/2^-24 边界、所有 1024 个 half 次正规中点及邻居）逐位相等**；
  并显式检查"次正规结果不再被刷成 0"；
- 生产内核 `f32_to_half`：65536 随机值逐位等于 host；
- `transpose_f16`：输出转换值（含大量次正规输入）与 host 逐位一致（多重集对比，与
  layout 无关）；
- 源码 wiring：`kF32ToHalf` 不再含 `f32_to_f16_bits`、`kQuantCommon` 中
  `float_to_half_bits` 恰好定义一次。

### prefill 数值影响（改前 vs 改后，实测）
同一 HEAD 构建两个二进制（旧 HEAD `cb431de` vs 本分支），9B Q5_K_M / Coder Q5_K_M：
- **greedy token 流**：9B 两个 prompt（"The" 10 token、capital-of-France 12 token）与
  Coder 1 token **逐 token 完全相同**（旧 vs 新）；
- **prefill 数值**：9B 5-token prompt 的 target 11751 logprob：旧 `-0.508` → 新 `-0.509`
  （Δ≈1e-3，来自次正规激活不再清零 + RN 替代截断）；prefill 时间 153.1 → 152.8 ms
  （无回退）。token 不变说明该量级不足以翻转贪心选择。

---

## 验证汇总
- `build.sh`：通过（新增 `test_kv_quant_heads`）。
- `tests/test_fp16.exe`：**PASS 131099 checks**。
- `tests/test_kv_quant_heads.exe`：**GREEN 64 checks**（含 96/160/192/224）。
- `tools/verify.sh`（独立 worktree `build/wt_kern_v019`，分支 `50c016d` 前身）：**ALL GREEN**
  （全部 test_*、IR/M2、planner parity 24/24）。
- `tools/smoke_models.sh`：4/4 官方 token 正确；`tools/gen_regression.sh`：**10/10 GREEN**
  （9B ×5、35B ×3、Coder、0.5B）。
- 9B/Coder 旧-新二进制 A/B（见上节）：greedy token 全同，prefill logprob Δ≈1e-3。
- 注：验证期间 worktree 被其他 agent 误删注册（分支内容无损），已用新目录
  `build/wt_kern_v019` 重新登记并重跑 build + 两个新测试，结果一致。

## 提交
- `#1` commit：`fix(kernels): correct quantized-KV lane→block mapping for non-32-aligned head_dim`
- `#5` commit：`fix(kernels): f32→f16 conversion uses the single-source RN-even implementation`
- 本报告 commit：`docs: KERNEL-AUDIT-V019 report`
