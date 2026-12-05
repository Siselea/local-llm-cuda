# F16 KV 实现报告（v0.1.13）

设计稿：`docs/reports/F16-KV-DESIGN.md`（已合入 main `8262b10`）。本文件记录实现进度与数据。

---

## 1. P1：kernels 层 f16 KV 支持（已完成，2026-12-05）

按 lead 分段要求，本阶段**只改 `include/engine/kernels.h` + 新增测试**，未碰
`runner.cpp`/`config.cpp`/`main.cpp`（`prefill-fast` 正在改这些文件）。

### 1.1 改动
| 项 | 内容 |
|---|---|
| `kKvQuantCommon` | `kv_block_bytes(3) = 64`（f16 无 block 头；block 仅用于让共享字节公式精确：row = nb*64 = D*2）；`kv_row_bytes(3,D)=nb*64`；`kv_get(3,row,i)` 直接读 `unsigned short`（硬件 `cvt.f32.f16`）；新增 `kv16_to_f32` / `kv16_load_el`（按 EL=8/4/2/1 用 16/8/4/2 B 对齐向量 load，避免逐元素 2B load） |
| `kv_write_f16` | 新增到 `kKvQuantCommon` 字符串（runner 侧只需注册 kernel 名，无需新增模块字符串）：grid `n_tokens*n_kv`、block 128，写 `unsigned short` 行、`f32_to_half_bits`（RN-even） |
| `attn_tiled` / `attn_tiled_gqa` / `attn_tiled_pre` | 各加 `kv_type==3` 分支（K dot 与 V 累加），其余数学（per-lane dot 顺序、online softmax、split-K/combine、f32 scratch）完全不变 |
| `kAttnCachedW`（legacy 短 ctx f32） | 不改；f16 视为 tiled-only（设计稿 §5） |
| 测试 | 新增 `tests/test_kv_f16.cpp`（`build.sh`/`verify.sh` 已接入） |

**runner 侧待改（等 prefill-fast 合并后）**：`kv_quant_ok`/`kv_tiled_ok`、`kv_layer_bytes`
（f16 走 quant 分支自动成立）、`kv_write_layer` 的 type3 分支、`run_attn` dispatch、
`--kv-type f16` 解析、`engine info.kv_per_token.f16`、planner/pyref parity、ctx_auto 文案；
以及 lead 拍板的 **WARN + 回退 f32**（`head_dim%32!=0 || head_dim>256`，日志含
`kv-type f16 unsupported for head_dim=N (v1 supports D%32==0 && D<=256); using f32`）与
**streaming prefill 组合拒绝**（`--kv-type f16` + `ENGINE_PREFILL_STREAM_GPU=1` ⇒
显式拒绝/WARN 回退 f32；不要在 v1 叠加两条未验证路径）。

### 1.2 测试结果
`tests/test_kv_f16.cpp`：**KV F16: GREEN (148 checks)**，覆盖
- D ∈ {32, 64, 128, 256} × GQA rep ∈ {1,2,4,8}（n_kv=2, n_head=2..16）× max_seq=16, tokens=8；
- decode `attn_tiled`（nsplit=1 与 nsplit=4 + `attn_combine`）；
- decode `attn_tiled_gqa`（rep≥2，nsplit=1/4）；
- prefill `attn_tiled_pre`（rpb=8）；
- `kv_write_f16` 输出与 host `fp16::float_to_half_bits` **逐位一致**；
- 每个组合：f16 vs f32 `rel_l2 < 1e-3` **且 per-(token,head) argmax 一致**（unit 级
  “token 一致”代理；模型级 token 对比在 P3 用 gen_regression 做）。

### 1.3 待做（后续阶段）
- **P2**：`attn_tiled_pre_gqa2x4` 的 f16 变体（35B M=4096 prefill attention 目标 ≤65ms；
  f32 实测 102ms）。实现方式：在已有 2x4 字符串内追加 `attn_tiled_pre_gqa2x4_h`（无需新
  NVRTC 模块字符串），runner 注册 + dispatch 在 P2 一并做。
- **P3**（需 GPU 窗口 + runner 改动）：9B ctx9100 decode A/B（`--kv-type f16` vs f32），
  记录 **decode tok/s 方向**（预期 f16 ≥ f32；若没有更快，诚实记录“f16 主要价值是 ctx ×2
  而非 decode speed”）、logits rel_l2、greedy token 翻转比例；**ctx 翻倍实测**
  （`engine info`/serve `[ctx] budget` 打印 f32 vs f16 max_ctx 对比）。
- **P4**：CONFIG.md/launcher 文案、`verify.sh`/五套 gate、最终数据写入本报告。

### 1.4 与 streaming prefill 的交互（lead 调整 3，P1 无 runner 改动故暂不生效）
v1 实现 runner 侧时必须：`kv_type==f16 && ENGINE_PREFILL_STREAM_GPU` ⇒ 显式拒绝或
WARN 回退 f32。理由：streaming 路径写 KV 的假设只在 f32 下验证过，两条新路径叠加会产生
难定位的数值/顺序 bug；等 P2/P3 后再放开并测。

### 1.5 v2 建议
- gemma4 的 96/160/192/224 head_dim：复用 v0.1.9 的通用 `kv_get` 映射（`kv16_load_el`
  的 else 分支已支持逐元素 load），代价是 decode 略慢；v1 按 lead 拍板 WARN 回退 f32。
- 若 cuBLAS grouped 未来可用不影响本特性；f16 KV 与 MoE grouped 正交。
- 可选：f16 KV 持久化 prefix cache 时，缓存头记录 `kv_type`（当前内存单槽无需改）。

---

## 2. 附带修复：main 上的 P0 测试崩溃（pd-split 引入，2026-12-05）

验证 P1 时发现 `verify.sh` 在多处（`test_kernel_bounds` 的 ne=300/384、`test_model`/
`test_decode` 等所有直接构造 `DenseRunner` 的测试）崩溃：`0xC0000005`，无任何输出。

**根因**（bisect：`08a4948` 构建的 `test_model` 正常，`90bcbbf`（pd-split merge）构建即崩）：
pd-split 在 `DenseRunner` 里新增了 **`cuda::Event prefill_stream_ev_[2]` / `done_ev_[2]`
直接成员**。C++ 成员在构造函数体之前构造，而 `cuda::init()` 在构造函数体内才调用 →
`Event::Event()` 里的 `g_driver.EventCreate` 是**空函数指针**，所有未先 `cuda::init()` 就构造
`DenseRunner` 的程序（全部 C++ 测试；engine/serve 在 main 里先 init 所以不受影响）启动即崩溃。

**修复**（`src/cuda.cpp`，本分支）：`cuda::Event` 改为**延迟创建**——`Event::Event()` 不再
调用驱动，第一次 `record_on/stream_wait/record/synchronize/elapsed_ms` 时才 `cuEventCreate`。
语义完全一致（事件仍按原顺序使用），且对“成员先于 `cuda::init()` 构造”的场景安全。
`test_model`/`test_decode` 等恢复 PASS；`verify.sh` 恢复 ALL GREEN。
（此项不涉及 `runner.cpp`；prefill-fast 若愿意也可把这两个成员改为 `std::unique_ptr<cuda::Event>`
在 `prefill_stream_activate()` 里创建，效果等价。）

---

## 3. P2：`attn_tiled_pre_gqa2x4` 的 f16 变体（kernels.h only）

**kernel**：`attn_tiled_pre_gqa2x4_h`（追加在 `kAttnTiledPreGqa2x4Q` NVRTC 字符串内，
该字符串已在 runner 模块列表中、且 `kKvQuantCommon` 在它之前编译，因此直接复用
`kv16_load_el`/`kv16_to_f32`）。与 f32 `attn_tiled_pre_gqa2x4` 相同的 2  warp/query row
× 4 行布局与完全相同的数学顺序；K/V 行从 f32 改成 f16（行 = D*2 字节，lane 的 8 维 =
一次 16 B 对齐 load + 8×硬件 cvt），K/V DRAM 流量减半。要求 D=256、rep=8（dispatch 保证）。

**测试** `tests/test_prefill_attn_gqa_f16.cpp`（build.sh/verify.sh 已接入；小 shape 合成）：
- f16 2x4 vs f32 2x4：`rel_l2 = 1.78–1.81e-04`（< 1e-3 门），decisive-row argmax 0 翻转
  （近 tie 行单独统计并说明）；
- f16 2x4 vs 通用 `attn_tiled_pre` f16：`rel_l2 = 3.9e-08 ~ 6.8e-08`（同数学顺序，几乎逐位一致）；
- **GREEN (9 checks)**。
- **35B 大 shape 计时（M=4096）需 ~150 MB GPU，等 lead 窗口恢复后跑**
  `./build/test_prefill_attn_gqa_f16.exe --big`（内置 f32 2x4 基线 + f16 2x4 计时 +
  ≤65 ms 门；预期 ~51–60 ms vs f32 102 ms）。
- 未改 `src/runner.cpp`：`kv_type==3` 时选 f16 变体的 dispatch 由 lead 在 runner 空出后统一接入。

---

## 4. P2 追查：f16 2x4 只有 1.03× 的原因（2026-12-05，lead 实测反馈）

lead 在 main 上 `--big` 实测：f32 2x4 = 52.69 ms、f16 2x4 = 50.92 ms（1.03×），远低于
"流量减半 ⇒ ~2×" 的预期。本轮的追查结论：

### 4.1 先验证"16B 向量 load"假设（被证伪）
编译出的 PTX 里 f16 kernel（`attn_tiled_pre_gqa2x4_h`）：
```
ld.global.nc.v4.u32  {r23,r24,r25,r26}, [%rd45]     ; K 行 16 B
ld.global.nc.v4.u32  {r38,r39,r40,r41}, [%rd46]     ; V 行 16 B
cvt.f32.f16 ×16（每个 key iteration，K/V 各 8）
fma.rn.f32=84, mul.f32=84, add.f32=32（与 f32 kernel 完全相同）
```
⇒ 16 B 对齐向量 load 真的形成了（每 lane 8 个 f16 = 一条 `LDG.128`），不是 8 次 2 B load。
**f16 的额外 ALU 只有 16 条 cvt/iteration**。

### 4.2 重新算 f32 基线：52.7 ms 不是 HBM 地板
M=4096 时 f32 K/V 有效流量 ≈ 34.4 GB，52.7 ms ⇒ **~653 GB/s 等效** —— 高于 HBM（3060 约
336 GB/s）。原因是 2x4 布局的 K/V 行在同一个 block 的 4 个 query 行之间、以及按 i 顺序的
相邻 block 之间被 **L2 命中**（K/V per position 8 KB，L2 3 MB 可覆盖一大段 j 窗口）。
⇒ 前提"f32 是带宽受限"不成立；两个 kernel 在这个 shape 下都是 **ALU/指令受限**，所以
减半 DRAM 流量并不会按比例提速。

### 4.3 中 shape 实测（M=2048, max_seq=2048, 约 80 MB，GPU 窗口外可跑）
| 变体 | ms | 相对 f32 |
|---|---|---|
| f32 2x4 rpb=4 | 14.04 | 1.00× |
| f16 2x4（kv16_load_el + 精确 expf） | 12.0–12.7 | 1.1–1.2× |
| f16 2x4（+ __expf） | 10.4 | 1.35× |
| **f16 2x4 half2-dot（新）** | **10.0** | **1.40×** |

half2-dot 变体 `attn_tiled_pre_gqa2x4_h2`：Q/K 保持 packed f16x2，8 维点积用 4 条
`fma.rn.f16x2`（inline PTX，NVRTC 无 cuda_fp16.h）+ 最后 f32 归约，替代 8 条 f32 FMA +
8 条 cvt；V 仍用 cvt+f32 累加（softmax 长累加若用 f16 精度不够）。正确性：vs f32
`rel_l2 = 1.8e-4`（不变），vs 通用 f16 `6–9e-8`，GREEN 12 checks。
最佳 rpb：f16 变体 **rpb=1/2**（block 64/128 线程，更多 block/SM）明显好于 rpb=4/8。

### 4.4 35B 大 shape 实测（lead 在 main 上 `--big`，2026-12-05）——中 shape 的 1.40× **没有迁移**
```
M=4096, max_seq=4096, D=256, 16/2 heads
f32 2x4          = 54.12 ms
f16 2x4          = 48.60 ms  (1.11x)
f16 2x4 half2-dot= 48.56 ms  (1.11x)   <- 与普通 f16 无差别
13 checks GREEN
```
**修正前面的外推结论（我之前按 M=2048 的 1.35–1.40× 外推写成了 ~38 ms，是错的）**：
大 shape 上 half2 与普通 f16 只差 0.04 ms，中 shape 的 1.40× 不迁移。合理推测：M=4096 时
每个 block 的 key 循环更长、K/V 行经 L2 复用更充分，瓶颈从"dot 指令"转到 softmax/归约/
写回等非 dot 部分；half2 只优化了 dot，故无差。

### 4.5 最终结论（f16 KV 的价值定位）
- **f16 KV 对 35B prefill attention 的真实收益 ≈ 1.11×**（54.12 → 48.60 ms；half2 无额外
  收益，代码上保留但**不接入 dispatch**，用普通 f16 版即可，少一条路径）。
- gate ≤65 ms 达标 ✓；但 **2× 在 SIMT 框架内不可达**：每个 key iteration 的 ALU（4 行×
  8 维 dot + acc = 64 FMA + softmax + 5 步 warp 归约）占主导，f16 只省 load 字节和部分
  cvt。真正的 2× 需要 **tensor-core flash-attention（`mma.sync` f16 QK^T + PV +
  shared-memory 分块）**，列为 v2 候选（本轮不做）。
- **f16 KV 的主价值 = ctx×2（显存减半）+ decode KV 带宽减半**；prefill attention 只是
  附带小收益（1.11×）。

---

## 5. P3：runner 侧接入（kv_type=3 全链路，已完成，2026-12-05）

### 5.1 改动
| 文件 | 内容 |
|---|---|
| `include/engine/runner.h` | 注册 `kv_write_f16` / `attn_tiled_pre_gqa2x4_h` 句柄 |
| `src/runner.cpp` | `kv_bb_of(3)=64`（现有 `kv_layer_bytes`/alloc 公式自动得 f32 的一半）；`kv_write_layer` type3 → `kv_write_f16`；prefill dispatch：`kv_type==3 && D==256 && gqa_rep==8` → `attn_tiled_pre_gqa2x4_h`（普通 f16 版，不用 half2）；decode 走 P1 已有的 `attn_tiled`/`attn_tiled_gqa` f16 分支；**形状不支持 ⇒ WARN + 回退 f32**（`kv-type f16 unsupported for head_dim=N (v1 supports D%32==0 && D<=256); using f32`）；**streaming prefill + f16 ⇒ WARN + 回退 f32**（v1 不叠加两条新路径）；ctx_budget 的 kv_type 列表/名称加 f16 |
| `src/config.cpp` | `kv_type` 帮助文本加 f16 |
| `src/main.cpp` | `--kv-type f16` 解析、`engine info.kv_per_token.f16`、plan CLI 接受 f16 |
| `src/planner.cpp` / `pyref/placement.py` / `pyref/cli.py` | `kv_bytes_per_token(3)` = 每 32 值 64 B（f16 无块头）；kv_name；CLI 接受 f16 |
| `tools/planner_parity.py` | `--full` 矩阵加入 f16 |
| `docs/CONFIG.md` | kv_type 行补 f16（9B 每 token：f32 64 KiB / f16 32 KiB / q8_0 17 KiB / q4_0 9 KiB）|

### 5.2 已实测（CPU/小 shape，GPU 窗口外）
- **planner parity `--full`：PASS 256/256**（6 模型中 4 个可用 × ctx{2048,8192,32768,131072}
  × vram{4,8,12,24} × kv{f32,q8_0,q4_0,f16}），C++/pyref 22 字段全一致。
- **ctx 翻倍（9B）**：`engine plan` f32 = 65,536 B/token → f16 = 32,768 B/token（**精确一半**）；
  suggested max_ctx **69,361 → 138,723（2.00×）**；ctx 8192 的 KV cache **512 → 256 MiB**。
- **35B**：f32 40,960 B/token → f16 20,480 B/token（half）；suggested ctx 206,075 → 262,144
  （受模型训练 ctx 上限 262,144 截断，KV 占用 7.86 → 5.00 GiB）。
- **WARN+回退**：tiny fixture（head_dim=16）`ENGINE_KV_TYPE=f16` 打印
  `[kv] kv-type f16 unsupported for head_dim=16 (v1 supports D%32==0 && D<=256); using f32`，
  之后 `[ctx] ... kv_type=f32`，`test_model` 仍 PASS。
- `test_kv_f16` GREEN(148 checks)；`test_decode` PASS；`test_kernel_bounds` GREEN(0 failures)。
- **9B/35B 端到端 `engine run --kv-type f16`（token/速度/decode A/B）等 GPU 窗口**，命令与
  验收口径已准备好（见下）。

### 5.3 待窗口验收
1. 9B：`engine run <9B> --kv-type f16 -p <prompt> --ctx 9100` vs f32：记录 logits rel_l2、
   greedy token 翻转比例、decode tok/s（方向：f16 应不慢于 f32；否则如实记录"f16 主要价值
   是 ctx×2"），prefill attention 35B 复测 48.6 ms。
2. 35B：`engine run <35B> --kv-type f16 --ctx 4096` 能跑、输出 token 合理。
3. 五套 gate 在 main 上跑 `verify.sh`（含 f16 相关测试）。
