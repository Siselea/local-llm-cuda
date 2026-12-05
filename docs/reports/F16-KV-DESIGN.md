# F16 KV 缓存全链路设计（v0.1.13 候选）

日期：2026-12-05
状态：**设计稿（不写代码）**，待 lead 审核。作者：edge-kernels。
目标：新增 `kv_type = 3 (f16)`，KV 显存减半 ⇒ **同显存上下文翻倍**；同时把 prefill attention 的
K/V 读流量减半（35B 2x4 kernel 已测 102 ms 是 f32 HBM 地板，f16 预计 ~51–60 ms）。

已有基础（本设计复用的既有事实）：
- 量化 KV（q8_0/q4_0）链路已存在；v0.1.9 修过量化 KV 的 lane→块映射
  （`docs/reports/KERNEL-AUDIT-V019.md`）。
- 35B prefill GQA 2x4 kernel：f32 K/V 34.4 GB → **102 ms**（HBM 地板 ~336 GB/s），
  见 `docs/reports/PREFILL-ATTN-GQA.md`。
- decode 长上下文的 KV 读实测/推算见 `docs/reports/DECODE-BUDGET-AUDIT.md`（9B attn_tiled
  在 ctx9100 = 5.29 ms，占 wall 32.5 ms 的 16%）。

---

## 1. kv_type=3（f16）语义与布局

### 1.1 存储布局
- K、V **分别**存两个 buffer（与 f32/q8_0/q4_0 相同），形状 `[n_kv][max_seq][D]`。
- 每个元素 2 字节 IEEE-754 binary16（`__half`），**无 block 头/scale**（与 K-quant 不同）。
- 行字节 = `D * 2`；K/V 两个 buffer 各 `n_kv * max_seq * D * 2` 字节。
- 与现有 host 记账公式完全兼容：`kv_bb_of(3) = 64`（每个“32 值块”= 32×2B），
  `rowb = nb_of(D) * 64 = D*2`（D%32==0）；`kv_layer_bytes(seq)` 的 quant 分支公式
  `n_kv*seq*rowb*2` 自动得到 f32 的一半。**无需新的分配公式**。

### 1.2 设备侧 helper 改动（`kernels.h` `kKvQuantCommon` 附近）
```cpp
kv_block_bytes(kv_type):  1 -> 34, 2 -> 18, 3 -> 64（每 32 值块 64B）; 0 不使用
kv_row_bytes(3,D) = (D/32)*64 = D*2
kv_get(kv_type,row,i):
  case 3: return half_to_float(((const unsigned short*)row)[i]);  // 用硬件 cvt
```
新增 device helper（f16 读取走硬件转换，避免 `half_to_float` 的软件次正规循环）：
```cpp
__device__ __forceinline__ float kv16_to_f32(unsigned short h) {
  float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f;
}
__device__ __forceinline__ void kv16_load8(const unsigned char* row, int e0, float* out);
  // D=256 时 lane 的 8 个 dim = 连续 16B（e0=lane*8），一次 uint4 load + 8×cvt
```
- f16 行起始地址对齐：`row * D * 2`，D%8==0 ⇒ 16B 对齐 ✓（D=128/256 等）；
  `e0=lane*8` ⇒ 16B 对齐，可用一条 16B 向量 load（uint4）再 cvt。若 D%8!=0，走
  `ushort` 标量/2B load 循环（或直接拒绝，见 §5 支持矩阵）。

### 1.3 支持矩阵（v1）
| 条件 | f16 KV |
|---|---|
| `head_dim % 32 == 0` 且 `head_dim <= 256`（与量化 KV 相同，tiled 内核 lane 映射前提） | ✓ |
| `n_head % n_kv == 0`（GQA 映射） | ✓ |
| MLA 模型（Coder-V2-Lite） | ✗ 保持 f32（MLA cache 布局不同；与 q8_0/q4_0 相同处理，启动打印说明） |
| head_dim 其它值 | ✗ 启动报错/回退 f32（f16 无法走 legacy f32 内核） |
| SSM/linear 层 | 无 KV，不涉及 |

---

## 2. 全链路清单（按文件/功能）

### 2.1 `include/engine/kernels.h`
| 项 | 改动 |
|---|---|
| `kKvWrite`（f32 写 K/V） | 新增旁支 `kv_write_f16`：grid `n_tokens*n_kv`，block 128，`Kc[d]=f16(k)`；用 asm cvt（RN）。或扩展 `kv_write_q` 加 `kv_type==3`。推荐独立 kernel（无 block 头，逻辑最简单）。 |
| `kKvQuantCommon` | `kv_block_bytes`/`kv_row_bytes`/`kv_get` 增加 type 3；新增 `kv16_to_f32`/`kv16_load8`。 |
| `kAttnTiled`（decode f32/quant） | 增加 `else if (kv_type == 3)` 分支：K dot/V 累加用 `kv16_load8`/`kv16_to_f32`，与 f32 分支同 per-lane 映射（e0=lane*EL）。 |
| `kAttnTiledGqa`（decode GQA rep 2..8） | 同上加 f16 分支（读一次 K/V 行，rep 头共享）。 |
| `kAttnTiledPre`（prefill） | 同上加 f16 分支；`f32_wide`（D=256 float4）改 `kv_type==3` 时用 16B half load。 |
| `kAttnTiledPreGqa2x4` / `_Q` | 新增 f16 变体 `attn_tiled_pre_gqa2x4_h`（数据减半后 35B prefill attention 预计 ~55 ms，是主要收益之一）；或给现有 kernel 加 kv_type 参数并复用 f32 分支的 16B load 形态。 |
| `kAttnCachedW`（legacy 短 ctx f32） | 不改（f16 强制走 tiled 路径）。 |
| `kAttnCombine` | 不改（对 f32 累加 scratch 操作）。 |

### 2.2 `src/runner.cpp`（**注意：prefill-fast 在改 run_moe 期间不要动；以下为合并后改动**）
| 位置 | 改动 |
|---|---|
| `kv_type` 解析（~5056） | 新增 `f16`/`16`/`half` ⇒ `kv_type_=3`；`kv_name` 打印支持 f16。 |
| `kv_bb_of`（903） | `t==3 → 64`。 |
| `kv_quant_ok`（906） | 改名/语义拆分：`kv_tiled_ok()` = 形状 gate（D%32==0, D≤256, n_head%n_kv==0, 非 MLA）；f16 与 quant 共用。 |
| `kv_layer_bytes`（917） | 已有公式自动适配（bb=64）；**核对 f32 分支与 quant 分支在 f16 下走 quant 分支**。 |
| `alloc_kv_cache`（~1210） | `kv_type_==0` 分支保持；`else` 分支用 `rowb = nb*bb` 自动适配 f16（bb=64）。 |
| `kv_write_layer`（1223） | `kv_type_==3` 时 launch `kv_write_f16`（新 kernel 句柄 `k_kvwrite_f16_`）。 |
| `matmutl` 无关；`run_attn`（1259） | 判定：`const bool tiled = kv_tiled_ok()`；f16 走 tiled（不允许 legacy）；`quant` 变量改为 `kv_type_ != 0` 已够；`attn_scratch` 分配条件不变；dispatch 到 tiled/gqa 时把 `kt=kv_type_`（=3）传入。 |
| prefill dispatch（GQA 2x4） | 增加 f16 分支（`kv_type_==3` 且逐层 M/N 条件同 f32/quant 版），走 `_h` kernel。 |
| `n_split`/`attn_combine` | 不变（split-K 与 KV 类型无关）。 |
| `kv_per_token` 打印（991/1088/1130） | `kv_name` 增加 f16；`[ctx] budget` 里三种类型列表加 f16（“各 kv_type 的最大 ctx”）。 |
| `attn_flash_min_` 交互 | f16 视为 tiled-only：不走 legacy；`attn_flash_min_` 只影响 f32 短 ctx。 |
| MLA 保护（~273） | 已有 `mla && kv_type != 0 → f32`，f16 自动被排除（打印说明）。 |

### 2.3 `src/planner.cpp` + `src/main.cpp`
- `placement::kv_bytes_per_token(m, kv_type)`：`kv_type == 3` ⇒ `n * nkv * (klen+vlen) * 2`；
  `kv_bytes()` 自动。`engine info` 的 `kv_per_token` 对象新增 `"f16"` 字段
  （`main.cpp` 129–131 三行处）。
- `kv_type` 名称映射/打印：planner“各 kv_type 最大 ctx”列表加 f16。

### 2.4 `pyref/placement.py` + `tools/planner_parity.py`
- `kv_bytes_per_token` 增加 f16 分支（与 C++ 逐字节一致）。
- `planner_parity.py` 的 kv_type 矩阵增加 `f16`（quick + full），保证 C++/pyref plan 18/22 字段 parity。

### 2.5 配置/文档/UI
- `src/config.cpp`：`kv_type` help 文本加 f16；`docs/CONFIG.md` kv_type 行更新
  （每 token KV：9B f32 64 KiB / f16 32 KiB / q8_0 17 KiB / q4_0 9 KiB）。
- launcher（`src/launcher.cpp`）：kv_type 选项如果是枚举下拉，增加 `f16`（**可选**，不阻塞发布）。
- `README`/`docs/CONFIG.md` 标注：f16 是“精度/显存”折中，默认仍 f32。

### 2.6 prefix cache / 快照
- 现有 prefix cache **只快照 SSM 递归状态**，attention KV 是位置寻址、原地复用（不拷贝）
  ⇒ f16 **不需要额外改动**；但要求：
  - prefix 缓存键/版本里记录 `kv_type`（不同 kv_type 不能混用同一缓存文件；目前若内存单槽，
    重启后自然重建，风险低）。
  - 若未来引入 KV 快照（P/D 分离或跨进程 prefix），按 kv_type 区分字节布局。

### 2.7 测试
| 测试 | 内容 |
|---|---|
| `tests/test_kv.cpp`（扩展）或新 `test_kv_f16.cpp` | f16 `kv_write_f16` 写入 vs 期望；decode tiled/gqa 与 f32 路径对比（用同一批 f32 KV 的 **手工 f16 舍入** 作为参考），rel_l2 < 1e-3；ctx 小/大、D=32/64/128/256、rep=1..8。 |
| `tests/test_kv_quant_heads.cpp`（扩展） | f16 与 quant 共用映射的边界：D=96/160/192/224（若允许）——见 §5 支持矩阵；如果 v1 只支持 D%32==0，则用 32/64/128/256。 |
| planner parity | `kv_type=f16` 的 C++/pyref 全字段一致（`tools/planner_parity.py --full`）。 |
| `gen_regression` | 新增 `--kv-type f16` 的 9B/35B 用例（等窗口）：与 f32 路径对比 greedy token；预期多数 prompt 逐 token 相同，近 tie 允许翻转但要记录（口径：f16 KV 是近似路径，不作为严格 bit-exact 门）。 |
| `smoke`/`verify.sh` | f16 下的 ctx 记账、prefix 复用、MLA 回退提示。 |

---

## 3. 性能预测（基于已测数据）

### 3.1 prefill attention（主要收益）
- 35B full-attn 层 M=4096、D=256、n_kv=2：f32 K/V 读 34.4 GB → 实测 102 ms（~336 GB/s 地板）。
- f16：17.2 GB → 地板 **≈51 ms**；考虑 16B load + 8×cvt 的开销，预计 **55–62 ms**
  （对照：q8_0 实测 125–144 ms 是 ALU/寻址瓶颈；f16 的 decode 成本远低于 q8_0，
  应接近带宽地板）。
- 收益：35B 每 full-attn 层 ~100→~55 ms；9B 同理减半（prefill attention 从 ~? 同步下降）。

### 3.2 decode KV 读带宽
35B：`kv/token = 10 层 × 2 kv × (256+256) × 4B = 40 KiB/position`（f32）。
f16 ⇒ 20 KiB/position。每 token 的 KV 读 = `40 KiB × ctx`（f32）/`20 KiB × ctx`（f16）：

| ctx | f32 KV 读/token | f16 | 节省（@330 GB/s） | 节省（@110 GB/s，实测有效值下限） | 占 35B decode（~44ms 口径） |
|---|---|---|---|---|---|
| 1024 | 40 MiB | 20 MiB | 0.06 ms | 0.19 ms | 0.1–0.4% |
| 4096 | 160 MiB | 80 MiB | 0.25 ms | 0.76 ms | 0.6–1.7% |
| 9100 | 356 MiB | 178 MiB | 0.57 ms | 1.70 ms | 1.3–3.9% |
| 32768 | 1.25 GiB | 640 MiB | 2.0 ms | 6.1 ms | 4.6–13.9% |

（decode 35B 目前 CPU 专家占大头，KV 读占比小；但 9B 的 decode 更 GPU 密集，参考
DECODE-BUDGET-AUDIT：9B ctx9100 的 attn_tiled 5.29 ms / wall 32.5 ms = 16%，KV 字节减半
预计 attn 部分 ~2.6 ms ⇒ decode −8%。35B 收益随 ctx 线性增长，32k ctx 时 ~4%。）
- 另外 f16 decode 读同样可用 16B 向量 load（f32 目前 8 次 strided 4B load）⇒ 指令开销也降。

### 3.3 上下文翻倍
- 9B：f32 64 KiB/position → f16 32 KiB ⇒ 同 VRAM 下 ctx **×2**（12 GiB 预算下可从约 90k 到 ~180k 量级）。
- 35B：40 KiB → 20 KiB/position ⇒ ctx ×2（KV 层 10/40）。
- 典型收益：`--ctx 32768` 从“需要额外腾 1.25 GiB”降到 640 MiB；12 GB 单卡可跑更长
  ctx 或给专家层留更多显存（减少 CPU offload 层数）。

---

## 4. 迁移/兼容

- **默认仍是 `kv_type=f32`**，现有行为零变化；`q8_0/q4_0` 完全不动。
- 新增显式选项：`--kv-type f16` / `ENGINE_KV_TYPE=f16`（大小写不敏感，接受 `f16`/`16`/`half`）。
- `engine info` 的 `kv_per_token` 增加 `f16` 字段（新增字段，不破坏现有读取方）。
- 旧配置文件/启动脚本不变（未指定即 f32）。
- MLA 模型：`--kv-type f16` 会被拒绝并回退 f32（与 q8_0/q4_0 同策略，启动打印原因）。
- 形状不满足（D%32!=0 / D>256 / n_head%n_kv!=0 / MLA）：**启动期报错或回退 f32**
  （建议：显式报错并提示 `--kv-type f32`，避免“静默降级成 f32 却以为省了显存”；
  若与现有 q8_0 行为对齐则回退 + warning）。
- prefix cache：内存单槽，不持久化；如未来持久化，缓存头记录 `kv_type`。

---

## 5. 风险与缓解

| 风险 | 说明 | 缓解 |
|---|---|---|
| **f16 精度** | KV 每值 11 bit 有效尾数（相对 ~4.9e-4），attention softmax 可能放大近 tie 差异 | 验收：与 f32 路径 logits rel_l2 阈值（~1e-3）+ greedy token 对比（允许近 tie 翻转，记录比例）；不声称 bit-exact |
| **f16 动态范围** | 溢出 >65504 ⇒ inf；次正规 <6.1e-5 | KV 投影典型 O(1)~O(100)，远离 65504；写入可用 `cvt.rn.f16.f32`（硬件，含次正规，已由 v0.1.9 的 fp16 单源实现验证）；若担心可加饱和（clamp 65504）但会改变数值，默认不做 |
| **旧 kernel 不支持** | legacy `attn_cached_w` 只读 f32 | f16 视为 tiled-only（`quant` 路径），短 ctx 也走 tiled；启动/调度保证不落到 legacy |
| **形状限制** | f16 与量化共用 tiled lane 映射（D%32==0、D≤256） | v1 明确拒绝其它形状；如需 96/160/192/224 再沿用 v0.1.9 的 kv_get 通用映射（tiled_pre 已支持） |
| **attn_flash_min_ 交互** | 短 ctx f32 走 legacy（省事），f16 无 legacy | f16 忽略 `attn_flash_min_`，始终 tiled；需重测短 ctx decode 性能（tiled 在短 ctx 略慢，候选：给 f16 也加小 ctx 专用 fused 路径，列为后续） |
| **prefill gqa2x4 f16 变体缺失** | 若不实现，35B prefill 会走通用 attn_tiled_pre f16（无 GQA 头复用，~2× 流量） | P2 阶段必做 f16 版 2x4（见 §6） |
| **测试覆盖** | decode/prefill/短 ctx/长 ctx/MLA 排除/ctx_auto | §2.7 测试矩阵；gate 含 planner parity + gen_regression |
| **与 prefill-fast 冲突** | f16 KV 的 runner 改动与 layer-major run_moe 重构重叠 | **等 prefill-fast 合并后**再改 runner.cpp；kernels/planner/config 可先行 |

---

## 6. 工作量拆分（必须一起改 vs 可分阶段）

**必须先一起改（否则链路不通）**：kv_type 解析/记账/分配、`kv_write_f16`、tiled decode/prefill
f16 读取分支、`kv_tiled_ok` 判定。估 **1.5–2 天**（含 decode/prefill 单测、planner parity）。

| 阶段 | 内容 | 估时 | 依赖 |
|---|---|---|---|
| P1 核心链路 | 配置/记账/planner/info + `kv_write_f16` + `attn_tiled`/`attn_tiled_gqa`/`attn_tiled_pre` f16 分支 + `kv_tiled_ok` + 单测（decode/prefill parity、planner parity f16） | 1.5–2 天 | 无（kernels/planner/config；runner 需等 prefill-fast 合并） |
| P2 prefill 性能 | `attn_tiled_pre_gqa2x4` f16 变体 + dispatch（35B prefill attention ~55ms）| 0.5 天 | P1 |
| P3 decode/短 ctx 优化（可选） | f16 decode 16B load 已是 P1 分支形态；若短 ctx 性能回退，加小 ctx 专用路径 | 0.5 天 | P1 |
| P4 收尾 | CONFIG.md/README、ctx_auto 文案、launcher 选项、最终五套验证（含 f16 的 gen_regression/ctx-matrix） | 0.5–1 天 | P1–P3 + GPU 窗口 |

**总估 3–4 天**（不含 35B/f16 gen_regression 窗口排队）。文件清单（预计 8–10 个）：
`include/engine/kernels.h`、`src/runner.cpp`、`include/engine/runner.h`（新句柄）、`src/planner.cpp`、
`src/main.cpp`、`src/config.cpp`、`pyref/placement.py`、`tools/planner_parity.py`、
`tests/test_kv.cpp`（或新文件）、`docs/CONFIG.md`（+可选 launcher）。

### 验收 gate（建议）
1. `--kv-type f16` 在 9B/35B 上加载成功，`engine info` 的 `kv_per_token.f16` = f32 的一半；
2. decode/prefill 单测：与 f32 路径 rel_l2 < 1e-3 / token 一致（记录近 tie 翻转）；
3. prefill attention：35B M=4096 f16 版 ≤ 70 ms（目标 ~55，f32 102）；
4. ctx_auto：同 VRAM 下 f16 的 max_ctx ≈ f32 的 2×（打印 `[ctx]` 对比）；
5. `planner_parity --full`（含 f16）、`gen_regression`（f32 回归不退化 + f16 用例）、`smoke`、`verify.sh`、五套 gate。
