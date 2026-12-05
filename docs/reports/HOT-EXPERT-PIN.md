> **Status: NEGATIVE RESULT — do not merge the pin implementation.**
> The load-time reorder / placement code lives on branch `feat/hot-expert-pin` and stays
> there: measured pin32 = 15.0 tok/s vs baseline 23.0 tok/s (0.65x) and an unresolved
> 35B-specific reorder bug. This branch only ships the reports and tools; the pin-file
> generator (`tools/expert_pin.py`) may be reused by future batched-decode-GEMV work.
> `tools/pin_ab.py` / `tools/check_expert_pin.py` are part of the unmerged branch.

# Hot-expert pin (decode heterogeneous co-op) — implementation report

Status: **stage 1 implemented** (2026-12-05); 35B decode A/B + N scan pending the GPU
window. Based on the expert-routing-trace data (`docs/reports/EXPERT-SKEW-PLAN.md`).

## 1. Motivation / data (lead's 35B trace: 207 tokens, 40 layers, 256 experts, topk 8)

| metric | pooled | per-layer (key) |
|---|---:|---:|
| Gini | 0.267 | **0.801** |
| cov@16 | 13.6% | **54.1%** |
| cov@32 | 24.6% | **72.4%** |
| cov@64 | 42.8% | **89.1%** |

At the same ~5.1 GB of expert VRAM: whole-layer placement (10/40 layers) serves **25%** of
the routing decisions; per-layer pin@64 serves **89%** ⇒ ~3.5× efficiency. Hence this
feature: pin the hottest N experts **per layer** on the GPU and keep the rest on the host.

## 2. Implementation

### Config
| key | env | default | meaning |
|---|---|---|---|
| `expert_pin_file` | `ENGINE_EXPERT_PIN_FILE` | "" | pin JSON from `tools/expert_pin.py` |
| `expert_pin_top` | `ENGINE_EXPERT_PIN_TOP` | 32 | hot experts pinned to the GPU per MoE layer |

When `expert_pin_file` is set the normal layer-granular placement is skipped: every MoE
layer keeps exactly `expert_pin_top` experts on the GPU (`gpu_experts = N`,
`gpu_moe_layers = -1`), the rest go to the host through the existing part-GPU machinery
(`cpu_begin = N`). Default (no pin file) is unchanged.

### Load-time reorder (semantics-preserving)
1. The pin file gives per-layer old expert ids by routing frequency.
2. Each layer's expert order becomes `[pinned ids..., remaining ids ascending]`:
   - GPU copies (`q_experts` gate/up/down) are loaded from the source expert's byte span
     in the new order;
   - the host quantized slabs (`h_gate_bytes/h_up_bytes/h_down_bytes`) are permuted into
     the new order (one memcpy per expert slab, then swap) so the existing CPU path keeps
     indexing by (new) expert id;
   - the f32-expert fallback path is reordered the same way.
3. The router still emits **old** ids: they are mapped through `old -> new` immediately
   after routing (`run_moe`), before the gather/scatter table is built. Same experts, new
   slots ⇒ the math is unchanged.
4. Device router is not used in pin mode (`gpu_n = N < ne`), so no kernel-side remap is
   needed; trace data is unaffected.

### VRAM / coverage
- Estimate: `n_moe_layers × N × expert_bytes_per_expert` (from the IR) versus measured free
  VRAM minus KV/workspace/margin.
- **Auto-degrade**: if N does not fit, N is halved with a WARN until it fits (or pin is
  disabled and the normal placement takes over).
- Prints: `[placement] expert_pin: N/layer, VRAM=xx GiB, coverage=yy%`
  (coverage from the pin file's pooled top-N coverage).

### Tools
- `tools/expert_pin.py <trace.json> --top N --out pin.json` — builds the pin file from the
  trace (or from `expert_skew.py --json`, which now carries the per-layer `hist`), and
  reports pooled/per-layer top-N coverage.
- `tools/check_expert_pin.py` (+ `tools/verify.sh` hook) — tiny-fixture self-test:
  generate a trace → build a pin file → pinned vs baseline generation must emit identical
  tokens and the placement line must be printed.

## 3. Tiny-fixture validation (stage 1, no big model)
```
check_expert_pin: PASS (top=2, coverage=70.0%, tokens identical, placement line present)
[placement] expert_pin: 2/layer, VRAM=0.00 GiB, coverage=70.0%
```
- tiny MoE (2 layers, 4 experts, topk 2): pinned run `28 7 64 55 97 84 9 104` == baseline.
- `test_model` (same fixture) with pin: PASS, argmax same; logits `max_abs` moved
  1.2e-7 → 9.4e-6 because experts that were GPU-resident now go through the CPU quant
  kernels (different rounding, same definition). **Token-level parity is the acceptance
  criterion; logits are not expected to be bit-identical when experts change device.**
- Pin off (default): all existing paths untouched (no code executes unless
  `expert_pin_file` is set).

## 4. 35B measurement plan (pending window)
```bash
# 1) pin files from the lead's 207-token trace
python tools/expert_pin.py build/35b_trace_200.json --top 16 --out build/35b_pin16.json
python tools/expert_pin.py build/35b_trace_200.json --top 32 --out build/35b_pin32.json
python tools/expert_pin.py build/35b_trace_200.json --top 64 --out build/35b_pin64.json

# 2) baseline decode (no pin), 128 tokens, ctx 4096, natural-language prompt
build/engine.exe run <35B-Q4_K_M.gguf> --ids <prompt ids> --n 128 --ctx 4096 \
  --no-interactive --yes                      # record decode tok/s + token ids

# 3) pinned decode × N ∈ {16,32,64}
ENGINE_EXPERT_PIN_FILE=C:\...\35b_pin32.json ENGINE_EXPERT_PIN_TOP=32 \
  build/engine.exe run <35B> --ids <same> --n 128 --ctx 4096 --no-interactive --yes
```
Record per N: decode tok/s (baseline 22–25), token ids vs baseline (**must be identical**),
`[placement] expert_pin` VRAM/coverage line, and the N=32/64 load success + auto-degrade
behaviour. Gate: N=32 decode **≥30 tok/s**; if the improvement is <10%, record honestly
that the mixed-path scheduling overhead ate the gain (pin mode routes 40 layers per token
through the host instead of the current 27/40 CPU-layer round trips).
Also: `gen_regression` 10/10 with pin off, `verify.sh` ALL GREEN (tiny checks are wired).

## 5. Risks / notes
- **Numeric path change**: pinned mode moves every layer from "all-GPU or all-CPU" to a
  mixed regime per layer; token parity is expected but near-tie flips are possible. Report
  the flip count honestly.
- **Scheduling overhead**: 13 layers that used the device router now take the host round
  trip; the decode gain depends on whether the removed GPU-expert compute outweighs that.
- VRAM estimate uses `ir_.expert_bytes()/n_expert` (GGUF file bytes); the loader's
  measured check still runs, and N is degraded before load if the arithmetic says it does
  not fit.
- 9B / 0.5B: pin file empty/absent ⇒ behaviour unchanged.

---

## 6. Stage 2：35B 测量工具与预算（代码已就绪，等窗口）

### 6.1 35B 预算（用 `engine info/plan` 的 IR 数字，不加载模型）
```
fixed = 1.65 GiB, experts = 18.16 GiB / (40 层 × 256 专家) = 1.816 MiB/专家/层
reserve = fixed 1.65 GiB + KV(ctx4096) 160 MiB + workspace 768 MiB + margin 1200 MiB
        + vram_extra_reserve ≈ 3.78 GiB；free_at_load ≈ 11.2 GiB  ⇒ 可用于 pin ≈ 7.4 GiB
N=16: 40×16×1.816 = 1.14 GiB | N=32: 2.28 GiB | N=64: 4.55 GiB   （三档都不会自动降级）
```
自动降级逻辑：若 `pin_bytes + reserve > free` 则 halve N 并 WARN（N→0 时回退自动放置）。

### 6.2 A/B 运行器 `tools/pin_ab.py`
- 同一 prompt（lead 给的 `760,6511,314,9338,369,11751,11,264`）、`--n 128 --ctx 4096`，
  依次跑 baseline 与 pin16/32/64（`ENGINE_EXPERT_PIN_FILE/TOP`），日志写 `build/pin_ab/*.log`，
  汇总 `build/pin_ab/summary.json`；解析 decode tok/s、prefill ms、gen tokens、
  `[placement] expert_pin` 行，并逐 token 与 baseline 对比。
- 可在中断后续跑（已有完成日志会复用）。
- 已在 tiny fixture 上跑通（`--pins 2`）：harness 正常，tiny 上 pin 变慢（0.29×）——符合预期
  （tiny 全部专家本就在 GPU，pin 反而把一半专家推到 host），**不能代表 35B**；它验证的是
  "混合路径开销"这一风险真实存在，最终判据只看 35B。

### 6.3 35B 命令（窗口打开后执行）
```bash
# 1) baseline（默认放置）
build/engine.exe run <35B-Q4_K_M.gguf> --ids "760,6511,314,9338,369,11751,11,264"   --n 128 --ctx 4096 --no-interactive --yes
# 2) pinned N=16/32/64
ENGINE_EXPERT_PIN_FILE=engine/build/35b_pin32.json ENGINE_EXPERT_PIN_TOP=32   build/engine.exe run <35B> --ids "..." --n 128 --ctx 4096 --no-interactive --yes
# 或一次跑完四档：
python tools/pin_ab.py --model <35B> --pin-dir ../build --pins 16,32,64   --ids 760,6511,314,9338,369,11751,11,264 --n 128 --ctx 4096
```
每档记录：decode tok/s、tokens 是否逐位相同、`[placement] expert_pin` 的 VRAM/coverage、
装载是否成功/是否自动降级、加载时间。判据：N=32 decode **≥30 tok/s** 通过；提升 <10% ⇒
如实记录"混合路径调度开销吃掉收益"；N=32 与 64 接近时取 32（VRAM 更省）。

### 6.4 一个已知的额外成本
pin 模式下每层都要保留 host 量化 slabs（`h_*_bytes`，35B 全模型 ≈18 GiB 主机内存）并
逐层读到 host 再上传前 N 个专家；baseline 只有 CPU 层需要 host 拷贝。因此 **加载时间和
host RAM 会增加**（预计 +10-20 s / +数 GiB），需在报告里记录，不影响 decode tok/s 判定。

---

## 7. Stage 3：首轮 35B A/B（环境干净时）与当前结论

### 7.1 首轮数据（217-token 单 prompt，ctx 4096，n=128，pin 文件为 lead 生成的 35b_pinN.json）
| 配置 | decode | 相对 baseline | tokens==baseline | placement |
|---|---|---|---|---|
| baseline（默认层粒度放置） | **23.0 tok/s**（43.8 ms/token） | 1.00× | — | gpu_moe_layers=9 |
| pin32（真实频率排列） | **15.0 tok/s**（68.0 ms/token） | **0.65×** | **否**（见 7.2） | `expert_pin: 32/layer, VRAM=2.27 GiB, coverage=72.4%` |

复跑时被用户应用（Edge×3 + Motrix）污染，baseline 掉到 15.0 tok/s，按约定停跑：**上表是第一轮相对干净的数据，复跑数据作废**。

### 7.2 正确性：identity 排列通过、真实排列失败（35B 专有的 bug，未修完）
- **35B identity 排列**（pin 文件 ids=[0..255] 升序、仍只让 32 个专家驻 GPU）：
  tokens 与 baseline **逐 token 完全一致**（`3177 34756 364 1141 …`）⇒ 混合放置、part-GPU 分流、
  old→new 路由映射框架本身是对的。
- **35B 真实频率排列**（35b_pin32）：tokens 变成 prompt 自复制（`6511 314 9338 …`），
  说明 GPU 集 / host 集与映射之间还有一处不一致 **只在 35B 的排列数据上暴露**
  （identity 掩盖、tiny fixture 与 reversed-tiny 排列都通过）。
- 35B 与 tiny 的差异：40 层 / 256 专家 / **gate/up 全 Q4_K、down 混 Q4_K/Q6_K 两种类型**、
  expert slab 589,824 B（gate/up）与 860,160 B（Q6_K down）。
  下一步诊断（需要一次短窗口，3 个 35B 运行即可定位）：
  1. order = 反转 top32 + 其余升序（只动 GPU 集内部顺序，host 集不变）
  2. order = 前 32 升序 + 其余**反转**（只动 host 集顺序）
  3. 若 1 失败 ⇒ GPU 拷/映射侧；若 1 通过、2 失败 ⇒ host slab 重排侧
- 单元测试已加入 `tools/check_expert_pin.py`：**真实频率排列 vs identity 排列 vs baseline
  三者 tokens 必须逐 token 一致**（tiny fixture 当前 PASS；35B 修好后用它回归）。

### 7.3 性能结论：按现行 per-expert launch 机制，热专家 pin **不通过**
- 基线 23.0 tok/s → pin32 **15.0 tok/s（0.65×）**，不是"提升不足 10%"，而是**倒退 35%**。
- 归因（与预判一致）：35B decode 每 token 走 40 个 MoE 层；pin 模式下每层约 5–6 个被选
  GPU 专家，每个专家 5–6 次小 kernel（gather / gate / up / silu / down / scatter）⇒
  **≈1200 次 launch/token**；WDDM 每次 ~15–25 µs ⇒ 18–30 ms/token 的纯提交开销，
  正好解释 68 − 44 ≈ 24 ms 的差距。GPU 专家省下的计算被 launch 开销吃掉。
- **grouped GEMM 组件（prefill 用）不能直接救 decode**：它是为 m>8 的 prefill 批量 GEMM
  （多源 dequant→f16 slab→cublasGemmGroupedBatchedEx）设计的；decode 是 m=1 的 GEMV，
  且 pin 的权重已在 GPU 上按量化格式常驻，不需要 dequant。
  真正能把 ~1200 → ~100 次 launch 的做法是**新的 batched expert GEMV**：
  每层用 2–3 个 kernel（gate+up+silu 一个、down+scatter 一个）处理所有被选 GPU 专家
  （pointer array + slot 列表，类似现有 fused 路径但支持 gpu_n<ne）。工作量约 1–2 天
  （新 kernel + 集成 + 数值/性能验证），并且还要减少每层 host 同步（40 次 → 目前 27 次基线）。
  估：若 launch 开销从 ~24 ms 降到 ~3 ms，pin32 ≈ 46 ms ≈ baseline；GPU 份额 25%→72% 的
  计算收益才有机会体现（→ 可能 28–32 tok/s）。**这是"热专家 pin 成立"的前置条件。**
- 建议：当前 pin 实现**不作为 v0.1.13 的候选**（负结果）；若仍想走 decode 异构协同，
  优先级应是把精力放到 **P3（CPU/GPU 异步重叠）**；batched expert GEMV 只作为可选 spike，
  在 P3 之后再评估。

### 7.4 其它实测记录
- pin 模式装载：`[placement] expert_pin: 32/layer, VRAM=2.27 GiB, coverage=72.4%`，装载成功、
  未触发自动降级；host 侧为每层保留全部 256 专家的量化 slabs（35B ≈18 GiB 主机内存），
  加载时间明显增加（未精确计时，需在干净窗口补测）。
