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
