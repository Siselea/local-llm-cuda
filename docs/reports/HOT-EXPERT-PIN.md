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
