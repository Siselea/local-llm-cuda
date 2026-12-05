# Expert routing skew measurement (plan + tool)

Status: tool implemented (2026-12-05); 35B measurement pending a GPU window.
Goal: decide whether "hot experts pinned to GPU + cold experts on the host" is worth
building for our 35B decode (currently 22-25 tok/s, 27/40 layers on the CPU).
The external heterogeneous-gpu-pd-lab reports expert-cache hit rate 47% → 83% as the
decode driver, so **the routing skew of our 35B is the missing prerequisite**.

## 1. Tool
### Env switch (off by default, no allocation / no extra launch when unset)
```
ENGINE_EXPERT_TRACE=<path to write the JSON>
```
When set, the engine counts, per (layer, expert), how many times the router selected
that expert. Trace mode disables graph capture and the device router and collects the
counts on the host-routed path (the routing ids are identical), so the measurement cannot
disturb the graph/capture machinery. Default off: no buffer, no kernel, no branching
beyond one cached bool at the routing site.

### JSON schema (written at exit, or explicitly on request)
```json
{"tokens": 10, "n_layer": 2, "n_expert": 4, "topk": 2,
 "layers": [
   {"layer": 0, "total": 20, "hist": [9, 7, 0, 4], "top16": [0, 1, 3, 2]},
   {"layer": 1, "total": 20, "hist": [5, 4, 7, 4], "top16": [2, 0, 3, 1]}
 ]}
```
`tokens` = forwarded tokens (prompt + generated − 1), `total` = tokens × topk per layer.

### Analyser
```
python tools/expert_skew.py <trace.json> [--json analysis.json]
```
Prints per-layer top-k coverage (k=8/16/32/64), per-layer average and pooled coverage +
Gini, and the verdict:
- pooled `coverage@16 >= 80%` ⇒ hot-expert pinning worth it;
- `< 50%` ⇒ not worth it;
- 50–80% ⇒ per-layer pin sets or a larger hot set.

## 2. Self-consistency test
```
python tools/check_expert_trace.py build/fixtures/tiny_gguf_moe/model.gguf
```
- runs `engine run --ids 1,2,3 --n 8` with the trace on: token count and every layer's
  `hist` sum must equal `tokens*topk`, `hist` length must equal `n_expert`, `top16[0]`
  must be the busiest expert;
- runs the same command with the trace off: generated tokens must be identical and no
  JSON may be created (the trace must not change the numerical path);
- optionally forces the device router to cross-check that path;
- wired into `tools/verify.sh` (tiny fixture, CPU-scale, no big model).
Tiny fixture result: `PASS (layers=2, ne=4, topk=2, device_route=n/a)`.

## 3. Tiny-model data (sanity only — do not use for the judgement)
`build/fixtures/tiny_gguf_moe` (2 layers, 4 experts, topk 2, 8 generated tokens):
```
tokens=10 layers=2/2 experts=4 topk=2
layer 0: gini=0.375 total=20 top16=[0,1,3,2]
layer 1: gini=0.125 total=20 top16=[2,0,3,1]
pooled: gini=0.150 coverage@8/16/32/64 = 100%
```
**coverage@16 = 100% is trivial here (only 4 experts — top-16 covers all of them); it
says nothing about the 35B.** The real decision needs the 35B run below.

## 4. 35B measurement (pending GPU window)
```
ENGINE_EXPERT_TRACE=C:\path\35b_trace_200.json \
  build/engine.exe run <35B-Q4_K_M.gguf> --ids 1,2,3 --n 200 --ctx 512 \
  --no-interactive --yes
python tools/expert_skew.py C:\path\35b_trace_200.json --json 35b_skew.json
```
Record:
- pooled coverage@8/16/32/64 and Gini over the 40 MoE layers (per-layer pin feasibility),
- per-layer coverage@16 spread (min/median/max) — a global pin set only works if the hot
  experts are stable across layers; otherwise per-layer pinning is required,
- 200 tokens is short: also run a 1000-token prompt/continuation if the window allows
  (routing may drift with the topic).
Expected overhead: trace mode routes every layer on the host, so a 35B trace run is
slower than normal decode (~27/40 CPU layers unchanged, the 13 GPU layers pay a host
round-trip). That is acceptable for a one-off diagnostic; keep the run short.

## 5. Decision criteria (for the report that follows the measurement)
1. **Pooled coverage@16 ≥ 80%** and per-layer hot sets stable ⇒ global hot-expert pin
   (e.g., 16-32 experts per layer resident in VRAM) is worth prototyping; estimate the
   VRAM cost (16 experts × Q4_K gate/up/down at hidden 2048/inter 512 ≈ 16 × 1.7 MiB ×
   40 layers ≈ 1.1 GiB for 16 experts) against the PCIe round-trip it removes.
2. **Coverage@16 50-80%** ⇒ per-layer pin sets or a bigger hot set; look at coverage@32/64.
3. **Coverage@16 < 50%** ⇒ not worth it; keep the current CPU-expert streaming.

## 6. Files touched
- `include/engine/kernels.h` — `expert_trace_topk` (device-router histogram kernel, one
  atomicAdd per routed slot; only launched when tracing).
- `src/runner.cpp` / `include/engine/runner.h` — trace state, host-router accumulation,
  device-router path, JSON dump, `runner::expert_trace_enabled()/expert_trace_dump()`.
- `tools/expert_skew.py`, `tools/check_expert_trace.py`, `tools/verify.sh`.
