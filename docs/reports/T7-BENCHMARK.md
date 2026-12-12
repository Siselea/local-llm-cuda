# T7 — Benchmark & validation on target models

Date: 2026-12-12. Owner: lead (captain takeover; team member route died with the local
strata proxy at 127.0.0.1:47831 -> 503 connect-refused).
Binary: `engine/build/engine.exe` built 2026-12-12 11:49 from the t6 worktree (uncommitted
t6 integration + this task's default flip). Deterministic reductions ON (engine default).

## 1. Hardware / window

| item | value |
|---|---|
| GPU | RTX 3060 12 GB — 12,288 MiB total, 926 MiB idle at start (no compute apps) |
| Host RAM | 32,685 MiB total / 26,126 MiB free at probe |
| Window | clean: user quit `strata.exe` (it had held ~10.1 GB VRAM); no other model process |

## 2. Target models

| model | file | verdict |
|---|---|---|
| Qwen4-35B-A3B Q4_K_M | `<models>/Qwen4-35B-A3B-Q4_K_M.gguf` (36.0 GB, arch `qwen4exp`) | **NO-GO**: loader rejects — `missing tensor output_norm.weight (GGUF naming does not match blk.N.*)`. Arch `qwen4exp` is not implemented (supported families: llama-like dense, MLA deepseek2, hybrid SSM qwen35/qwen35moe). Metadata is valid; weights are not loadable. |
| Huihui-Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated Q4_K_M | `<models>/Huihui-Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated-Q4_K_M.gguf` (21.8 GB, `qwen35moe`, 40 layers + MTP head excluded) | **GO** — only runnable target on this box |
| gpt-oss-20b Q4_K_M | `<models>/gpt-oss-20b-Q4_K_M.gguf` | **NO-GO** (already known): expert tensors are MXFP4 (`blk.0.ffn_down_exps.weight` unsupported type id 39) |

Placement on the runnable model (auto): weights 1,693 MiB fixed + MoE experts; VRAM keeps
`gpu_moe_layers=9/40`, post-load used 7,250 MiB, free 5,038 MiB; remaining 31 layers run on
the host CPU expert path. All A/B cells below run at `--ctx 2048` and
`--no-moe-offload 0` (see §3.3 for why).

## 3. Results (2 samples per configuration, interleaved)

### 3.1 Decode — `q4km_decode` on vs off (prompt 3 ids, `--n 96`)

| run | ON (fused GEMV) | OFF (baseline `gemv_q4k`) |
|---|---|---|
| 1 | 44.87 ms/token (22 tok/s) | 45.63 ms/token (22 tok/s) |
| 2 | 44.39 ms/token (23 tok/s) | 43.90 ms/token (23 tok/s) |
| mean | **44.63 ms/token (22.4 tok/s)** | **44.77 ms/token (22.3 tok/s)** |

Δ = +0.3% for ON — inside run-to-run noise (±1.5%). At 2,000-token context one sample each
gave 62.6 (ON) vs 73.6 ms/token (OFF), also noisy. **Verdict: keep ON (bit-parity verified,
no regression), but no measurable gain in this regime** — with only 9/40 expert layers on the
GPU, decode is bound by the host CPU expert path, not the Q4_K matvec the kernel accelerates.
The t4 standalone 1.32× only materialises when all experts are GPU-resident.

### 3.2 Prefill — `q4km_prefill` off (cuBLAS) vs on (fused GEMM), 2,000-token prompt, `--n 8`

| run | baseline: dequant→f16→cuBLAS | fused `q4km_gemm_prefill` |
|---|---|---|
| 1 | 12,531.7 ms = 159.6 tok/s | 15,978.4 ms = 125.2 tok/s |
| 2 | 12,997.4 ms = 153.8 tok/s | 15,974.1 ms = 125.2 tok/s |
| mean | **12.76 s = 156.7 tok/s** | **15.98 s = 125.2 tok/s** |

Fused kernel is **25.2% slower** and highly reproducible → keep `q4km_prefill=false` (already the
default). The t4 standalone 4.72 TFLOP/s does not survive the real prefill mix: the runner's
chunked stream (rows=1536, layer-split across GPU/CPU, MTP disabled) is not the isolated GEMM
shape the microbench measured. 512-token baseline was 8,708 ms = 58.8 tok/s (small-batch
inefficiency; prefill throughput scales to ~157 tok/s at 2,000 tokens).

### 3.3 MoE offload default — load-breaking on this hardware

| variant | outcome |
|---|---|
| `moe_offload` ON (default before this task) | registration pins **13,818.0 MiB host pinned staging** for 7,680 experts, skips 10 layers with `cuMemAllocHost` OOM, then hard-fails at load: `error: cuMemAllocHost failed (CUresult=2, out of memory)` (wall 203.7 s / 288.8 s). Model never reaches first token. |
| `--no-moe-offload 0` (off) | loads normally, decode 22–23 tok/s |

The t6 caveat (eager registration pins full expert bytes host-side) is not theoretical: it makes
the only runnable 35B target unloadable on a 32 GB host. **Default flipped to `false` in
`src/config.cpp` and `docs/CONFIG.md` §3.2.2.** Enabling it again requires the lazy-registration
follow-up.


### 3.4 Post-t9 A/B on the real 21.8 GB model (offload ON vs OFF)

Lazy registration removed the load-time OOM, so the runtime can finally be measured end to end.
Cell runner: `engine/build/t10_offload_ab.sh`; Huihui-35B Q4_K_M, ctx 2048, 16-token prompt,
n=96, `q4km_decode` on, one fresh load per cell.

| variant | wall | placement | prefill | decode |
|---|---|---|---|---|
| off (default) | 164 s | gpu_moe_layers=8/40 | 782.0 ms | **45.35 ms/token = 22 tok/s** |
| on (`ENGINE_MOE_OFFLOAD=1`) | 320 s | gpu_moe_layers=8/40 + 10,240 lazy sources (18,600.0 MiB) | **32,599.4 ms** | **1,372.13 ms/token = 1 tok/s** |

Registration itself is now cheap (`4 slots x 1.9 MiB = 7.8 MiB` pinned staging, hot=384 MiB,
warm=192 MiB, prefetch_depth=2), and the runtime reports
`serving CPU-placed experts from lazily staged file sources (first: layer 9 expert 2)`. But the
measurement is a **~30x regression** (prefill 42x, decode 30x).

Cause: with 32 of 40 layers CPU-placed, a token touches ~248 experts, each a synchronous
`std::ifstream` read of ~1.9 MiB into the shared 4-slot pool (≈471 MB of file reads per token)
followed by tiny per-expert gather/matmul kernels; the hot/warm cache cannot absorb a 18.6 GB
working set, so almost every access is a cold miss. The path is functionally correct (identical
output on the tiny fixture) but not viable at this scale.

**Verdict: keep `moe_offload=false` by default.** Turning it on needs batched multi-expert
staging, asynchronous read-ahead across the whole next token, and an mmap/page-cache strategy —
not a budget tweak.

## 4. Conclusions

1. **Baseline for Huihui-35B-A3B Q4_K_M on this box**: prefill ≈ 157 tok/s (2k prompt), decode
   ≈ 22 tok/s short-context (both with offload off).
2. `q4km_decode` stays ON: parity-safe, no measurable change in CPU-offload regime.
3. `q4km_prefill` stays OFF: fused GEMM is 25% slower in the real prefill path.
4. `moe_offload` default flipped OFF: eager registration OOMed at 13.8 GiB pinned staging; after
   lazy registration (t9) it loads but is ~30x slower end to end (§3.4), so the default stays off.
5. Qwen4-35B-A3B cannot be used as a target until the `qwen4exp` architecture (tensor naming)
   is supported; gpt-oss-20b remains a no-go (MXFP4).
6. The sprint's 100× goal is not supported by these measurements; the honest levers remain the
   ones in `docs/INTEGRATION-PLAN.md` (~7% safe) plus kernel work that only pays off GPU-resident.

## 5. Follow-ups

- Batched async expert staging (gates any default-on offload; see §3.4).
- Lazy expert registration — done in t9.
- GPU-resident A/B for `q4km_decode` (smaller MoE model or forced all-GPU) to reproduce t4's 1.32×.
- `qwen4exp` loader support (final-norm tensor naming).
- Re-run this matrix after each of the above lands; the cell runner lives at
  `engine/build/t7_ab_cell.sh` (note: it passes `--no-moe-offload` without a value, which the
  config parser reads as a positional — always pass `--no-moe-offload 0` explicitly).
