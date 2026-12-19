# Qwen4-35B-A3B (qwen4exp) 移植报告 — 2026-12-19

模型：`D:\qwen4-test\trunk40-UD-IQ4_XS.gguf`（18.55 GiB，40 层，hidden 2048，
256 专家 top-8 + 1 shared，FFN 512）+ PLE 表
`Qwen4-35B-A3B-UD-Q4_K_XL-shard2.gguf`（`per_layer_token_embd.weight`，160003584×128，
IQ4_NL，从原分片复制到 `D:\qwen4-test`）。

## 结论

- qwen4exp 架构已能加载并生成：`engine info` 通过、`engine run` 可跑、greedy 输出正常。
- 数值：与 HuggingFace transformers 的 Qwen4Exp 参考实现逐层对齐（layer0 GDN、layer3
  QSA+indexer、PLE、HC、final mixer 均 ≤1e-6 级一致），整条 pipeline greedy 与 HF 一致。
- **与 strata 0.1.83 `--serve` 参考不一致**（见 §4），这是未关闭的实验缺口，不能当作已对齐。
- **算力现状以 CPU 为主**：18.55 GiB 的模型在 12 GiB 的 RTX 3060 上只能放 8–14 层 MoE
  的专家在显存，其余 26–32 层的专家走 CPU 专家离载路径（见 §3）。这是当前 decode 仅
  ~5 tok/s 的直接原因，也是这一版移植的硬边界。
- **热/冷专家 pin（后续，见 `QWEN4EXP-HOT-PIN.md`）**：把每层 top-N 高频专家放 GPU、
  其余留在主机内存；pin48/64 约 148–150 ms/token，比默认 auto 197 ms/token 快约 1.33×。
  同时修了一个 qwen4exp prefill 的确定性缺陷（`gd_norm_qk` 的 atomicAdd 归约）。

## 1. 实现（新增/修改）

| 文件 | 内容 |
|---|---|
| `include/engine/qwen4_kernels.h` | CUDA 源：`hc_group_rms / hc_mix / hc_down / hc_up / hc_inject`、PLE gate + 9 行 conv state、indexer score/topk、`k_attn_sparse` |
| `src/qwen4exp.cpp` | `load_qwen4exp` 权重加载 + `run_qwen4exp_pipeline` 前向 |
| `include/engine/ir.h` / `src/ir.cpp` | qwen4exp 元数据解析与校验（hyper-connection、PLE、indexer、recurrent_layers/compress_ratios） |
| `src/config.cpp` | `ple_table_file`（`--ple-table-file` / `ENGINE_PLE_TABLE_FILE`，自动探测 shard2）、`q4_sparse_min_ctx`（`ENGINE_Q4_SPARSE_MIN_CTX` 默认 2051） |
| `src/runner.cpp` | 加载/前向接线（load_weights / run_layer_body / run_pipeline / 源拼接 / 句柄） |
| `include/engine/quant_iq.h` + `src/quant_iq.cpp` | IQ4_XS（136B/256 值）与 IQ4_NL（18B/32 值）CPU 反量化；`tests/test_quant_iq.cpp` 70737 checks |
| `src/cpu_matvec.cpp` | IQ4_XS / IQ4_NL 的 `qk_of` / `dequant_block` 分派 |
| `build.sh` | SRC 增加 `src/qwen4exp.cpp`、`src/quant_iq.cpp`；接线新测试 |

规格文档：`docs/design/qwen4exp-port-spec.md`；strata 参考数据：`docs/design/ref-qwen4/`。

## 2. 验证（engine == HF）

- `engine info`：qwen4exp 架构被接受（此前以 “unsupported quant type(s): IQ4_XS” 拒绝）。
- 逐层：`build/q4ref.py`、`hf_layer_dbg.py` 等脚本对比 layer0 GDN、layer3 QSA+indexer、
  PLE、HC（4 stream）、final mixer，均 ≤1e-6 级。
- greedy（`--ids 760 --n 4`）：`220 3296 14 14`。
- 已知小缺口：`ENGINE_Q4_DBG=1` 的 dump 会写 `q4dump_*`；`--deterministic=off` 可切最快内核。

## 3. 算力：CPU vs CUDA（重点）

本机 RTX 3060 12 GiB，跑该模型前可用显存约 11.2–11.7 GiB；模型权重 18.54 GiB
（fixed 2.23 GiB + experts 16.25 GiB）。

- 默认 auto placement：prefill stream reserve 2.1 GiB → `gpu_moe_layers=8/40`（8 层专家在
  GPU，32 层在 CPU）。日志：`[placement] gpu_moe_layers=8/40 (auto)`。
- `ENGINE_PREFILL_STREAM_GPU=off` + `--gpu-layers 14`：adaptive 降到 **13/40**（余 1125 MiB
  触发 VRAM margin 警告），decode 反而更慢（186 ms/token；8 层时 189 ms/token 左右）。
- 实测（`--n 4 --ctx 64`）：prefill ≈ 308–319 ms；decode ≈ 186–191 ms/token ≈ **5 tok/s**。
  `ENGINE_PREFILL_STREAM_GPU=off` + 13 GPU 层结果同。日志 `build/q4_run14.log`。
- 结论：qwen4exp 移植当前是“**GPU 放不下的专家走 CPU 专家离载**”的混合路径；CPU
  IQ4_XS 反量化/dequant-GEMV 是主耗时。要“全力 CUDA”，需要更小的量化（或更小的模型/
  更大的卡），或者把专家流式（moe_offload）路径对 qwen4exp 打通——本版未做。
- 其它注意：`[ctx]` 预算把 prefill chunk 从 64 降到 32 行（VRAM 紧）；`[vram] ERROR`
  仅警告不终止。

## 4. 未关闭：与 strata 参考不一致

strata 0.1.83 `--serve`（无 loop 适配器）参考：prefix1 `[760]` top1=2614（−2.707）；
我们与 HF 都是 top1=220（−2.962）。prefix1–4 top1：我们 `220, 3296, 6511, 19813`
vs 参考 `2614, 3177, 279, 369`。

已排除：loop 适配器（无 loop 仍 2614）、`STRATA_SM86_PERF=0`、`STRATA_GDN_KEYHEAD=0/1`、
BOS（248044/248045 乱码）、V 头布局（tiled kh=h%16 为默认 → 220；grouped h//2 → 279，
本机 `ENGINE_Q4_GROUPED_HEADS=1` 可切，两者都不等于 2614）。
可能方向：strata 的 pack/`--native-dense-gguf` 与 GGUF 权重量化来源不一致；
strata `--spec 2` 的推测解码路径改变了 greedy 行为。尚未证实。
（strata logprobs 本身逐位不可复现，漂移 ~0.15 nats，不能做 bit-exact 断言。）

## 5. 复现命令

```
build\engine.exe info "D:\qwen4-test\trunk40-UD-IQ4_XS.gguf"
build\engine.exe run "D:\qwen4-test\trunk40-UD-IQ4_XS.gguf" --ids 760 --n 4 --ctx 64 --no-interactive
set ENGINE_PREFILL_STREAM_GPU=off && build\engine.exe run ... --gpu-layers 14 ...
build\test_quant_iq.exe
```
