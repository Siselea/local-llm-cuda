# Qwen4-35B-A3B (`qwen4exp`) — engine port specification

Status: architecture spec only. No engine source was changed for this document.
It is the math/IR contract for adding `qwen4exp` to the local-llm-cuda engine.
The loader-specific gaps already written by the t10 work are in
[`qwen4exp-loader-gaps.md`](qwen4exp-loader-gaps.md); that document records the
"no `output_norm.weight`" failure and the generic final-norm resolver. This one
defines what the math actually is.

## 0. Sources, model files, conventions

Sources (all read, line numbers are from the installed copies):

* HF reference: `transformers/models/qwen4_exp/modeling_qwen4_exp.py` (2599 lines) and
  `configuration_qwen4_exp.py`. Citations `modeling_qwen4_exp.py:NNN` below.
* Strata converter: `D:\starata\Strata\control\third_party\strata-gguf-py\converter\conversion\qwen4exp.py`
  and `qwen.py` (`_LinearAttentionVReorderBase`, `_Qwen35MRopeMixin`).
* Split tool: `D:\starata\Strata\control\tools\qwen4_split_gguf.py` (made `trunk40-UD-IQ4_XS.gguf`
  from the published Unsloth `00001-of-00002`: removes `blk.40.*`, cuts the 41→40 layer arrays,
  splits the llama.cpp merged tensors, drops `per_layer_token_embd.weight`; 1021 tensors remain).
* Files used for verification:
  * trunk: `D:\stratamodle\models\qwen4-35b-a3b\trunk40-UD-IQ4_XS.gguf`, 19,922,402,432 B.
  * PLE n-gram table: `D:\stratamodle\models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`,
    11,520,258,240 B = 192-byte header + 160003584 rows × 72 B; `split.no=1`, `split.count=2`,
    `split.tensors.count=912`, contains only `per_layer_token_embd.weight` (IQ4_NL).
  * Header scans: `engine/build/_dump_meta.py`, `_dump_shapes.py`, `_chk*.py`; `engine/build/scan_shard2.py`
    is the reference for scanning the incomplete shard without `gguf.GGUFReader` (that reader fails when
    shard 1 is missing).

Conventions:

* `block index` b is **0-based** (0..39); HF `layer_idx` is the same 0-based index. GGUF `blk.N.` uses N.
* GGUF shapes below are in GGUF `ne` order: `ne[0]` is the contiguous/fastest dim. For a linear weight
  `[n_in, n_out]` this is the in-memory matrix with `n_out` rows of `n_in` contiguous values, i.e.
  `y[t,o] = sum_i x[t,i] * W[o,i]`; HF `nn.Linear.weight` is `[n_out, n_in]` and identical. The engine's
  `matmul(qt, T, x, y)` and `load_qtensor` already follow this for qwen35.
* `n_experts` tensor shapes `[n_in, n_out, E]` have the expert dim last (`ne[2]`), one slab per expert.
* RMSNorm weights in GGUF are **already `(1 + weight_hf)`** where HF computes `norm(x) * (1 + weight)`.
  Converter: `qwen.py:401-402` adds +1 to every name ending `norm.weight` except
  `linear_attn.norm.weight`, and `qwen4exp.py:133-136` adds +1 to `ple.norm_key/norm_query/norm_conv`
  and `indexer.q_layernorm/k_layernorm` (the latter are `indexer.q_norm` / `indexer.k_norm` in GGUF).
  Measured in the file: `attn_q_norm` mean 1.297, `indexer.q_norm/k_norm` 1.14/1.12,
  `blk.0.hc_attn_norm` 0.94, `ple_norm_key` 0.92; `ssm_norm.weight` (RMSNormGated, init 1, excluded
  from +1) mean 0.95. So the engine multiplies by the loaded weight directly everywhere, no +1.
* All elementwise/reduction math is f32 (HF computes norms, softmax, gating in f32). The engine already
  does this for qwen35.
* `silu(x) = x*sigmoid(x)`; `sigmoid` is the logistic function.

## 1. Dimensions, metadata, tensor inventory

### 1.1 Constants

| Symbol | Value | Where |
|---|---|---|
| V | 248320 | tokenizer.ggml.tokens len |
| H (hidden) | 2048 | `embedding_length` |
| L (blocks) | 40 | `block_count` |
| HC (hyper-connection count) | 4 | `hyper_connection.count` |
| HCW = HC*H | 8192 | derived |
| LR (hc low rank) | 256 | `hyper_connection.low_rank` |
| E (experts) | 256 | `expert_count` |
| U (used experts) | 8 | `expert_used_count` |
| Ie (expert ffn) | 512 | `expert_feed_forward_length` |
| Is (shared ffn) | 512 | `expert_shared_feed_forward_length` |
| eps | 1e-6 | `attention.layer_norm_rms_epsilon` |
| n_full | 10 | blocks b with b%4==3: 3,7,11,15,19,23,27,31,35,39 (`recurrent_layers[b]==false`) |
| n_linear | 30 | the rest (`recurrent_layers[b]==true`) |
| Hq / Hkv | 16 / 2 | `attention.head_count` / `attention.head_count_kv` |
| D (head dim) | 256 | `attention.key_length` = `attention.value_length` |
| Qfull dim = Hq*2D | 8192 | q+gate fused per head |
| rd (rotary dim) | 64 | `rope.dimension_count` (=256*0.25) |
| rope base | 1e7 | `rope.freq_base` |
| mrope sections | [11,11,10,0] | `rope.dimension_sections` (only matters for images; text-only is plain RoPE, §4.2) |
| Lk / Lv | 16 / 32 | `ssm.group_count` / `ssm.time_step_rank` |
| KD / DV | 128 / 128 | `ssm.state_size`; `value_head_dim = inner_size / time_step_rank` |
| key_dim / value_dim | 2048 / 4096 | Lk*KD / Lv*DV |
| C = conv_dim | 8192 | 2*key_dim + value_dim; `ssm.inner_size` = 4096 |
| K (conv kernel) | 4 | `ssm.conv_kernel` (fixed) |
| QSA heads (q) / kv | 4 / 1 | `attention.indexer.head_count` (kv fixed 1 in HF validation) |
| QSA head dim | 128 | `attention.indexer.key_length` |
| QSA budget (`top_k`) | 2048 | `attention.indexer.top_k` |
| QSA compress ratio | 4 | `attention.compress_ratios[b]` for full layers (0 for linear) |
| QSA block_topk | 512 | budget / ratio (`modeling_qwen4_exp.py:676`, not stored) |
| QSA list width | 2051 | budget + ratio - 1 (HF `selected_token_indices` last dim) |
| PLE layer | 1 | `ple.layers=[1]` — **0-based block index** (the 2nd block); see §6.1 |
| PLE ngram / heads | 3 / 8 | `ple.ngram_size`, `ple.heads_per_ngram` |
| PLE hash heads | 16 | (ngram-1)*heads_per_ngram; 8 for bigram + 8 for trigram |
| PLE row width | 128 | `embedding_length_per_layer_input` (per-head width, NOT 2048) |
| PLE table rows | 160003584 | sum(head_vocab_sizes)=160003086 padded to multiple of 512 |
| PLE conv | k=4, dilation=3 | `ple.conv_kernel`; dilation = ngram_size (HF `modeling...:1194`) |
| PLE conv state | 9×8192 | (k-1)*dilation |
| PLE eos / image id | 248044 / 248056 | `ple.eos_token_id`, `ple.image_token_id`; text-only uses only eos |
| context_length | 1048576 | `context_length` (HF `max_position_embeddings` is 32768 — memory planning must clamp) |
| final logits | 248320 | `output.weight` [2048,248320], no final RMSNorm (§3.4) |

`config.json` is not present in the model directory. The installed HF `configuration_qwen4_exp.py`
has defaults `num_experts=512`, `num_experts_per_tok=10`, `hc_lowrank=320`, `ngram_vocab_size_base=20M`,
`make_ngram_vocab_size_divisible_by=128`; the GGUF values above (256 / 8 / 256 / first head 10000019 /
divisor 512) are the checkpoint's real values and are authoritative. (`num_experts_per_tok` default is
10 but `expert_used_count` is 8.)

### 1.2 GGUF metadata keys (qwen4exp.*) → meaning

| GGUF key | Observed | Meaning |
|---|---|---|
| `general.architecture` | `qwen4exp` | arch; add to IR supported list |
| `block_count` | 40 | L |
| `context_length` | 1048576 | training/context limit; clamp for KV allocation |
| `embedding_length` | 2048 | H |
| `attention.head_count`, `attention.head_count_kv` | 16, 2 | Hq, Hkv |
| `attention.key_length`, `attention.value_length` | 256, 256 | D (head dim; value = key) |
| `rope.freq_base`, `rope.dimension_count` | 1e7, 64 | partial RoPE on first 64 of D |
| `rope.dimension_sections` | [11,11,10,0] | mrope; unused for text-only |
| `attention.layer_norm_rms_epsilon` | 1e-6 | eps |
| `expert_count`, `expert_used_count` | 256, 8 | E, U |
| `expert_feed_forward_length`, `expert_shared_feed_forward_length` | 512, 512 | Ie, Is |
| `ssm.conv_kernel`, `ssm.state_size` | 4, 128 | K, KD/DV |
| `ssm.group_count`, `ssm.time_step_rank`, `ssm.inner_size` | 16, 32, 4096 | Lk, Lv, value_dim |
| `full_attention_interval` | 4 | fallback layer-kind rule: full when (b+1)%4==0 |
| `attention.recurrent_layers` | 40 bools `[T,T,T,F,...]` | per-block: true = linear (GDN), false = full attention. Authoritative over the interval. |
| `attention.compress_ratios` | 40 ints: 4 at full layers, 0 at linear | QSA compress ratio per block |
| `hyper_connection.count`, `hyper_connection.low_rank` | 4, 256 | HC, LR |
| `attention.indexer.head_count`, `attention.indexer.key_length`, `attention.indexer.top_k` | 4, 128, 2048 | QSA q heads, head dim, token budget |
| `ple.layers` | [1] | 0-based block indices with PLE (converter subtracts 1 from HF's 1-based `ple_layer_ids`) |
| `ple.ngram_size`, `ple.heads_per_ngram` | 3, 8 | n-gram order, heads per order |
| `ple.conv_kernel` | 4 | PLE short conv kernel (dilation = ngram_size = 3) |
| `ple.eos_token_id`, `ple.image_token_id` | 248044, 248056 | PLE hash reset token; image id unused text-only |
| `embedding_length_per_layer_input` | 128 | PLE **row** width (per hash head) |
| `ple.layer_multipliers` | 3 × int64: 23703573157769, 20109073645365, 8052911324071 | ngram hash multipliers M0,M1,M2 |
| `ple.head_offsets` | 16 int64 prefix sums: 0,10000019,20000098,30000201,40000322,50000461,60000602,70000771,80000960,90001183,100001412,110001659,120001912,130002173,140002444,150002747 | start row of each hash head in the table |
| `ple.head_vocab_sizes` | 16 ints: 10000019,10000079,10000103,10000121,10000139,10000141,10000169,10000189,10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339 | primes; sum 160003086; offsets are their prefix sums (verified) |

Keys that do **not** exist (code must not require them): `output_norm.weight`,
`blk.N.attn_norm.weight`, `blk.N.post_attention_norm.weight`, `attention.sliding_window`,
`expert_weights_norm`, `nextn_predict_layers` (removed by the split), `split.*` (removed), any dense
`ffn_gate/up/down.weight` (all 40 blocks are MoE).

### 1.3 Tensor inventory and shapes

Per **linear** block b (30 blocks, b%4 != 3), prefix `blk.b.`:

| tensor | GGUF type | GGUF shape | role |
|---|---|---|---|
| `hc_attn_norm.weight` | F32 | [8192] | GatedResidual hc_norm for the attention branch (group RMS, group=2048) |
| `hc_attn_down.weight` | Q8_0 | [8192,256] | mixer W_down (8192→256), no bias |
| `hc_attn_up.weight` | Q6_K | [256,8192] | mixer W_up (256→8192), no bias |
| `hc_attn_inject.weight` | Q8_0 | [8192,4] | inject W (8192→4), no bias |
| `hc_ffn_norm/down/up/inject.weight` | same | same | same for the FFN branch |
| `attn_qkv.weight` | Q5_K | [2048,8192] | GDN in_proj: output rows `[q 2048 | k 2048 | v 4096]` (q,k: 16 heads×128; v: 32×128 tiled, §5.2) |
| `attn_gate.weight` | Q5_K | [2048,4096] | GDN z gate (`in_proj_z`), 32×128 tiled |
| `ssm_alpha.weight` | Q8_0 | [2048,32] | GDN a = in_proj_a (32 value heads, tiled) |
| `ssm_beta.weight` | Q8_0 | [2048,32] | GDN b = in_proj_b (32 value heads, tiled) |
| `ssm_conv1d.weight` | F32 | [4,8192] | depthwise causal conv, per channel 4 taps `w[c*4+k]`, k=0 oldest |
| `ssm_dt.bias` | F32 | [32] | dt_bias (per value head) |
| `ssm_a` | F32 | [32] | **−A** (i.e. `-exp(A_log)`); all values negative |
| `ssm_norm.weight` | F32 | [128] | RMSNormGated weight (init 1, plain multiply; per DV) |
| `ssm_out.weight` | Q8_0 | [4096,2048] | out_proj (V columns tiled), no bias |
| `ffn_gate_inp.weight` | F32 | [2048,256] | router weight (256×2048) |
| `ffn_gate_inp_shexp.weight` | F32 | [2048] | shared-expert sigmoid gate vector |
| `ffn_gate_exps.weight` | IQ4_XS | [2048,512,256] | routed expert gate, per expert [512,2048] |
| `ffn_up_exps.weight` | IQ4_XS | [2048,512,256] | routed expert up |
| `ffn_down_exps.weight` | Q4_K | [512,2048,256] | routed expert down, per expert [2048,512] row = out 2048 |
| `ffn_gate_shexp.weight` | Q8_0 | [2048,512] | shared expert gate |
| `ffn_up_shexp.weight` | Q8_0 | [2048,512] | shared expert up |
| `ffn_down_shexp.weight` | Q8_0 | [512,2048] | shared expert down |

Per **full-attention** block b (10 blocks, b%4 == 3): the same `hc_*`, `ffn_*` set plus, instead
of the `ssm_*`/`attn_qkv`/`attn_gate` set:

| tensor | GGUF type | GGUF shape | role |
|---|---|---|---|
| `attn_q.weight` | Q8_0 | [2048,8192] | q_proj, output dims = 16 heads × [q(256) | gate(256)]; per-head interleaved (same layout the engine's `k_q35split_` handles). **There is no `attn_gate` on full blocks.** |
| `attn_k.weight` | Q8_0 | [2048,512] | k_proj: 2 kv heads × 256 |
| `attn_v.weight` | Q8_0 | [2048,512] | v_proj: 2 kv heads × 256 |
| `attn_output.weight` | Q8_0 | [4096,2048] | o_proj, input = 16×256 |
| `attn_q_norm.weight` | F32 | [256] | per-head q RMSNorm over D (plain weight) |
| `attn_k_norm.weight` | F32 | [256] | per-kv-head k RMSNorm over D |
| `indexer.q_proj.weight` | **BF16** | [2048,512] | QSA q projection, 4 heads × 128 |
| `indexer.k_proj.weight` | **BF16** | [2048,128] | QSA shared k projection, 1×128 |
| `indexer.q_norm.weight` | F32 | [128] | QSA q RMSNorm (HF `indexer.q_layernorm`, +1 folded) |
| `indexer.k_norm.weight` | F32 | [128] | QSA k RMSNorm (HF `indexer.k_layernorm`, +1 folded) |

Block 1 additionally (PLE is applied only here; `ple.layers=[1]`):

| tensor | GGUF type | GGUF shape | role |
|---|---|---|---|
| `blk.1.ple_key.weight` | BF16 | [2048,8192] | PLE key proj (e → 8192 = 4 streams×2048) |
| `blk.1.ple_value.weight` | BF16 | [2048,2048] | PLE value proj (e → 2048) |
| `blk.1.ple_conv1d.weight` | F16 | [4,8192] | PLE depthwise conv, per channel 4 taps (dilation 3) |
| `blk.1.ple_norm_key.weight` | F32 | [8192] | group RMS (group 2048), +1 folded |
| `blk.1.ple_norm_query.weight` | F32 | [8192] | group RMS (group 2048), +1 folded |
| `blk.1.ple_norm_conv.weight` | F32 | [8192] | group RMS (group 2048), +1 folded |

Global tensors (not under `blk.`):

| tensor | GGUF type | GGUF shape | role |
|---|---|---|---|
| `token_embd.weight` | Q5_K | [2048,248320] | token embedding (rows = token id) |
| `output.weight` | Q6_K | [2048,248320] | lm_head; separate from token_embd (not tied) |
| `output_hc_norm.weight` | F32 | [8192] | final hyper-connection mixer hc_norm (group 2048) |
| `output_hc_down.weight` | Q8_0 | [8192,256] | final mixer W_down |
| `output_hc_up.weight` | Q8_0 | [256,8192] | final mixer W_up (per-layer hc_*_up are Q6_K; this one is Q8_0) |

Second file:

| tensor | type | shape | note |
|---|---|---|---|
| `per_layer_token_embd.weight` | IQ4_NL (type 20) | ne [128, 160003584] | rows of 128 = 4 IQ4_NL blocks (4×18=72 B/row); only tensor in shard2; rows ≥160003086 are padding; read row-wise on demand (§6.3) |

## 2. Top-level dataflow

```
tokens[0..T) at absolute positions p = start_pos + t
x_t        = token_embd[tokens_t]                                  # [T,2048], Q5_K lookup
h_t        = x_t repeated 4 times                                  # [T,8192] = [t][stream s][d]
             (layout h[t, s*2048 + d] = x[t, d]; HF repeat(1,1,hc_count) L1474)

for b = 0..39:
    if b == 1: h = h + PLE(h, token-history, PLE state)            # §6
    h = h + HC_inject( n_attn( HC_mix(h, hc_attn_*) ), hc_attn_inject )   # §3, §4/§5
    h = h + HC_inject( n_ffn ( HC_mix(h, hc_ffn_* ) ), hc_ffn_inject )    # §3, §7
m = HC_final(h)                                                    # [T,2048], §3.4
logits = m @ output.weight^T                                       # [T,248320]
```

with `n_attn` = QSA full attention for b%4==3, GatedDeltaNet otherwise; `n_ffn` = MoE for all blocks.
HF decoder order: PLE (optional) → attention HC → attention branch → inject → FFN HC → FFN branch →
inject (`modeling_qwen4_exp.py:1252-1304`). No other norms (no final norm) and no biases.

## 3. Hyper-connections (GatedResidual, `modeling_qwen4_exp.py:995-1023`)

`h` is always the raw hyper state `[T, HC, H]` (flattened `[T, 8192]`, stream-major). The residual
stream is **never** normalized in place; HC only reads a normalized copy.

### 3.1 Group RMSNorm `GRMS(x; w)` (H=2048 per group)

For every token t and stream s (group size = H = 2048, 4 groups, eps = 1e-6):

```
y[t,s,d] = x[t,s,d] * rsqrt( mean_{d'=0..2047} x[t,s,d']^2 + eps ) * w[s*2048 + d]
```

`w` has 8192 entries (one 2048-slice per stream). This is `Qwen4ExpTextRMSNorm(group_size=hidden_size)`
(`modeling...:143-166`), used by `hc_*_norm`, `output_hc_norm`, and the PLE `norm_key/query/conv`.
Weights are already `(1+w_hf)`: **plain multiply, no +1**. Reduction and rsqrt in f32.

### 3.2 HC mixer (`GatedResidual` with `block_inject_weight`, HF L998-1011)

Per token, for a branch with weights `(Wn [8192], Wd [8192,256], Wu [256,8192], Wi [8192,4])`
(the names map to `hc_attn_*` or `hc_ffn_*` or the `output_hc_*` final mixer):

```
hn    = GRMS(h; Wn)                            # [4,2048]
u     = Wd^T hn                                # [256]     (GGUF [8192,256] → y = hn·Wd_mem^T)
a     = silu( u / 4 )                          # divide by hc_count BEFORE silu  (L1001)
m     = Wu^T a                                 # [8192]
mw    = sigmoid(m)                             # [4,2048]  (L1004)
mixed = mean_s( mw[s] * hn[s] )                # [2048]    (L1006: .mean(dim=-2) → /4)
inj   = 2 * sigmoid( Wi^T hn / 4 )             # [4]       (L1010: 2*sigmoid(inject/4))
```

Note the exact order: `silu(u/hc_count)` (not `silu(u)/hc_count`), and for the inject weights the
`/4` is inside the sigmoid and the `*2` is outside. There are no biases anywhere. `mixed` is what
the attention/FFN branch consumes (concatenated last dim order s=0..3, each 2048).

### 3.3 Residual update (HF L1296-1297 / L1302-1303)

After the branch produces `y [T,2048]`:

```
h'[t, s, d] = h[t, s, d] + inj[t, s] * y[t, d]        for s=0..3, d=0..2047
```

`h` here is the raw (unnormalized) hyper state. `y` is added to all four streams, each scaled by its
own injection scalar. Injection values are in (0, 2).

### 3.4 Final mixer and lm_head (HF L1487, `use_combine=False`; L995-1011)

Same as §3.2 but with `Wn=output_hc_norm`, `Wd=output_hc_down`, `Wu=output_hc_up` and **no inject**:

```
hn    = GRMS(h; output_hc_norm)
m     = sigmoid( output_hc_up^T · silu( output_hc_down^T · hn / 4 ) )
mixed = mean_s( m[s] * hn[s] )                 # [T,2048]
logits = mixed @ output.weight^T               # [T,248320]
```

There is no other final RMSNorm, no bias, no scaling. `output_hc_norm` is not a hidden-sized norm
(it has 8192 entries): the generic final-norm resolver must not pick it and the
`rms_raw(x_, w_final_norm_)` step in `run_pipeline` (`runner.cpp:3419-3423`) must be replaced by the
final mixer for qwen4exp.

## 4. Full attention layers (QSA indexer + main attention)

Applies to b ∈ {3,7,11,15,19,23,27,31,35,39} (`attention.recurrent_layers[b] == false`,
compress_ratios[b] = 4). Input is `mixed [T,2048]` from the attention HC mixer; no pre-norm.

### 4.1 RoPE (partial, text-only = plain; HF L76-140, L620-662)

- `rd = 64`, base = 1e7, `inv_freq[i] = base^(-2i/64)` for i=0..31 (32 frequencies).
- For absolute position `t` (0-based): `c_i = cos(t*inv_freq[i])`, `s_i = sin(t*inv_freq[i])`.
- HF builds `cos = [c_0..c_31, c_0..c_31]`, `sin = [s_0..s_31, s_0..s_31]` (the `cat(freqs, freqs)`
  in L139-140; `recomposition_frequencies` only substitutes H/W text-position frequencies, which are
  identical to T for text). `rotate_half` pairs dim `i` with dim `i+32`. Therefore on a vector `x`
  of head dim 256 (or a 128-dim indexer vector), for i=0..31:

```
y[i]      = x[i]   * c_i - x[i+32] * s_i
y[i+32]   = x[i+32]* c_i + x[i]   * s_i
y[j]      = x[j]                      for j >= 64 (untouched)
```

- Applied to: main attention per-head q and per-kv-head k (first 64 of 256); indexer q (first 64 of
  128); indexer block keys (first 64 of 128) using the block's **first token position** 4j.
- q/k are rotated **before** being written to the main KV cache. Indexer raw keys are cached raw
  (no norm, no rotation); block keys are derived later from the raw cache (§4.3).
- Existing engine `k_ropestrided_` with `rope_dim=ir_.attn.rope_dim` (64) implements the same layout
  for qwen35; reuse (frequency table must be the 64-dim partial table, not a full-D table).
- mrope (`rope.dimension_sections=[11,11,10,0]`) is only relevant with image positions; for
  text-only all three position axes equal the token position, so plain RoPE above is exact. Do not
  implement 3-axis mrope in v1.

### 4.2 QSA indexer — complete algorithm (`Qwen4ExpTextQSAIndexer`, HF L665-771)

State per full-attention layer: `indexer_k_cache [n_ctx, 128]` f32 = raw per-token indexer keys for
all positions seen so far (HF stores `raw_keys` in the paged cache via `update_indexer`, L706-709).
Geometry: `H_qi=4`, `D_qi=128`, shared single key head, `compress_ratio=4`, `block_topk=512`,
token budget `top_k=2048`, per-query selected-index list width `2051`.

Per call with input `h [T,2048]` and absolute positions `p_t = start_pos + t`:

1. **Projections** (HF `index_qk_proj` split into q and k):
   * `q_raw = h @ indexer.q_proj^T` → [T, 4, 128] (GGUF [2048,512], rows of 4 heads).
   * `k_raw = h @ indexer.k_proj^T` → [T, 128] (GGUF [2048,128]).
2. **q post-processing**: per (t, head) RMSNorm over 128 with `indexer.q_norm` (eps 1e-6, plain
   weight), then RoPE on first 64 dims at position `p_t`.
3. **Append raw keys**: `indexer_k_cache[p_t] = k_raw[t]` (raw: no norm, no rope) for all t.
   The full key sequence is `Kraw[0..p_last]`.
4. **Per query token t at absolute position p** (independent per query):
   * visible set = all keys with absolute index `0..p` (causal; same when a prefix cache is used).
   * `nb = floor((p+1)/4)` complete blocks. Block j (j=0..nb-1) covers positions
     `[4j, 4j+1, 4j+2, 4j+3]`. The incomplete tail is positions `[4*nb .. p]` (0..3 tokens).
   * **Block key** for block j:
     `pooled_j = (1/4) * sum_{i=4j}^{4j+3} Kraw[i]` (f32 mean; HF casts to raw dtype after the mean),
     then RMSNorm over 128 with `indexer.k_norm`, then RoPE at position **4j** (block start).
     Block keys are shared by all queries (compute once per step for j < max nb).
   * **Block score** (f32):
     `s_j = (1/sqrt(128)) * sum_{head=0..3} relu( q_t[head] · Kb_j )`.
     (HF L744-747: matmul q[4,128]×Kb[nb,128]^T → [4,nb] → transpose [nb,4] → relu → sum(-1) →
     /sqrt(index_head_dim).)
   * **Select top-k blocks**: k = min(512, nb) blocks with largest `s_j` (ties unspecified; the result
     is used as a set). If nb ≤ 512 this selects **all** complete blocks.
   * **Selected token set** (per query, distinct positions, order irrelevant):
     `S(p) = union over selected blocks of {4j,4j+1,4j+2,4j+3}  ∪  {4*nb, ..., p}`.
     Size ≤ 512*4 + 3 = 2051. The tail is always included (so the current token is always visible
     when `p % 4 != 3`; when `p % 4 == 3` its complete block must be chosen by top-k).
   * HF writes these ids into `selected_token_indices[B,T,2051]` (padded −1, HF L754-756) and turns
     them into a per-query boolean mask `[B,1,T,kv_len]` (`selected_token_mask`, L758-771; float mask
     uses 0 / finfo.min). That mask is ANDed/added with the causal mask for the main attention only.
5. **Consequences / invariants**:
   * Top-k is **per query token**, not cross-token; block keys are shared across queries.
   * Indexer is **causal**: only positions 0..p take part (both in pooling and tail).
   * "compression" = mean-pooling of indexer keys into blocks for **scoring only**. Main attention K/V
     are the ordinary per-token K/V of the selected tokens, uncompressed.
   * For any query at absolute position `p ≤ 2050`, `nb = floor((p+1)/4) ≤ 512`, so top-k selects every
     complete block and the tail → `S(p) = {0..p}`: **QSA equals dense causal attention for all
     sequences with last position ≤ 2050**. The sparse path only differs when `p ≥ 2051`. This is a
     free correctness checkpoint for short tests (no indexer needed to validate the rest).
   * With a prefix cache the block partition stays aligned to absolute position 0; for chunk prefill
     query `p` the visible set is 0..p, not 0..start+chunk.

### 4.3 Main attention (HF `Qwen4ExpTextAttention`, L811-893)

1. **Q + gate**: `qfull = mixed @ attn_q^T` → [T,16,512] viewed per head as
   `[q_h(256) | gate_h(256)]` (HF L828-834: view `(-1, 2*head_dim)` then `chunk(2, -1)`; per head
   q is the first 256 and gate the second 256). There is no separate full-layer gate tensor.
2. `q_h = RMSNorm_256(q_h; attn_q_norm)`, `k_kv = RMSNorm_256(k_kv; attn_k_norm)`, v untouched.
   RMSNorm per head over 256, eps 1e-6, plain weights (no +1).
3. RoPE on q_h and k_kv (first 64 dims) at absolute positions p_t (same as §4.1).
4. Write k,v to the dense KV cache for this full layer (all positions; k rotated, v not).
5. GQA: query head h uses kv head `h // 8` (16/2; HF `repeat_kv`, L774-783). No learned mapping.
6. Scores for query t and key position j in `S(p_t)` only:
   `score[t,h,j] = (q_h[t] · k[j, h//8]) / 16` (scale = 1/sqrt(256)).
7. Softmax over j ∈ S(p_t) in f32 (mask = causal + indexer selected mask; selected tokens are
   already a subset of causal). There is no attention sink, no bias, no sliding window.
8. `out_h[t] = sum_{j in S} softmax_j * v[j, h//8]` → [T,16,256].
9. **Output gate**: `out_h *= sigmoid(gate_h)` elementwise over the 256 dims (HF L890, after
   reshaping back to head-major [T,16,256]).
10. `y = out.reshape(T,4096) @ attn_output^T` → [T,2048] (no bias). y goes to §3.3 injection.

### 4.4 Engine-side notes for attention

* Existing `run_q35_attn_attn` (`qwen35.cpp:696-784`) is the right template for steps 1-4 and 9-10:
  `attn_q [2048,8192]` → `q35_qfull_`; per-head `k_rms_` on q/k; `k_q35split_` splits per
  `(token, head)` into q and gate; `rope_part`; `kv_write_layer`; `k_q35gate_`. The `mixed` buffer is
  the projection input (no ln1 rms step) and there is no `k_add_` residual (handled by HC inject).
* New: the indexer (§4.2) and a sparse attention kernel over `S(p)` (the existing `run_attn`,
  `runner.cpp:1653`, is dense causal only and has no mask parameter). Simplest correct design: per
  query `t`, loop over the ≤2051 selected indices with online softmax, reading K/V cache entries
  (f16/quant) at those indices; GQA h//8. Decode (T=1) uses the same kernel. A dense-mask variant
  would need a `T×kv_len` mask; the compact index list (`int32 [T,2051]` + counts) is cheaper.
* QSA selection is data-dependent: do not capture it in a CUDA graph with fixed loop bounds in v1
  (or clamp loops to max 512 blocks / 2051 tokens).
* Extra cache: 10 layers × `n_ctx` × 128 × 4 B = 5.12 GB at 1M ctx (163 MB at 32K). Store f32 (HF raw
  keys are bf16, so f32 is at least as accurate); do not mix with the f16 K/V cache.
* Prefill cost note: block-score work is `T_queries × nb × 4 × 128` MACs per layer (at 4K context,
  `nb≈1024`, about 4.3 GFLOP per layer); the per-query top-k over nb=1024 candidates needs a GPU
  selection (radix/bitonic) or a one-block-per-query loop; budget accordingly.

## 5. GatedDeltaNet (linear) layers — 30 blocks, b%4 != 3

Input `x = mixed [T,2048]` (attention HC mixer output). HF `Qwen4ExpTextGatedDeltaNet` L456-617.

### 5.1 Tensor map

`attn_qkv [2048,8192]`, `attn_gate [2048,4096]`, `ssm_alpha [2048,32]`, `ssm_beta [2048,32]`,
`ssm_conv1d [4,8192]`, `ssm_dt.bias [32]`, `ssm_a [32]`, `ssm_norm [128]`, `ssm_out [4096,2048]`
(quants as in §1.3).

### 5.2 Forward (step by step; verified against HF)

1. `qkv = x @ attn_qkv^T` → [T,8192], split output rows `q = [0,2048)`, `k = [2048,4096)`,
   `v = [4096,8192)`; `z = x @ attn_gate^T` → [T,4096]; `a = x @ ssm_alpha^T`, `b = x @ ssm_beta^T`
   → [T,32] each.
2. **Causal depthwise conv** over the time axis, channels = 8192 (q, k, v channels concatenated),
   kernel 4, bias absent, then SiLU:

```
qkv'[t,c] = silu( sum_{k=0..3} w[c,k] * qkv[t-3+k, c] )      # qkv[t<0] = conv_state
```

   with a persistent `conv_state [3, 8192]` = previous 3 input rows of `qkv` (zero-initialized at a
   new sequence). Equivalent to HF `causal_conv1d_fn` (left padding K-1, then slice) and
   `causal_conv1d_update` (state = last 3 columns). Engine `k_gdconv_`/`k_gdstate_` plus its
   `[K-1, C]` state already do exactly this. `w` layout: `ssm_conv1d.weight[c*4 + k]`, k=0 oldest.
3. Views: `q [T,16,128]`, `k [T,16,128]`, `v [T,32,128]`, `z [T,32,128]`.
4. Gates (per token, 32 value heads):
   * `beta[h] = sigmoid(b[h])`
   * `g[h] = -exp(A_log[h]) * softplus(a[h] + dt_bias[h]) = ssm_a[h] * softplus(a[h] + dt_bias[h])`
     (HF L574; converter writes `ssm_a = -exp(A_log)`; measured negative).
5. **q/k l2 normalization** per head (eps 1e-6): `q /= sqrt(sum(q^2) + 1e-6)`, same for k;
   then `q *= 1/sqrt(128)` (HF sets `use_qk_l2norm_in_kernel=True`, scale = key_head_dim^-0.5).
6. **Value-head order** (GGUF!): the converter reorders the V-side weights from HF's grouped order
   to **tiled** order (`_LinearAttentionVReorderBase`, qwen.py:453-618) so that value head
   `h ∈ [0,32)` uses key head `h % 16` (NOT `h // 2` as in HF's safetensors `repeat_interleave`
   order). The reorder is applied to: attn_qkv V rows, attn_gate rows, ssm_alpha, ssm_beta,
   ssm_a, ssm_dt.bias, ssm_conv1d V channels, ssm_out columns. Engine qwen35 GGUF path uses
   `kh_mode=1` (block repeat `h % nkh`) and matches. Do not implement HF's h//2 grouping on this GGUF.
7. **Gated delta rule** (state `S_h ∈ R^{KD×DV}` = 128×128 per value head h, persistent across calls;
   fp32; per token):
   * `S_h <- S_h * exp(g[h])`
   * `pred = S_h^T k_t` → [DV] (k is key head h%16)
   * `S_h <- S_h + beta[h] * k_t (v_t - pred)^T`
   * `o_t = S_h^T q_t` → [DV]
   This is identical to engine `k_gddelta128_`/`k_q35beta_raw_` path (q scaled by 1/sqrt(128),
   beta raw sigmoid, `g = ssm_a*softplus(a+dt)`).
8. **Output gate + norm**: per token and value head, over DV=128:
   `o = RMSNorm_128(o; eps=1e-6) * ssm_norm * silu(z)` (HF `Qwen4ExpTextRMSNormGated`, weight
   init ones and NOT +1-shifted, so plain weight; HF L171-187, L584-590).
9. `o` flattened [T,4096] → `y = o @ ssm_out^T` → [T,2048] (V columns tiled already).
10. No residual add inside; `y` is consumed by the attention HC inject (§3.3).

### 5.3 Comparison with existing `run_q35_linear_attn` (`qwen35.cpp:424-675`)

Inside the mixer, everything is the same as qwen35's GDN: no differences found in conv, gates,
ssm_a semantics, q/k norm, delta rule, output norm or out_proj, provided the GGUF flags are
`ssm_a raw` (g = ssm_a*softplus(a+dt), which `run_q35_linear_attn` does by default for GGUF) and
`kh_mode = 1` (block repeat, V tiled). What differs is the scaffolding:

| aspect | qwen35 existing | qwen4exp |
|---|---|---|
| input to mixer | `rms(x_, attn_norm)` | already-mixed `mixed [T,2048]` from HC; no attn_norm |
| input width | hidden 2048 | 2048 (mixed) |
| output handling | `k_add_: x_ += proj_` | return `y`; HC inject: `h += inj*y` (§3.3) |
| `post_attention_norm` / ln2 | present | absent; FFN HC mixer produces its own mixed input |
| FFN call | `run_ffn` (rms with ln2, moe) | `run_moe` directly on `mixed` (no norm) |
| gate layout | same (`attn_qkv [..8192]`, `attn_gate [..4096]`) | same |
| alpha/beta order | `ssm_alpha`→alpha, `ssm_beta`→beta | same GGUF names; see §5.4 |
| ssm_conv1d | f32 [4,C] same | same |
| ssm_norm | [128] plain (from converter; per qwen35 converter may also fold) | [128], plain, not +1-folded |
| states | conv [3,C], rec [32,128,128] | same |
| V mapping | kh_mode=1 GGUF | kh_mode=1 (converter reorder) |

The engine can therefore reuse the entire kernel body and only needs new entry points that take
`mixed` as input and write `y` to a [T,2048] buffer instead of adding to `x_`.

### 5.4 ssm_alpha / ssm_beta split order (verified)

* llama.cpp's published file merges them as `ssm_beta_alpha.weight [2048,64]` with **beta in rows
  0..31 and alpha in rows 32..63** (`qwen4_split_gguf.py:72-75`: `ssm_beta` = [0,32),
  `ssm_alpha` = [32,64); the tool says llama.cpp `create_merged` order is "beta then alpha").
* `trunk40-UD-IQ4_XS.gguf` has already been split by that tool into `blk.N.ssm_beta.weight`
  (`[2048,32]`) and `blk.N.ssm_alpha.weight` (`[2048,32]`), so there is no ambiguity for the engine:
  `a = x @ ssm_alpha^T` feeds `softplus(a+dt_bias)`, `b = x @ ssm_beta^T` feeds `sigmoid`.
  (If a future loader ever reads a merged tensor: slice `[0:32)` → beta, `[32:64)` → alpha along the
  output dim; the split is byte-exact on quantized rows, no requantization.)
* The same tool's other merged splits: `attn_qkv_gate` = qkv (8192 rows) then gate (4096);
  `hc_*_down_inject` = down (256) then inject (4). trunk40 already has them separate.

## 6. PLE (per-layer n-gram embedding) — block index 1

### 6.1 Which block, and state

* GGUF `qwen4exp.ple.layers = [1]`. These values are **0-based block indices**: converter
  `qwen4exp.py:70-75` writes `[i - 1 for i in hparams["ple_layer_ids"]]` and the HF config's
  `ple_layer_ids` is 1-based (`modeling...:1262` checks `layer_idx + 1 in ple_layer_ids`). Hence for
  this checkpoint HF's value was `[2]` and the PLE runs at block index **b = 1** (the second block),
  at the beginning of that block, **before** the attention HC mixer (HF L1277-1280:
  `hidden_states = hidden_states + self.ple(hidden_states, ...)`), adding to all 4 streams.
  Only `blk.1.*` has `ple_*` tensors (verified; no other block).
* Per-sequence PLE state:
  * history ring `(h1, h2)` of token ids, initialized `(eos, eos)` (eos = 248044 from
    `ple.eos_token_id`; HF config reads `config.eos_token_id` as a list → first element, L1086; the
    GGUF value was written from the converter's `eos[-1]`; see §10).
  * conv state `[9, 8192]` f32 (zero init) = last 9 rows of the normalized gated value (§6.4).
  Both must be reset with the other layer states and included in any prefix/state snapshot.
* `ple.image_token_id = 248056` is used only by the multimodal wrapper (`modeling...:2212,2220`); a
  text-only engine hashes it as an ordinary token.

### 6.2 Token history for the hash (HF `_shift_right_ignore_eos`, L1107-1121; forward L1123-1174)

For each token processed in order, with the ring `(h1, h2)` before the token:
`s0 = token_id`, `s1 = h1`, `s2 = h2`. After the token:
`if token_id == eos: (h1,h2) = (eos,eos) else (h1,h2) = (token_id, h1)`.

So (verified by tracing HF's cummax logic on `[A,B,EOS,C,D]`):
A uses `(eos,eos)`, B uses `(A,eos)`, EOS uses `(B,A)` (the eos token itself keeps its history;
only subsequent tokens reset), C uses `(eos,eos)`, D uses `(C,eos)`.
Initial state is `(eos,eos)` (HF `previous_context` = conv state of size `context_len=2`, filled with
eos). Padding positions are replaced by eos in HF (L1467-1470); the engine has no padding, so ignore.

### 6.3 Hash → table rows

* Multipliers M = `ple.layer_multipliers` (3 × int64: 23703573157769, 20109073645365, 8052911324071).
* Offsets O[0..15] = `ple.head_offsets`, sizes Vh[0..15] = `ple.head_vocab_sizes` (prefix-sum
  relation verified, sum = 160003086). **Head order**: n-gram order 2 → heads 0..7; order 3 → heads
  8..15 (HF L1152-1166: `start_idx=(ngram-2)*8`, `end_idx=start_idx+8`).
* For each head h, with n = 2 if h<8 else 3:
  * n=2: `mix = (uint64)s0*M0 XOR (uint64)s1*M1`
  * n=3: `mix = (uint64)s0*M0 XOR (uint64)s1*M1 XOR (uint64)s2*M2`
  * `row[h] = (uint64)mix % Vh[h] + O[h]`
  Products wrap mod 2^64 (HF does this in torch int64). Using unsigned 64-bit modulo is equivalent
  to `torch.remainder` for positive Vh < 2^63; do not use signed overflow (C++ UB) — cast to
  `uint64_t`. HF L1165-1166: `remainder(mixed_ids.unsqueeze(-1), head_vocab_sizes) + head_offsets`.
* The 16 row ids per token index the single table `per_layer_token_embd.weight` (offset O already
  added, so no per-head segment base again): `e_h = table[row[h]]` (128 values each).

### 6.4 Table and n-gram embedding

* Table: IQ4_NL (type 20), GGUF ne = `[128, 160003584]`; one row = 128 values = 4 IQ4_NL blocks =
  4×18 = 72 B. File size check: 192-byte header + 160003584×72 = 11,520,258,240 B (exact).
  Rows 160003086..160003583 are padding (total was rounded up to a multiple of 512; the installed
  config default divisor is 128 but the checkpoint used 512 — do not rely on a divisor, just read
  the row count from the table's dim). Read rows on demand from the shard2 file (mmap/pread);
  the full table is 11.52 GB.
* IQ4_NL dequant (block of 32 values, 18 B): `d = fp16(block[0:2])`, `qs = block[2:18]`,
  `out[j] = d * kvalues[qs[j] & 0xf]`, `out[j+16] = d * kvalues[qs[j] >> 4]`,
  `kvalues = [-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113]`
  (matches `tests/gen_quant_iq_vectors.py:52-55`).
* Per-token embedding `e_t [2048]` = concatenation `e_0 .. e_15` (each 128 contiguous; heads 0..7
  bigram then 8..15 trigram) → `[T, 16, 128]` flatten last two dims → `[T,2048]`.

### 6.5 PLE layer math (HF `Qwen4ExpTextPLELayer`, L1177-1249)

Inputs: the current raw hyper state `h [T,8192]` (before this block's attention mix) and the
n-gram embeddings `e [T,2048]`.

```
key      = e @ ple_key^T                      # [T,8192]  (BF16 [2048,8192])
key_n    = GRMS(key;  ple_norm_key)           # [T,4,2048], group RMS §3.1
value    = e @ ple_value^T                    # [T,2048]  (BF16 [2048,2048])
query_n  = GRMS(h;    ple_norm_query)         # [T,4,2048]
gate[t,s]= (sum_{d=0..2047} key_n[t,s,d]*query_n[t,s,d]) / sqrt(2048)
g[t,s]   = sign(gate) * sqrt(max(|gate|, 1e-6))        # HF L1241-1243
gated[t,s,d] = sigmoid(g[t,s]) * value[t,d]            # [T,4,2048] (same value for all 4 streams)
G        = gated.flatten(-2)                  # [T,8192]
Gn       = GRMS(G; ple_norm_conv)             # [T,8192]
y[t,c]   = silu( w[c,0]*Gn[t-9,c] + w[c,1]*Gn[t-6,c] + w[c,2]*Gn[t-3,c] + w[c,3]*Gn[t,c] )
           # w[c,k] = ple_conv1d.weight[c*4+k]; Gn[negative] = conv_state (last 9 rows; zero init)
out      = G + y                              # HF L1249: ADD the pre-norm gated value and conv output
h        = h + out                            # [T,8192], all streams
state'   = last 9 rows of Gn (per channel)
```

Details checked:
* GRMS uses group size 2048 (the `unflatten(-1,(4,2048))` calls); all three PLE norm weights are
  already `(1+w)` (measured means 0.92/0.92/0.85) → plain multiply.
* `gate` is a dot product over the 2048 dims **within each stream** (`key_normed * query_normed`
  then `.sum(-1)`), normalized by `1/sqrt(hidden_size=2048)` — not 1/sqrt(8192).
* The sign is applied after the sqrt: `sqrt(max(|g|,1e-6)) * sign(g)`; then `2` is NOT applied
  (unlike HC inject): plain `sigmoid(g)`.
* The short conv is over the normalized `Gn`, then SiLU, then **added to un-normalized `G`**
  (HF `_short_conv` L1210-1227: `F.pad(hidden,(9,0))`, `conv1d(k=4, dilation=3, groups=8192)`,
  `silu`; output length = (T+9) − 9 = T). Dilation = `ngram_size = 3`
  (HF L1194: `conv_dilation = self.ngram_size`); state length 9. With left padding 9, output for
  token t is the 4-tap sum at lags 9, 6, 3, 0 as written.
* `ple_conv1d` is F16 [4,8192] with per-channel taps contiguous `w[c*4+k]` (same convention as
  ssm_conv1d, just F16 and a different tap alignment).

## 7. MoE (all 40 blocks; `Qwen4ExpTextSparseMoeBlock`, L973-992)

Input `x = mixed [T,2048]` from the FFN HC mixer. Output `y [T,2048]` → FFN HC inject.

### 7.1 Router (`Qwen4ExpTextTopKRouter`, L952-970)

```
r = x @ ffn_gate_inp^T        # [T,256] (weight [2048,256], f32)
p = softmax(r, dim=-1)        # f32 over all 256
I = top-8 indices of p        # U=8, by p value
w[e] = p[e] / sum_{e' in I} p[e']    # norm_topk_prob=True (renormalize over the selected 8 only)
```

No sigmoid router, no bias, no load-balancing term. Weights w over selected experts sum to 1.

### 7.2 Shared expert (L973-992)

```
sh = ( silu(x @ ffn_gate_shexp^T) * (x @ ffn_up_shexp^T) ) @ ffn_down_shexp^T   # [T,2048]
q  = sigmoid( x · ffn_gate_inp_shexp )                                       # scalar per token [2048]·[2048]
shared_out = q * sh
```

(`shared_expert_gate = Linear(hidden,1,bias=False)` → vector `ffn_gate_inp_shexp [2048]`.)

### 7.3 Routed experts (L912-949)

For selected expert e (gate/up: IQ4_XS, down: Q4_K):

```
ge = x @ Wgate_e^T     # [T,512]   Wgate_e [512,2048]
ue = x @ Wup_e^T       # [T,512]
he = silu(ge) * ue
ye = he @ Wdown_e^T    # [T,2048]  Wdown_e [2048,512]
y += w[e] * ye
y = shared_out + sum_{e in I} w[e]*ye
```

No biases. All 40 blocks are MoE (no dense FFN tensors exist).

### 7.4 Engine reuse and gaps

* `run_moe` (`runner.cpp:3963`) already implements softmax → top-k → renormalize
  (`norm_topk_prob`) and the shared expert with the sigmoid gate: `k_moeshgate_` (`runner.cpp:732`)
  is applied when `L.sh_gate_inp` is set (`runner.cpp:4121-4124`), and `load_q35_ffn`
  (`qwen35.cpp:149-346`) already loads `ffn_gate_inp.weight`, `ffn_gate_inp_shexp.weight`,
  `ffn_{gate,up,down}_shexp.weight` and `ffn_{gate,up,down}_exps.weight` by exactly these names.
  The qwen4exp FFN branch only needs to bypass the `ln2` rms and feed `mixed` instead of `x_`.
* The one missing compute piece is **IQ4_XS (type 23)** for `ffn_gate_exps`/`ffn_up_exps`
  (`ffn_down_exps` is Q4_K, supported). Add a quant kernel (matvec + grouped/GEMM path) and wire it
  into `load_q35_ffn`'s per-expert slab loading. The pure-Python IQ4_XS dequant reference is in
  `tests/gen_quant_iq_vectors.py`; the untracked `src/quant_iq.*` + `include/engine/quant_iq.h` in
  the working tree already hold CPU IQ4 helpers (owned by other work — do not modify, just note).
* `ir.cpp` sets `moe.norm_topk = true` in the ssm+moe branch (currently for qwen35). For qwen4exp
  `expert_weights_norm` is absent, so make sure that path (or an explicit rule) keeps
  `norm_topk=true` and `n_shared=1`; `router_kind` must stay "" (softmax) — only deepseek3 uses
  `sigmoid_topk`.

## 8. Engine-side changes

### 8.1 IR / metadata (`include/engine/ir.h`, `src/ir.cpp`)

Add parsed fields (all optional; absent → old behavior):

* `is_qwen4exp` / family flag; `hc_count`, `hc_low_rank` (`hyper_connection.*`).
* `indexer`: `head_count` (4), `head_count_kv` (always 1), `key_length` (128), `top_k` (2048);
  per-layer `compress_ratios[i]` (4 on full layers, 0 elsewhere).
* `ple`: `layers` (0-based list), `ngram_size`, `heads_per_ngram`, `conv_kernel`, `eos_token_id`,
  `image_token_id`, `row_dim` (`embedding_length_per_layer_input`, 128), int64 arrays
  `layer_multipliers`, `head_offsets`, `head_vocab_sizes`.
* `recurrent_layers` (bool per block); else keep `full_attention_interval` fallback. For qwen4exp
  both agree: full at b%4==3.
* Geometry validation: H%HC==0, HCW%2048==0, `Lk*KD == 2048`, `Lv*DV == inner_size`,
  `conv_dim == 2*Lk*KD + Lv*DV`, QSA q heads = 4, kv = 1, head_dim = 128, budget % ratio == 0,
  ratio > 0 on full blocks, PLE head count = (ngram−1)*heads_per_ngram == 16, sum(vocab sizes) ==
  table rows (or ≤ rows; padded), offsets == prefix sums. Fail load with clear messages otherwise.
* Supported-arch message (`runner.cpp:1058`) must include qwen4exp once enabled.
* `context_length=1048576`: make sure the default KV allocation/clamp computes a sane context
  (e.g. clamp to what memory allows / existing `--ctx`); 1M × 10 full layers × 2 × 256 × 2 B = 10 GB
  K/V alone plus 5 GB indexer cache.

### 8.2 Loader

New/changed `load_*` paths (best implemented as new `load_q4_layer` functions next to the qwen35
ones rather than mutating them, because the norms differ):

* **Linear block** (b%4 != 3): do not read `attn_norm.weight`/`post_attention_norm.weight`. Read
  `hc_attn_norm.weight` (f32 8192), `hc_attn_down/up/inject`, `hc_ffn_norm/down/up/inject`; GDN
  weights via the existing `load_q35_linear` code (qkv, gate, alpha, beta, a, dt bias, conv, norm,
  out); FFN via `load_q35_ffn` (MoE path).
* **Full block** (b%4 == 3): same HC + FFN set; attn_q [2048,8192] (load_qtensor; layout per-head
  q|gate, same as qwen35 → `k_q35split_` works), attn_k/v/output, attn_q_norm/k_norm (f32 256);
  indexer: `indexer.q_proj.weight` BF16→f32 (512×2048), `indexer.k_proj.weight` BF16→f32
  (128×2048) via `tensor_f32` (handles BF16/F16/quant), `indexer.q_norm.weight`/`k_norm.weight`
  f32 128. (No BF16 GPU matmul type exists; f32 upload is 52 MB total for 10 layers — fine.)
* **Block 1 PLE**: `ple_key` BF16→f32 (8192×2048, 64 MB), `ple_value` BF16→f32 (2048×2048),
  `ple_conv1d` F16→f32 (4×8192), `ple_norm_key/query/conv` f32 8192.
* **PLE table**: load from the shard2 file. `gguf.GGUFReader` cannot read a missing-shard file;
  implement a small header scan (see `build/scan_shard2.py`: magic/version, n_tensors, n_kv, skip KV,
  read the one tensor's name/dims/type/offset; data offset = align(header_end, alignment=32) +
  offset). Record file path, byte offset per row (72 B), row count 160003584, type IQ4_NL. Keep
  the FD open (or mmap); never upload the full table (11.52 GB).
* **Global**: `token_embd.weight` Q5_K and `output.weight` Q6_K via the existing quant embedding /
  `lm_head_qt_` paths (`runner.cpp:1074-1095`, `2381-2402`; both types supported). Load
  `output_hc_norm.weight` (f32 8192), `output_hc_down.weight` Q8_0, `output_hc_up.weight` Q8_0.
* **Final norm**: for qwen4exp, do not resolve/load `w_final_norm_` at all; `run_pipeline` must call
  the final HC mixer instead of `rms_raw(x_, w_final_norm_, ...)`. (`output_hc_norm` has 8192
  entries and is not a hidden-sized norm; the generic resolver's hidden-size check rejects it, which
  is correct, but the loader currently errors if no candidate exists — special-case qwen4exp.)

### 8.3 State and scratch buffers

New persistent per-layer state:

* indexer raw-key cache `[n_ctx, 128]` f32 for each of the 10 full blocks (10 × n_ctx × 512 B;
  163 MB at 32K, 5.1 GB at 1M). Reset per sequence; include in prefix snapshots.
* PLE: conv state `[9, 8192]` f32 slab; token ring `(h1,h2)` per sequence (2 ints). Reset with
  sequence; include in prefix state.
* existing GDN conv `[3, 8192]` and recurrent `[32, 128, 128]` per linear block unchanged.

New per-call scratch (per chunk of up to `rows` tokens): `hc` [rows, 8192] f32; `mixed/y` [rows,
2048]; `hn` [rows, 8192]; `hc_u` [rows, 256]; `hc_up`/`mw` [rows, 8192]; `inj` [rows, 4];
`index_q` [rows, 4, 128]; `index_kraw` [rows, 128]; block keys scratch [nb_max, 128];
`sel_idx` [rows, 2051] int32 + `sel_cnt` [rows]; PLE `e` [rows, 2048], `key`/`gate`/`G`/`Gn`
[rows, 8192], `value` [rows, 2048]. Reuse existing `q35_*` scratch where the shapes coincide
(GDN path unchanged). `q35_mixed_`-style names must be sized against `rows_max`.

### 8.4 New kernels — minimal usable order

Existing building blocks: `rms_raw`/per-row RMSNorm kernels (d/eps), quant/f32 matmul & GEMV
(Q4_K/Q5_K/Q6_K/Q8_0/Q5_0/Q5_1), `k_ropestrided_`, `k_q35split_`, `k_q35gate_`, `k_silu_`,
`k_add_`, GDN kernels (`k_gdconv_`, `k_gdstate_`, `k_gdqw_`, `k_gddelta128_`, `k_gdnorm_`,
`k_q35beta_raw_`), MoE kernels (router, shared gate, expert matvecs for supported quants),
`k_attn_*` (dense only), `kv_write_layer`, `k_q35_*` sparsity-free attention helpers, lm_head
matmul.

New, in order of need:

1. **`k_q4_group_rms`** — group RMSNorm over `hc*H` (4×2048), groups of 2048 with per-group weight
   slice, eps 1e-6, rows T. (Used by all HC norms and PLE `norm_key/query/conv`.) Output [rows,8192].
2. **HC branch helper kernels** (can be staged from existing matmuls):
   * `u = hn @ Wdown^T` → [T,256] (existing f32/quant matmul; Wdown Q8_0),
   * `k_q4_hc_silu_div`: `u <- silu(u/4)`,
   * `m = u @ Wup^T` → [T,8192] (Wup Q6_K/Q8_0 f32 matmul),
   * `k_q4_hc_combine`: `mixed[t,d] = 0.25 * Σ_s sigmoid(m[t,s*2048+d]) * hn[t,s*2048+d]`
     (f32; reads hn f32 and m f32, writes [T,2048]),
   * `k_q4_hc_inject_raw`: `inj_raw = hn @ Winject^T` → [T,4] (matmul with [8192,4]; can use f32
     GEMM or a small GEMV), then `inj[t,s] = 2*sigmoid(inj_raw[t,s]/4)` — **the divide by 4 is on
     the linear output before sigmoid**; fold into the inject kernel,
   * `k_q4_hc_inject`: `h[t,s*2048+d] += inj[t,s] * y[t,d]` (f32, in place on hc state).
   For the **final mixer** use `k_q4_group_rms`, `k_q4_hc_silu_div`, up matmul, `k_q4_hc_combine`
   with `output_hc_*` (no inject), output = `hn_final` [T,2048].
3. **`k_q4_indexer_prep`** — for each (t,head): RMSNorm over 128 with `indexer.q_norm`; RoPE on
   first 64 dims at pos p_t; also produce raw k for the cache (just copy; projection done by f32
   matmul with the f32-uploaded BF16 weights: [2048,512] and [2048,128]). Could be a small
   elementwise kernel operating on q [T,4,128] after matmul + a separate raw-k copy.
4. **`k_q4_indexer_blocks`** — for each block j: mean 4 raw cached keys (f32), RMSNorm 128 with
   `indexer.k_norm`, RoPE at position 4j → Kb [nb,128].
5. **`k_q4_indexer_score_topk`** — per query t at position p: nb=(p+1)/4; score_j =
   `(1/sqrt(128)) * Σ_{head=0..3} relu(q_t[h]·Kb_j)`; f32; select top `min(512, nb)` block ids;
   emit selected token indices = chosen blocks' 4 tokens + tail `[4*nb..p]`, count ≤ 2051, into
   `sel_idx[t,:]`. Must be deterministic enough to compare with HF (ties unspecified; see §10).
   Can be split into a score kernel and a per-query selection kernel (bitonic/radix, or one thread
   block per query with a bounded loop over nb).
6. **`k_q4_attn_sparse`** — main attention over the per-query selected list: query head h (GQA
   h//8), softmax f32 over `sel_idx[t,0..cnt)` scores `q·k/16`, weighted sum of V cache rows;
   online softmax over up to 2051 entries; then reuse `k_q35gate_` (sigmoid output gate),
   `attn_output` matmul. One kernel for prefill (grid over t,h) and decode (T=1). Existing
   `run_attn` is unchanged for qwen35.
7. **`k_q4_ple_hash`** — 16 row ids per token from the ring (sequential ring update over T within a
   sequence block); or compute on CPU per chunk (T ≤ few thousand: 16 multiplies/remainders per
   token, negligible) and upload `row_id [T,16] int32`; keep the ring in the PLE state. The hash
   itself is just uint64 arithmetic (§6.3).
8. **`k_q4_ple_gather_iq4nl`** — row gather from the IQ4_NL table: for each (t,h) read row
   `row_id[t,h]` (4 blocks × 18 B = 72 B) and dequantize to 128 f32; outputs e [T,16,128] →
   [T,2048]. Need the kvalues table and a kernel that does the 16-value nibble unpack. (The table
   lives in a separate file; stage the 72 bytes per row to GPU as needed — e.g. a small copy loop
   or a host-side gather into a staging buffer; do not upload 11.5 GB.)
9. **`k_q4_ple_gate`** — after matmuls `key [T,8192]`, `value [T,2048]`, group norms: per (t,s)
   dot over 2048 / sqrt(2048), `sign*sqrt(max(|x|,1e-6))`, `sigmoid(g)*value[t,d]` →
   `G [T,8192]`. May be split into a dot kernel and an apply kernel.
10. **`k_q4_ple_conv_silu`** — depthwise dilated causal conv (k=4, dilation=3) over 8192 channels
    with 9-row state, then silu: `y[t,c] = silu(w[c,0]*Gn[t-9,c] + w[c,1]*Gn[t-6,c] +
    w[c,2]*Gn[t-3,c] + w[c,3]*Gn[t,c])`; update state = last 9 Gn rows. Then add G (§6.5).
11. **`k_q4_iq4xs_gemv/gemm`** — IQ4_XS (type 23) dequant-dot for the routed expert gate/up
    matrices (per expert [512,2048]); integrate into the expert matvec dispatcher and
    `load_qtensor` slab loading (`qwen35.cpp` load path currently supports only the types in
    `runner_internal.h` quant_kernel list). `ffn_down_exps` Q4_K is already supported.
12. Optional fusions for perf (not correctness): fused down→silu/4→up→sigmoid→combine; fused
    output-gate; grouped indexer score; expert grouped GEMM for IQ4_XS.

### 8.5 Broken assumptions / pitfalls checklist

* **Residual width**: `x_`, `hn_`, `logits` row scratch and `rms_buf(..., hidden_)` assume the
  residual stream is `hidden=2048`. qwen4exp residual stream is 4× = 8192 (`hc`); branch inputs are
  2048. Add dedicated hc buffers. Do not reuse `x_` for the 8192 state.
* **No layer norms**: `load_q35_linear/attn` read `attn_norm`/`post_attention_norm` (absent) and
  `run_q35_*`/`run_ffn` rms-normalize at their top. qwen4exp input is already mixed and normalized by
  the HC; remove those steps for this arch.
* **Residual add**: `run_q35_linear_attn` / `run_q35_attn_attn` end with `k_add_ x_ += proj_`.
  qwen4exp must instead return `y` and do `h += inj*y` (§3.3). Note injection is per-stream scalar,
  broadcast over the 2048 dims.
* **Final norm**: `run_pipeline` always does `rms_raw(x_, w_final_norm_, hn_, rows, hidden_)`
  (`runner.cpp:3422`). Replace with final HC mixer for qwen4exp; there is no final norm. Then
  `lm_head` consumes `mixed` [T,2048].
* **q projection on full layers**: one tensor `attn_q [2048,8192]`, per-head `[q|gate]` interleave
  (identical to qwen35). There is no `attn_gate` on full layers. `k_q35split_` + `q35_qfull_` buffer
  already fit; do not `load_qtensor("attn_gate.weight")` for full blocks.
* **V-head mapping**: GGUF is tiled → value head h uses key head `h % 16` (engine `kh_mode=1`).
  Never use HF's `h // 2` on the GGUF weights. The converter reordered ssm_alpha/beta/a/dt/conv V/
  out_proj columns consistently.
* **ssm_a sign**: GGUF `ssm_a = -exp(A_log)` (negative values). `g = ssm_a * softplus(a + dt_bias)`.
  If the engine flags `ENGINE_Q35_LOG_A` or `RAW_A` are changed, verify against §5.2.
* **ssm_norm is not +1-shifted** (RMSNormGated weight init 1, excluded from converter's norm rule);
  all other norm weights ARE +1-shifted. Use plain multiply for both.
* **Quant types**: IQ4_XS (expert gate/up), IQ4_NL (PLE table), BF16 (indexer q/k, ple_key,
  ple_value), F16 (ple_conv1d). `quant_kernel()` in `runner_internal.h` and the `load_qtensor`
  error message list only Q4_K/Q5_K/Q6_K/Q8_0/Q5_0/Q5_1; `tensor_f32` (runner.cpp:1940-2021) does
  support F32/F16/BF16 and those quants but not IQ4_XS/IQ4_NL. Use `tensor_f32` for BF16/F16
  weights that are small; add IQ4_XS GPU kernel; add IQ4_NL row dequant for PLE.
* **`embedding_length_per_layer_input`=128** is the per-head row width, not 2048; the full PLE
  embedding is 16×128 = 2048.
* **PLE block index**: GGUF ple.layers is 0-based; `[1]` is block index 1 (second layer), not HF
  layer 1 (which is block 0). HF 1-based config would be `[2]`. Tensor location confirms.
* **PLE state**: ring must reset both slots on eos (not just push one); conv state is 9 rows, not
  3; conv is on `GRMS(gated)` and the result is added to un-normalized `gated`.
* **QSA selection**: per-query, causal, over complete blocks of 4 counted from absolute position 0;
  top-k blocks → all their tokens + always-kept tail (0..3). Budget counts tokens (2048) but the
  list width is 2051. `nb ≤ 512` (p ≤ 2050) → dense causal equivalence.
* **Indexer raw key cache** is separate from the main KV cache: raw, unnormalized, unrotated keys
  of all positions; block keys are derived from it. Main attention uses its own K/V cache of rotated
  k / raw v for all positions, masked by selected indices.
* **RoPE**: first 64 of 256 (or of 128) rotated; `cos/sin` length 64 with frequencies duplicated
  [f0..f31,f0..f31] → rotate pairs (i,i+32), not adjacent pairs (interleaved). Text-only = plain
  partial RoPE; mrope sections only for images.
* **MoE**: softmax router (not sigmoid); top-8 renormalized; shared expert sigmoid gate; no bias;
  `n_shared=1`; `n_expert=256`, `n_expert_used=8`. `num_experts_per_tok=10` config default is not
  the checkpoint's value.
* **Memory**: PLE table 11.52 GB on disk read on demand; indexer key cache 5.1 GB at 1M ctx;
  `context_length=1048576` must not size KV automatically.
* **Graph capture**: QSA selection + sparse attention have data-dependent loop counts; disable
  graph capture for qwen4exp v1 or clamp to fixed bounds.
* **Prefix cache/state**: add indexer cache, PLE conv state and PLE ring to reset/snapshot paths
  (`reset_kv_and_states` qwen35.cpp:373, `prefix_state_supported` runner.h ~169).
* **`output_hc_norm`** is 8192-wide; don't confuse with a hidden-size final norm.
* **`attn_q` type Q8_0 for full blocks**; GDN qkv Q5_K; expert gate/up IQ4_XS; `output.weight` Q6_K;
  `token_embd.weight` Q5_K; `output_hc_up` Q8_0 while per-layer hc_*_up are Q6_K.

## 9. Numeric verification recipe

### 9.1 Unit tests against HF modules with random tiny config

Pattern already used by `tools/q35_torch_ref.py`: construct the HF config and module, load
weights, compare our numpy reference/spec transcription against HF outputs. For qwen4exp:

* Use `Qwen4ExpTextConfig` with small dims satisfying HF validation: `hidden_size=64`,
  `hc_count=4`, `hc_lowrank=8`, `num_hidden_layers=2`, `num_attention_heads=4`,
  `num_key_value_heads=2`, `head_dim=16` (rotary dim = 4), `linear_num_key_heads=2`,
  `linear_num_value_heads=4`, `linear_key_head_dim=8`, `linear_value_head_dim=8`,
  `linear_conv_kernel_dim=4`, `num_experts=8`, `num_experts_per_tok=2`,
  `moe_intermediate_size=16`, `shared_expert_intermediate_size=16`, `layer_types` with a
  linear and an `indexed_attention` layer, `indexer_n_heads=2` (must be allowed; if code requires
  4, use 4), `indexer_kv_heads=1`, `indexer_head_dim=16` (rotary dim 4 ≤ 16), `indexer_budget=8`,
  `indexer_compress_ratio=4`, `ple_layer_ids=[2]`, `ple_embed_dim=64`, `ngram_size=3`,
  `heads_per_ngram=2` (so 4 heads × 16 = 64), `ple_conv_kernel_size=4`, seed fixed.
  Call the modules directly: `Qwen4ExpTextGatedDeltaNet`, `Qwen4ExpTextAttention` (layer_idx=3
  for a full layer), `Qwen4ExpTextQSAIndexer`, `Qwen4ExpTextTopKRouter`,
  `Qwen4ExpTextSparseMoeBlock`, `Qwen4ExpTextGatedResidual(use_combine=False)` (mixer vs inject),
  `Qwen4ExpTextNGramEmbedding`, `Qwen4ExpTextPLELayer`, `Qwen4ExpTextRMSNorm(group_size=...)`,
  `Qwen4ExpTextRotaryEmbedding`.
* For the indexer specifically, feed short sequences where `nb` is 0..4 and longer synthetic ones
  with controlled block scores; compare `selected_token_mask` / the 2051 index list entry-by-entry.
* Also instantiate a tiny random-weight `Qwen4ExpForCausalLM` end-to-end, get logits, and compare
  against a scalar numpy transcription of this spec; this catches sign/order mistakes before
  touching the C++ engine.

### 9.2 Real weights, per-layer chain (recommended)

Follow `tools/q35moe_torch_chain.py`: run the official HF modules on the real GGUF weights layer by
layer and compare with the engine's per-layer dump, using `tools/ds2_probe.py`'s header scanner +
dequant (`dequant(raw, type_id, n_elems)` supports Q8_0/Q4_K/Q5_K/Q6_K only). Needed additions for
qwen4exp:

* dequant for **IQ4_XS** (256 vals / 136 B) and **IQ4_NL** (32 vals / 18 B): reuse the pure-Python
  reference decoders in `tests/gen_quant_iq_vectors.py:88+` (or `gguf.quants.dequantize`);
* BF16/F16 tensors: simple `uint16 → f32` shifts (BF16 `bits<<16`; F16 half→float);
* PLE table: do not load 11.52 GB; compute the 16 row ids for the chosen prompt's token history on
  CPU, then read just those 72 B rows per token/head from the shard2 file.
* The engine's dump facility `ENGINE_DUMP_EVERY=<dir>` (used by `tools/q35moe_torch_chain.py`'s
  header: `ENGINE_DUMP_EVERY=build/m35L build/test_gen.exe <model> "<ids>" 1`) gives per-layer
  activations to align. Suggested checkpoints per block: after PLE add (block 1), after attention
  inject, after FFN inject; plus final `mixed` and logits.

Suggested tolerances: engine f32 vs torch f32 ≈ 1e-3 relative per layer; after 40 layers, top-1
logits argmax equality and top-5 close. Quantization differences (Q8_0 etc. dequant) are tiny;
IQ4_XS dequant must match exactly (block layout, kvalues). If the engine loads BF16 as f32, there
is no extra rounding error.

### 9.3 Cheap invariants and sanity checks

* `sum(head_vocab_sizes)=160003086`, offsets = prefix sums, table file size
  `= 192 + 160003584*72` (verified); 1021 tensors in trunk40 (incl. 6 PLE tensors).
* `ssm_a` negative (blk.0 first values ≈ −58.1, −0.0143, −18.87, …) → `g = ssm_a*softplus(...)`.
* norm means (above) prove the +1 fold; `ssm_norm` mean ≈ 0.95 (init 1).
* `blk.1` is the only PLE block; `ple.layers=[1]` is 0-based.
* QSA degenerates to dense causal for last position ≤ 2050 — first validate all layers using dense
  attention (e.g. a 64-token prompt), then a prompt > 2050 tokens to exercise top-k block selection.
  In the sparse case, verify that the selected set for the last token has ≤ 2051 indices, includes
  the tail and only complete blocks for scoring.
* Tiny synthetic GGUF + numpy reference (pattern: `tests/make_tiny_gguf_moe.py`,
  `tests/make_tiny_model.py`, `tests/make_tiny_layer.py`) is the best way to test the new kernels
  bit-for-bit: build a 2-layer qwen4exp tiny model (one linear, one full block, HC=4, 2 experts,
  PLE at block 1, a 1-KB ngram table variant or stub), write `ref_logits.f32`, and run the engine
  test harness. This exercises the full architecture including final mixer.
* RNG/id ordering in the hash: compare a five-token trace `[A,B,EOS,C,D]` with HF
  `_shift_right_ignore_eos` outputs `(eos,eos),(A,eos),(B,A),(eos,eos),(C,eos)`.

## 10. Open / uncertain points

1. **eos for the PLE hash**: HF `NGramEmbedding` reads `config.eos_token_id[0]` if it is a list
   (`modeling...:1086`), the converter writes `ple.eos_token_id` from `eos[-1]` (`qwen4exp.py:99-106`);
   the GGUF holds 248044. Use the GGUF key (authoritative for GGUF runs); if the HF config has
   multiple eos ids, HF's first vs converter's last could differ. No `config.json` is available
   locally to check the list.
2. **`ple.layers` semantics**: GGUF `[1]` is treated as 0-based block index 1 (converter subtracts
   1 from HF's 1-based `ple_layer_ids`; HF decoder tests `layer_idx+1 in ple_layer_ids`; only
   `blk.1` has PLE tensors). The actual HF `config` value for this checkpoint should therefore be
   `[2]`; it is inferred, not read (no config.json in the model dir).
3. **Indexer mask ties**: `torch.topk` over block scores has unspecified tie order; the mask is a
   set and exact ties at the 512/513 boundary could pick a different subset in HF vs engine. Order
   not relevant otherwise. On real data ties should be rare; a deterministic tie-break is fine.
4. **Indexer raw-key cache dtype**: HF stores raw keys in the model dtype (bf16); we suggest f32
   for the mean/norm/rope. Could shift a borderline block score; accept or store bf16-rounded keys
   to match HF bit behavior if needed.
5. **`q_kv_heads`**: HF requires `indexer_kv_heads == 1` (configuration validation); GGUF only
   stores head_count, key_length, top_k. Note there is a single shared key head; the code must not
   read an indexer kv-head count from GGUF.
6. **mrope**: text-only plain partial RoPE is exact because all three position axes are equal.
   Multimodal (image batches, `ple.image_token_id`, mrope_sections) is out of scope; if added, the
   indexer's q/block-key RoPE uses the same `cos/sin` slices (full_cos at current tokens / at
   `block_starts`).
7. **Padding / batches**: HF masks padding positions with eos for PLE and applies conv masks;
   the engine handles single sequences without padding. Batch-of-sequences would need per-seq
   state (ring, conv, indexer cache) — not covered.
8. **Context length 1,048,576**: model metadata permits it, HF max positions 32768; engine must
   clamp KV/indexer cache allocation. The indexer key cache adds 5.1 GB at 1M ctx.
9. **`output_hc_up` is Q8_0 while per-layer `hc_*_up` are Q6_K** (verified in the file); code
   must not assume the same type.
10. **`embedding_length_per_layer_input`** may be read as total PLE width by a naive loader: it is
    128 (per-head row width) in this file; the total is 2048. Keep both constants distinct.
11. **`num_experts_per_tok`** config default 10 vs GGUF 8, `num_experts` 512 vs 256, `hc_lowrank`
    320 vs 256 — use the GGUF values (verified for this file).
12. **`attention.compress_ratios`** is per-layer in GGUF (4 full, 0 linear) although the HF config
    has one scalar `indexer_compress_ratio`; validate ratio==4 on full layers and ignore 0.
13. **`recurrent_layers` bool convention**: assumed true = linear/GDN (observed `[T,T,T,F,...]`,
    full at index 3) consistent with `full_attention_interval=4`; verify parser handles the GGUF
    bool array type (likely already for qwen35).
14. **Not verified at runtime**: none of the formulas above have been executed against the real
    weights in this task (spec-only). §9 lists the checks to run first; the QSA "dense for
    p≤2050" equivalence and the PLE hash trace are the two most valuable unit checks.
15. **Converter `update_indexer` cache semantics**: HF `past_key_values.update_indexer(raw_keys,
    layer_idx)` (L708) is assumed to append current raw keys to the prior cache and return the full
    [0..p] sequence; that matches the mask/index math (the mask spans `kv_len` positions). Confirm
    with a tiny HF run.
