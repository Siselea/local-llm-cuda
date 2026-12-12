# qwen4exp loader gaps (Qwen4-35B-A3B Q4_K_M)

Task: t10. Scope: make the *final norm* resolvable from the real tensor table,
turn the load failure into a diagnosable message, and record what a full
qwen4exp load still needs.  No math was changed and no weight was aliased.

Model: `<models>/Qwen4-35B-A3B-Q4_K_M.gguf`, 36,007,915,136 B, `arch=qwen4exp`,
882 tensors, GGUF v3.  Tensor table (names/types/shapes) was dumped offline with
`docs/sprint-12gb/gguf_tensor_list.py` (header-only parse, ~11 MB read, no VRAM):
`docs/sprint-12gb/qwen4_tensors.txt`.

## 1. What this change fixes

Before: `DenseRunner::load_weights()` bound the final RMSNorm to one hard-coded
name per container (`output_norm.weight` for GGUF).  qwen4exp has no such tensor,
so the load died with `missing tensor output_norm.weight (GGUF naming does not
match blk.N.*)` -- a message that says nothing about what the checkpoint *does*
contain.

Now: `engine/include/engine/norm_resolve.h` (header-only, CUDA-free) resolves the
final norm through a fixed candidate order with a hidden-size shape check, and the
loader (`engine/src/runner.cpp`, `load_weights()`, final-norm block) uses it:

1. `output_norm.weight` (GGUF) / `model.norm.weight` (safetensors) in that order,
   with the other spelling as the second candidate;
2. only a tensor that exists **and** has exactly `hidden` elements is accepted;
3. tier-3 fallback (opt-in flag, on by default in the loader): a *global* (not
   `blk.N.` / `model.layers.N.`) tensor whose name contains `norm` and whose
   element count is exactly `hidden` -- several such names are reported as
   ambiguous and the lexicographically first is chosen;
4. otherwise the error lists every `*norm*` tensor the checkpoint contains with
   its element count, so the mismatch is obvious from the message alone.

Selected name is always printed: `[load] final norm: <name> (<n> elements, tier <t>)`.

### Effect on the real file (offline, header only)

`build/t10_qwen4_probe.exe <models>/Qwen4-35B-A3B-Q4_K_M.gguf` -- full output saved to
`docs/sprint-12gb/qwen4_norm_resolution.txt`:

```
arch=qwen4exp tensors=882 hidden=2048
note: output_norm.weight: absent
note: model.norm.weight: absent
note: output_hc_norm.weight: 8192 elements != hidden 2048 (shape check rejected it)
ERROR MESSAGE THE LOADER NOW THROWS:
missing final norm tensor: none of [output_norm.weight, model.norm.weight] is usable
for hidden=2048; tensors in this checkpoint whose name contains 'norm':
    - output_hc_norm.weight (8192 elements), ... (90 names in total)
```

So qwen4exp still does **not** load -- correctly: its only global norm is
`output_hc_norm.weight` with 8192 = `hyper_connection.count` (4) x hidden (2048)
elements.  That is the hyper-connection state norm, not a final RMSNorm over the
residual stream; binding it would silently produce garbage logits.  The shape check
is what stops that, and the message now says so.

## 2. Remaining naming / structural gaps (measured against the tensor table)

The loader already has a Qwen3.5-style gated-delta (SSM) + MoE path
(`src/qwen35.cpp`, `load_q35_linear` / `load_q35_attn` / `load_q35_ffn`), and
`src/ir.cpp` derives layer kinds from `full_attention_interval` (4 here -> 10
attention layers at 3,7,...,39 and 30 linear/SSM layers), which matches the tensor
counts exactly.  The gaps below are what blocks a full load.

| class | loader expects | found / layers | note |
|---|---|---|---|
| global | `output_norm.weight` | 0 | model ships `output_hc_norm.weight` (8192) instead |
| linear | `attn_norm.weight` | 0 / 30 | model ships `hc_attn_norm.weight` (8192) |
| linear | `post_attention_norm.weight` | 0 / 30 | model ships `hc_ffn_norm.weight` (8192) |
| linear | `attn_qkv.weight` | 0 / 30 | model ships `attn_qkv_gate.weight` (fused qkv **+ gate**) |
| linear | `attn_gate.weight` | 0 / 30 | folded into `attn_qkv_gate.weight` |
| linear | `ssm_alpha.weight` | 0 / 30 | model ships `ssm_beta_alpha.weight` (fused beta **+ alpha**) |
| linear | `ssm_beta.weight` | 0 / 30 | folded into `ssm_beta_alpha.weight` |
| linear | `ssm_conv1d.weight`, `ssm_out.weight`, `ssm_a`, `ssm_dt.bias`, `ssm_norm.weight` | 30 / 30 | present |
| attn | `attn_q/k/v`, `attn_output`, `attn_q_norm`, `attn_k_norm` | 10 / 10 | present |
| both | `ffn_gate_inp`, `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps` | 40 / 40 | present |
| both | `ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp`, `ffn_gate_inp_shexp` | 40 / 40 | present |

Why none of these can be fixed by renaming alone (i.e. why no alias was added):

* `output_hc_norm.weight` / `hc_attn_norm.weight` / `hc_ffn_norm.weight` are 8192 =
  4 x hidden: they normalise the four hyper-connection streams, not the residual
  stream.  Requires the hyper-connection math (`hyper_connection.count=4`,
  `hyper_connection.low_rank=256`, plus `hc_{attn,ffn}_{up,down_inject}.weight`).
* `attn_qkv_gate.weight` and `ssm_beta_alpha.weight` are *fused* tensors; splitting
  them needs the exact per-part block layout, i.e. a real conversion, not an alias.
* `per_layer_token_embd.weight` is 20.5 GB of the 36 GB model: per-layer (PLE) token
  embeddings (`embedding_length_per_layer_input=128`, `ple.*` metadata, `ple_*`
  tensors).  Nothing in the engine reads it; loading the model at all requires
  deciding what to do with it.
* 10 attention layers also carry an `indexer.*` block (`indexer.{q,k}_proj`,
  `indexer.{q,k}_norm`, `attention.indexer.{head_count=4,key_length=128,top_k=2048}`)
  -- a sparse-attention indexer the engine does not implement.
* `output_hc_up/down.weight` (256 -> 8192 -> 256) is the hyper-connection output
  projection feeding that 8192-wide norm.

Conclusion: qwen4exp needs new *math* (hyper-connections, PLE per-layer
embeddings, sparse indexer, fused qkv+gate / beta+alpha splits), not loader
aliases.  t10 deliberately stops at "naming is resolvable and failures are
diagnosable"; faking the final norm from `output_hc_norm.weight` (the one
tempting 1-line alias) would load a model that computes nonsense.

## 3. Tests

`tests/test_norm_resolve.cpp` (offline, no CUDA, no engine instance):

* `priority_order` -- GGUF spelling wins when both exist; tier 0.
* `second_spelling` -- the other container spelling is accepted; safetensors order mirrored.
* `shape_check_rejects` -- qwen4exp-shaped table (`output_hc_norm.weight` 8192,
  per-layer hc norms 8192, `attn_q_norm` 256, `token_embd` 2048) resolves to
  *nothing*, and the error names the real norms, states `hidden=2048`, and excludes
  non-norm tensors.
* `shape_mismatch_fallthrough` -- a wrong-sized first candidate is skipped, with the
  rejection recorded in `notes`.
* `global_fallback` -- tier-3 shape-validated global norm, and the flag that disables it.
* `layer_scoped_never_used` -- a per-layer norm of exactly `hidden` elements is never
  bound as the final norm (but is still listed in the diagnostic).
* `ambiguous_deterministic` -- two shape-valid globals: lexicographic pick, stable
  across calls, alternatives reported.
* `zero_hidden` -- guarded.
* `gguf_header_wiring` -- real GGUF header (`build/fixtures/tiny_gguf_moe/model.gguf`,
  hidden from `<arch>.embedding_length`) parsed with `gguf::read()` and resolved
  through the same `Candidate` table the loader builds -> `output_norm.weight`, tier 0.
  Skipped when the fixture is absent.

Suggested build.sh line (captain wires build targets):

```sh
build tests/test_norm_resolve.cpp test_norm_resolve.exe
```

It needs no CUDA, so it can run first in CI:

```sh
./build/test_norm_resolve.exe            # 9/9 PASS
./build/test_norm_resolve.exe path/to/model.gguf   # wiring against another checkpoint
```

## 4. Tooling added

* `docs/sprint-12gb/gguf_tensor_list.py` -- standalone GGUF v2/v3 header dumper
  (stdlib only): `python gguf_tensor_list.py <model.gguf> [out.txt]` prints
  `# kv <key> = <value>` metadata lines and `<name> <type_id> <n_elements> <dims>`.
  Reads only the header; never touches tensor data.
* `docs/sprint-12gb/qwen4_tensors.txt` -- the 882-tensor table of the real file.
* `docs/sprint-12gb/qwen4_norm_resolution.txt` -- captured resolver output for it.
