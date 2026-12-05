#!/usr/bin/env python3
"""Wire the MoE grouped-GEMM components (feat/moe-grouped-components) into the layer-major
prefill expert loop, behind ENGINE_MOE_GROUPED=1.

Only the GPU-expert prefill path (n_tokens > 8, every expert on the GPU) changes; routing,
scheduling, decode and the CPU path are untouched.  Fallback: any unsupported quant type /
missing kernel keeps the existing per-expert loop.
"""
def patch(path, pairs):
    s = open(path, encoding='utf-8').read()
    for old, new in pairs:
        assert s.count(old) == 1, (path, old[:70], s.count(old))
        s = s.replace(old, new)
    open(path, 'w', encoding='utf-8', newline='\n').write(s)
    print('patched', path)

# ------------------------------------------------------------------ runner.h
patch('include/engine/runner.h', [
('''  cuda::Buffer moe_gact_;                    // fused MoE activation buffer''',
 '''  cuda::Buffer moe_gact_;                    // fused MoE activation buffer
  // ---- grouped MoE prefill (kernels.h kMoeGrouped + cublas::gemm_f16_nt_grouped) ----
  // Batches routed experts so one layer costs ~52 launches instead of ~1500.
  void* k_moe_gather_f16_ = nullptr;
  void* k_moe_dq_multi_[4] = {nullptr, nullptr, nullptr, nullptr};  // q4k/q5k/q6k/q8_0
  cuda::Buffer mg_ax_f16_;      // gathered routed rows of the current batch (fp16)
  cuda::Buffer mg_w_f16_;       // one batch's dequantised expert weight slab (fp16)
  cuda::Buffer mg_gate_f32_;    // gate GEMM output rows (f32, contiguous per batch)
  cuda::Buffer mg_up_f32_;
  cuda::Buffer mg_act_f32_;
  cuda::Buffer mg_act_f16_;
  cuda::Buffer mg_down_f32_;
  cuda::Buffer mg_src_[3];      // device pointer arrays (gate/up/down) for the multi dequant
  void grouped_prefill_moe(int layer, int n_tokens, const std::vector<int>& exp_off,
                           const int* d_idx_base, const float* d_w_base);
  bool grouped_prefill_supported(const LayerW& L) const;'''),
])

# ------------------------------------------------------------------ runner.cpp
P = 'src/runner.cpp'
s = open(P, encoding='utf-8').read()

# 1) NVRTC module: include the grouped kernels
old = '''                    kernels::kAttnTiled + kernels::kAttnCombine + kernels::kDequantF16 +'''
assert s.count(old) == 1
s = s.replace(old, '''                    kernels::kAttnTiled + kernels::kAttnCombine + kernels::kDequantF16 +
                    kernels::kMoeGrouped +''')
open(P, 'w', encoding='utf-8', newline='\n').write(s)
print('patched kernel module source')

# 2) register the grouped kernel handles
old = '''  k_f32tohalf_ = mod_->kernel("f32_to_half");'''
assert s.count(old) == 1
s = s.replace(old, '''  k_f32tohalf_ = mod_->kernel("f32_to_half");
  // Grouped MoE prefill components (optional: keep the per-expert path if absent).
  try {
    k_moe_gather_f16_ = mod_->kernel("moe_gather_f16");
    k_moe_dq_multi_[0] = mod_->kernel("moe_dequant_q4k_f16_multi");
    k_moe_dq_multi_[1] = mod_->kernel("moe_dequant_q5k_f16_multi");
    k_moe_dq_multi_[2] = mod_->kernel("moe_dequant_q6k_f16_multi");
    k_moe_dq_multi_[3] = mod_->kernel("moe_dequant_q8_0_f16_multi");
  } catch (const std::exception&) {
    k_moe_gather_f16_ = nullptr;
  }''')
open(P, 'w', encoding='utf-8', newline='\n').write(s)
print('patched kernel handle registration')

# 3) trigger the grouped path once per layer (replaces the per-expert loop for this layer)
old = '''  const int expert_loop_end = (cpu_batched && gpu_n == 0) ? 0 : ne;
  for (int e = 0; e < expert_loop_end && !fused_done; ++e) {'''
assert s.count(old) == 1
s = s.replace(old, '''  // ---- grouped MoE prefill: one gather + batched multi-dequant + grouped GEMMs ----
  // Opt-in (ENGINE_MOE_GROUPED=1): only the all-GPU-experts prefill path, and only for
  // quant types with a multi-source dequant kernel.  Any problem falls back to the
  // existing per-expert loop below, which stays the default.
  static const bool moe_grouped_on = ENGINE_ENV_ON("ENGINE_MOE_GROUPED");
  const bool grouped_here = moe_grouped_on && n_tokens > 8 && gpu_n == ne && gpu_n > 0 &&
                            !any_cpu_pre && !fused_done && k_moe_gather_f16_ != nullptr &&
                            grouped_prefill_supported(L);
  if (grouped_here) grouped_prefill_moe(layer, n_tokens, exp_off, d_idx_base, d_w_base);
  const int expert_loop_end =
      grouped_here ? 0 : ((cpu_batched && gpu_n == 0) ? 0 : ne);
  for (int e = 0; e < expert_loop_end && !fused_done; ++e) {''')
open(P, 'w', encoding='utf-8', newline='\n').write(s)
print('patched grouped trigger')

# 4) implementation: append before the namespace close
impl = '''
// ---------------------------------------------------------------------------
// Grouped MoE prefill (component: cublas::gemm_f16_nt_grouped + kernels::kMoeGrouped).
// Replaces the per-expert loop of one MoE layer with a handful of launches:
//   gather routed rows (fp16, per batch) -> multi-source dequant (gate/up/down slabs)
//   -> grouped GEMM (gate, up) -> silu -> f32->f16 -> grouped GEMM (down) -> scatter.
// The arithmetic is the same as the per-expert path (same dequant values, same cuBLAS
// fp16 GEMMs, f32 accumulate), so the output is bit-identical; only the launch count
// changes (~1500 -> ~52 per layer).
bool DenseRunner::grouped_prefill_supported(const LayerW& L) const {
  if (L.q_experts.size() < 3) return false;
  const auto ok_type = [](const std::string& t) {
    return t == "Q4_K" || t == "Q5_K" || t == "Q6_K" || t == "Q8_0";
  };
  for (int part = 0; part < 3; ++part) {
    const QTensor& q = L.q_experts[static_cast<size_t>(part)];
    if (!q.valid || !ok_type(q.type) || q.block_elems <= 0) return false;
    const int expect = part < 2 ? expert_inter_ : hidden_;
    const int expect_in = part < 2 ? hidden_ : expert_inter_;
    if (q.n_out != expect || q.n_in != expect_in) return false;
    if ((q.n_in % q.block_elems) != 0) return false;
  }
  return true;
}

static int grouped_dq_index(const std::string& t) {
  if (t == "Q4_K") return 0;
  if (t == "Q5_K") return 1;
  if (t == "Q6_K") return 2;
  if (t == "Q8_0") return 3;
  return -1;
}

void DenseRunner::grouped_prefill_moe(int layer, int n_tokens,
                                      const std::vector<int>& exp_off, const int* d_idx_base,
                                      const float* d_w_base) {
  LayerW& L = layers_[static_cast<size_t>(layer)];
  const int ne = static_cast<int>(L.q_experts.size() / 3);
  const int H = hidden_;
  const int I = expert_inter_;
  const int dq_idx[3] = {grouped_dq_index(L.q_experts[0].type),
                         grouped_dq_index(L.q_experts[1].type),
                         grouped_dq_index(L.q_experts[2].type)};
  const int be[3] = {L.q_experts[0].block_elems, L.q_experts[1].block_elems,
                     L.q_experts[2].block_elems};
  const int B = 32;
  const auto t_layer0 = std::chrono::steady_clock::now();
  std::vector<cublas::GroupedGemm> probs;
  probs.reserve(static_cast<size_t>(B));
  std::vector<const unsigned char*> src_host(static_cast<size_t>(B));
  // Launch helpers: dequantise one part of this batch into the f16 weight slab, then run
  // one grouped GEMM whose A rows are the gathered activations (or the silu output for
  // the down projection) and whose C rows are the batch's contiguous routed rows.
  const auto dequant_part = [&](int part, int e0, int nb) {
    const int blocks_per_expert = (I * H) / be[part];
    for (int i = 0; i < nb; ++i)
      src_host[static_cast<size_t>(i)] = static_cast<const unsigned char*>(
          L.q_experts[static_cast<size_t>(e0 + i) * 3 + part].data_ptr());
    if (mg_src_[part].size() < static_cast<size_t>(nb) * sizeof(void*))
      mg_src_[part] = cuda::Buffer(static_cast<size_t>(nb) * sizeof(void*));
    mg_src_[part].upload_async(src_host.data(), static_cast<size_t>(nb) * sizeof(void*));
    void* ps = mg_src_[part].data();
    void* po = mg_w_f16_.data();
    int bpe = blocks_per_expert, ex = nb;
    void* args[] = {&ps, &po, &bpe, &ex};
    cuda::launch(k_moe_dq_multi_[dq_idx[part]], (blocks_per_expert * nb + 7) / 8, 1, 1, 256,
                 1, 1, 0, args);
  };
  const auto gemm_batch = [&](int part, int n, int k, int e0, int nb, int row0,
                              const void* a_f16, cuda::Buffer& c_f32) {
    probs.clear();
    for (int i = 0; i < nb; ++i) {
      const int a = exp_off[static_cast<size_t>(e0 + i)];
      const int b = exp_off[static_cast<size_t>(e0 + i) + 1];
      if (b <= a) continue;
      const int rowoff = a - row0;
      cublas::GroupedGemm g;
      g.A = static_cast<const unsigned short*>(a_f16) + static_cast<size_t>(rowoff) * k;
      g.B = static_cast<const unsigned short*>(mg_w_f16_.data()) + static_cast<size_t>(i) * n * k;
      g.C = static_cast<float*>(c_f32.data()) + static_cast<size_t>(rowoff) * n;
      g.m = b - a;
      probs.push_back(g);
    }
    if (!probs.empty())
      cublas::gemm_f16_nt_grouped(probs.data(), static_cast<int>(probs.size()), n, k,
                                  cuda::current_stream());
  };
  for (int e0 = 0; e0 < ne; e0 += B) {
    const int e1 = std::min(ne, e0 + B);
    const int nb = e1 - e0;
    const int row0 = exp_off[static_cast<size_t>(e0)];
    const int row1 = exp_off[static_cast<size_t>(e1)];
    const int nrows = row1 - row0;
    if (nrows <= 0) continue;
    const size_t need_ax = static_cast<size_t>(nrows) * H * 2;
    if (mg_ax_f16_.size() < need_ax) mg_ax_f16_ = cuda::Buffer(need_ax);
    const size_t need_rows_I = static_cast<size_t>(nrows) * I;
    if (mg_gate_f32_.size() < need_rows_I * 4) mg_gate_f32_ = cuda::Buffer(need_rows_I * 4);
    if (mg_up_f32_.size() < need_rows_I * 4) mg_up_f32_ = cuda::Buffer(need_rows_I * 4);
    if (mg_act_f32_.size() < need_rows_I * 4) mg_act_f32_ = cuda::Buffer(need_rows_I * 4);
    if (mg_act_f16_.size() < need_rows_I * 2) mg_act_f16_ = cuda::Buffer(need_rows_I * 2);
    if (mg_down_f32_.size() < static_cast<size_t>(nrows) * H * 4)
      mg_down_f32_ = cuda::Buffer(static_cast<size_t>(nrows) * H * 4);
    const size_t slab_bytes = static_cast<size_t>(nb) * I * H * 2;
    if (mg_w_f16_.size() < slab_bytes) mg_w_f16_ = cuda::Buffer(slab_bytes);
    // 1) gather this batch's routed rows directly as fp16
    {
      void* px = hn_.data();
      void* pi = const_cast<int*>(d_idx_base + row0);
      void* po = mg_ax_f16_.data();
      int na = nrows, w = H;
      void* args[] = {&px, &pi, &po, &na, &w};
      cuda::launch(k_moe_gather_f16_, nrows, 1, 1, 128, 1, 1, 0, args);
    }
    // 2) gate, up: multi dequant + grouped GEMM (A = gathered rows, n=I, k=H)
    dequant_part(0, e0, nb);
    gemm_batch(0, I, H, e0, nb, row0, mg_ax_f16_.data(), mg_gate_f32_);
    dequant_part(1, e0, nb);
    gemm_batch(1, I, H, e0, nb, row0, mg_ax_f16_.data(), mg_up_f32_);
    // 3) silu(gate, up) -> f32, then fp16 for the down GEMM
    {
      const long long total = static_cast<long long>(nrows) * I;
      void* pg = mg_gate_f32_.data();
      void* pu = mg_up_f32_.data();
      void* pa = mg_act_f32_.data();
      void* args[] = {&pg, &pu, &pa, &total};
      cuda::launch(k_silu_, static_cast<int>((total + 255) / 256), 1, 1, 256, 1, 1, 0, args);
      void* pin = pa;
      void* pout = mg_act_f16_.data();
      long long n = total;
      void* a2[] = {&pin, &pout, &n};
      cuda::launch(k_f32tohalf_, static_cast<int>((n + 255) / 256), 1, 1, 256, 1, 1, 0, a2);
    }
    // 4) down: multi dequant + grouped GEMM (A = act f16, n=H, k=I) + weighted scatter
    dequant_part(2, e0, nb);
    gemm_batch(2, H, I, e0, nb, row0, mg_act_f16_.data(), mg_down_f32_);
    {
      int width = H;
      void* pd = xout_.data();
      void* psrc = mg_down_f32_.data();
      void* pi = const_cast<int*>(d_idx_base + row0);
      void* pw = const_cast<float*>(d_w_base + row0);
      void* a3[] = {&pd, &psrc, &pi, &pw, &width};
      cuda::launch(k_scatter_, nrows, 1, 1, 128, 1, 1, 0, a3);
    }
  }
  if (ENGINE_ENV_ON("ENGINE_DBG_MOE_GROUPED")) {
    cuda::sync();
    std::fprintf(stderr, "[moe-grouped] layer %d n=%d %.2f ms\n", layer, n_tokens,
                 std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t_layer0).count());
  }
}

}  // namespace runner
'''
old = '''}  // namespace runner'''
assert s.count(old) == 1
s = s.replace(old, impl)
open(P, 'w', encoding='utf-8', newline='\n').write(s)
print('patched grouped implementation')
