#!/usr/bin/env python3
"""Debug aids for the streaming prefill numerics bug (no GPU needed to add):

* ENGINE_PREFILL_STREAM_LAYERS=N : only stream the first N CPU MoE layers (rest keep the
  host path), so the corruption can be bisected by layer count.
* ENGINE_PFSTREAM_VERIFY=1 : for every streamed layer, after the GPU expert path, download
  xout_ and hn_ and compare against the CPU reference (cpu::moe_forward_mt on the same
  host quantized bytes + the same host routing).  Prints rel_l2 / max|diff| per layer; a
  huge value means the staging/GPU path is wrong (vs the expected ~1e-6 GPU-vs-CPU noise).
"""
P = 'include/engine/runner.h'
s = open(P, encoding='utf-8').read()
old = '''  int prefill_stream_saved_cpu_begin_ = -1;'''
assert s.count(old) == 1
s = s.replace(old, '''  int prefill_stream_saved_cpu_begin_ = -1;
  int prefill_stream_layer_limit_ = -1;   // debug: stream only the first N CPU layers''')
open(P, 'w', encoding='utf-8', newline='\n').write(s)
print('runner.h: layer limit knob')

P = 'src/runner.cpp'
s = open(P, encoding='utf-8').read()

# activate: honour the layer limit
old = '''  if (prefill_stream_layers_.empty()) return;'''
assert s.count(old) == 1
s = s.replace(old, '''  if (const char* lim = ENGINE_ENV_STR("ENGINE_PREFILL_STREAM_LAYERS")) {
    const int n = std::atoi(lim);
    if (n >= 0 && n < static_cast<int>(prefill_stream_layers_.size()))
      prefill_stream_layers_.resize(static_cast<size_t>(n));
  }
  if (prefill_stream_layers_.empty()) return;''')

# verify hook: after the per-expert loop, compare xout_ with the CPU reference
anchor = '''  if (kDebug) {
    std::vector<float> chk(static_cast<size_t>(n_tokens) * hidden_);
    cuda::stream_sync();
    xout_.download(chk.data(), chk.size() * 4);'''
assert s.count(anchor) == 1
verify = '''  // ---- streaming debug: compare a streamed layer's GPU experts with the CPU path ----
  if (prefill_stream_active_ && prefill_stream_installed_ == layer &&
      ENGINE_ENV_ON("ENGINE_PFSTREAM_VERIFY") && !L.h_gate_bytes.empty()) {
    cuda::stream_sync();
    const size_t n_elems = static_cast<size_t>(n_tokens) * hidden_;
    std::vector<float> hn_host(n_elems), ref(n_elems, 0.f), gpu_out(n_elems);
    hn_.download(hn_host.data(), n_elems * 4);
    xout_.download(gpu_out.data(), n_elems * 4);
    const int inter = expert_inter_;
    const std::size_t g_slab = static_cast<std::size_t>(inter) * hidden_ / L.h_be_g * L.h_bb_g;
    const std::size_t u_slab = static_cast<std::size_t>(inter) * hidden_ / L.h_be_u * L.h_bb_u;
    const std::size_t d_slab = static_cast<std::size_t>(hidden_) * inter / L.h_be_d * L.h_bb_d;
    std::vector<const unsigned char*> ag, au, ad;
    std::vector<int> atok;
    std::vector<float> aw;
    for (int e = 0; e < ne; ++e) {
      for (int kk = exp_off[static_cast<size_t>(e)]; kk < exp_off[static_cast<size_t>(e) + 1];
           ++kk) {
        ag.push_back(L.h_gate_bytes.data() + static_cast<std::size_t>(e) * g_slab);
        au.push_back(L.h_up_bytes.data() + static_cast<std::size_t>(e) * u_slab);
        ad.push_back(L.h_down_bytes.data() + static_cast<std::size_t>(e) * d_slab);
        atok.push_back(all_idx[static_cast<std::size_t>(kk)]);
        aw.push_back(all_w[static_cast<std::size_t>(kk)]);
      }
    }
    if (!atok.empty())
      cpu::moe_forward_mt(L.h_type_g, ag.data(), L.h_type_u, au.data(), L.h_type_d, ad.data(),
                          atok.data(), aw.data(), static_cast<int>(atok.size()), n_tokens,
                          hidden_, inter, hn_host.data(), ref.data());
    double num = 0, den = 0, mx = 0;
    for (size_t i = 0; i < n_elems; ++i) {
      const double d = static_cast<double>(gpu_out[i]) - ref[i];
      num += d * d;
      den += static_cast<double>(ref[i]) * ref[i];
      if (std::fabs(d) > mx) mx = std::fabs(d);
    }
    std::fprintf(stderr, "[pfverify] layer %d rel_l2=%.3e max=%.3e (n=%d experts=%zu)\\n",
                 layer, std::sqrt(num / std::max(den, 1e-30)), mx, n_tokens, atok.size());
  }
''' + anchor
s = s.replace(anchor, verify)
open(P, 'w', encoding='utf-8', newline='\n').write(s)
print('runner.cpp: verify hook + layer limit')
