// MoE grouped-GEMM components test (no runner.cpp changes).
//
// Compares the batched component path against the existing per-expert path on the
// same synthetic Q4_K weights:
//   reference (current engine prefill path, per expert):
//     gather rows -> f32->f16 -> dequant_q4k_f16 -> cublas f16 GEMM (gate/up) ->
//     silu_mul -> dequant -> cublas f16 GEMM (down) -> weighted scatter (host)
//   grouped (new components):
//     moe_gather_f16 -> moe_dequant_q4k_f16_multi -> cublasGemmGroupedBatchedEx
//     (per-problem m) -> silu_mul -> multi dequant -> grouped GEMM -> scatter (host)
// The two outputs must agree to rel_l2 < 1e-5 (identical math, different batching).
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "engine/cublas.h"
#include "engine/fp16.h"
#include "engine/cuda.h"
#include "engine/kernels.h"

namespace {

int g_fail = 0, g_checks = 0;

void check(bool ok, const std::string& what, const std::string& detail = "") {
  ++g_checks;
  if (!ok) {
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s%s%s\n", what.c_str(), detail.empty() ? "" : " ",
                 detail.c_str());
  }
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < b.size(); ++i) {
    num += static_cast<double>(a[i] - b[i]) * (a[i] - b[i]);
    den += static_cast<double>(b[i]) * b[i];
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

void fill_random(std::vector<float>& v, uint32_t& s) {
  for (auto& x : v) {
    s = s * 1664525u + 1013904223u;
    x = (static_cast<float>((s >> 8) & 0xFFFFu) / 65535.f) * 2.f - 1.f;
  }
}


// Random Q4_K bytes with finite fp16 headers (random half bits can be NaN/inf and would
// poison both paths with NaN; a valid scale keeps the comparison meaningful).
void fill_q4k_valid(std::vector<unsigned char>& w, uint32_t& s) {
  for (auto& b : w) {
    s = s * 1664525u + 1013904223u;
    b = static_cast<unsigned char>(s >> 24);
  }
  for (size_t off = 0; off + 144 <= w.size(); off += 144) {
    // 2^-5 = 0x2800 half bits for both d and dmin -> dequant values stay O(1)
    // 2^-12 = 0x0C00 half bits: keeps |weights| <= ~0.25 so the synthetic layer
    // does not overflow fp16 through silu(g)*up (real Q4_K weights are this small).
    w[off] = 0x00;
    w[off + 1] = 0x0C;
    w[off + 2] = 0x00;
    w[off + 3] = 0x0C;
  }
}

// launch a f32->f16 conversion on the current stream (byte offsets into the buffers)
void to_half_at(void* fn, cuda::Buffer& in, size_t in_off, cuda::Buffer& out,
                size_t out_off, long long n) {
  void* ps = static_cast<unsigned char*>(in.data()) + in_off;
  void* pd = static_cast<unsigned char*>(out.data()) + out_off;
  void* args[] = {&ps, &pd, &n};
  cuda::launch(fn, static_cast<int>((n + 255) / 256), 1, 1, 256, 1, 1, 0, args);
}

}  // namespace

int main() {
  try {
    cuda::init();
    cublas::init();
  } catch (const std::exception& e) {
    std::printf("test_moe_grouped: SKIPPED (%s)\n", e.what());
    return 0;
  }
  if (!cublas::grouped_supported()) {
    std::printf("test_moe_grouped: SKIPPED (cublasGemmGroupedBatchedEx not available)\n");
    return 0;
  }
  const std::string src = kernels::kQuantCommon + kernels::kDequantF16 +
                          kernels::kF32ToHalf + kernels::kSiluMul + kernels::kMoeGrouped;
  cuda::Module mod(cuda::compile_ptx(src, "moe_grouped"));
  void* k_dq_q4k = mod.kernel("dequant_q4k_f16");
  void* k_f2h = mod.kernel("f32_to_half");
  void* k_silu = mod.kernel("silu_mul");
  void* k_gather = mod.kernel("moe_gather_f16");
  void* k_dq_multi = mod.kernel("moe_dequant_q4k_f16_multi");

  // synthetic config: 8 experts, 32 tokens, topk=2, hidden 512, inter 128
  const int E = 8, T = 32, TOPK = 2, H = 512, I = 256;
  const int nact = T * TOPK;
  const int gate_blocks = I * H / 256, down_blocks = H * I / 256;
  const int rowb_gate = gate_blocks * 144, rowb_down = down_blocks * 144;
  check(gate_blocks == down_blocks, "gate/down block counts equal (I*H symmetric)");

  uint32_t seed = 0x2b2u;
  // routing: per-expert counts sum to nact (varied m exercises per-problem m)
  const int counts[E] = {3, 5, 7, 9, 11, 13, 9, 7};
  int sum = 0;
  for (int c : counts) sum += c;
  check(sum == nact, "routing counts sum to nact", std::to_string(sum));

  std::vector<int> all_idx(nact), all_exp(nact);
  {
    int r = 0;
    for (int e = 0; e < E; ++e) {
      for (int k = 0; k < counts[e]; ++k) {
        all_idx[r] = (r * 7 + e * 3) % T;   // token row for this routed slot
        all_exp[r] = e;
        ++r;
      }
    }
  }
  std::vector<float> all_w(nact);
  fill_random(all_w, seed);

  std::vector<float> x(static_cast<size_t>(T) * H);
  fill_random(x, seed);
  cuda::Buffer dx(x.size() * 4);
  dx.upload(x.data(), x.size() * 4);

  // expert weights: random quant bytes (identical bytes for both paths)
  std::vector<unsigned char> wg(static_cast<size_t>(E) * I * (H / 256) * 144);
  std::vector<unsigned char> wu(wg.size());
  std::vector<unsigned char> wd(static_cast<size_t>(E) * H * (I / 256) * 144);
  {
    uint32_t s = 0x99u;
    fill_q4k_valid(wg, s);
    fill_q4k_valid(wu, s);
    fill_q4k_valid(wd, s);
  }
  cuda::Buffer dwg(wg.size()), dwu(wu.size()), dwd(wd.size());
  dwg.upload(wg.data(), wg.size());
  dwu.upload(wu.data(), wu.size());
  dwd.upload(wd.data(), wd.size());

  // device pointer arrays for the multi-source dequant
  std::vector<const void*> gate_srcs(E), up_srcs(E), down_srcs(E);
  for (int e = 0; e < E; ++e) {
    gate_srcs[e] = static_cast<unsigned char*>(dwg.data()) + static_cast<size_t>(e) * rowb_gate;
    up_srcs[e] = static_cast<unsigned char*>(dwu.data()) + static_cast<size_t>(e) * rowb_gate;
    down_srcs[e] = static_cast<unsigned char*>(dwd.data()) + static_cast<size_t>(e) * rowb_down;
  }
  auto ptr_buffer = [](const std::vector<const void*>& v) {
    cuda::Buffer b(v.size() * sizeof(void*));
    b.upload(v.data(), v.size() * sizeof(void*));
    return b;
  };
  cuda::Buffer dgate_srcs = ptr_buffer(gate_srcs);
  cuda::Buffer dup_srcs = ptr_buffer(up_srcs);
  cuda::Buffer ddown_srcs = ptr_buffer(down_srcs);

  cuda::Buffer d_idx(nact * 4);
  d_idx.upload(all_idx.data(), nact * 4);

  // ---------------- reference: per-expert current engine path -------------------
  std::vector<float> out_ref(static_cast<size_t>(T) * H, 0.f);
  {
    cuda::Buffer gxr_buf(static_cast<size_t>(nact) * H * 4);
    cuda::Buffer gxrh(static_cast<size_t>(nact) * H * 2);
    cuda::Buffer wfh(static_cast<size_t>(I) * H * 2);
    cuda::Buffer wfh_d(static_cast<size_t>(H) * I * 2);
    cuda::Buffer gate(static_cast<size_t>(nact) * I * 4);
    cuda::Buffer up(static_cast<size_t>(nact) * I * 4);
    cuda::Buffer act(static_cast<size_t>(nact) * I * 4);
    cuda::Buffer act_h(static_cast<size_t>(nact) * I * 2);
    cuda::Buffer dv(static_cast<size_t>(nact) * H * 4);
    int r0 = 0;
    for (int e = 0; e < E; ++e) {
      const int m = counts[e];
      // gather host rows for this expert, then upload as f32 and convert to f16
      std::vector<float> gxr(static_cast<size_t>(m) * H);
      for (int k = 0; k < m; ++k)
        std::memcpy(gxr.data() + static_cast<size_t>(k) * H,
                    x.data() + static_cast<size_t>(all_idx[r0 + k]) * H, H * 4);
      gxr_buf.upload(gxr.data(), gxr.size() * 4);
      to_half_at(k_f2h, gxr_buf, 0, gxrh, 0, static_cast<long long>(m) * H);
      cuda::sync();
      // dequant gate/up weights for this expert
      {
        void* ps = static_cast<unsigned char*>(dwg.data()) + static_cast<size_t>(e) * rowb_gate;
        void* po = wfh.data();
        long long nb = gate_blocks;
        void* a[] = {&ps, &po, &nb};
        cuda::launch(k_dq_q4k, static_cast<int>(gate_blocks), 1, 1, 128, 1, 1, 0, a);
      }
      cuda::sync();
      cublas::gemm_f16_nt_ld(m, I, H, gxrh.data(), wfh.data(),
                             static_cast<float*>(gate.data()) + static_cast<size_t>(r0) * I, I);
      cuda::sync();
      {
        void* ps = static_cast<unsigned char*>(dwu.data()) + static_cast<size_t>(e) * rowb_gate;
        void* po = wfh.data();
        long long nb = gate_blocks;
        void* a[] = {&ps, &po, &nb};
        cuda::launch(k_dq_q4k, static_cast<int>(gate_blocks), 1, 1, 128, 1, 1, 0, a);
      }
      cublas::gemm_f16_nt_ld(m, I, H, gxrh.data(), wfh.data(),
                             static_cast<float*>(up.data()) + static_cast<size_t>(r0) * I, I);
      cuda::sync();
      {
        long long total = static_cast<long long>(m) * I;
        void* pg = static_cast<float*>(gate.data()) + static_cast<size_t>(r0) * I;
        void* pu = static_cast<float*>(up.data()) + static_cast<size_t>(r0) * I;
        void* pa = static_cast<float*>(act.data()) + static_cast<size_t>(r0) * I;
        void* a[] = {&pg, &pu, &pa, &total};
        cuda::launch(k_silu, static_cast<int>((total + 255) / 256), 1, 1, 256, 1, 1, 0, a);
      }
      cuda::sync();
      {
        void* ps = static_cast<unsigned char*>(dwd.data()) + static_cast<size_t>(e) * rowb_down;
        void* po = wfh_d.data();
        long long nb = down_blocks;
        void* a[] = {&ps, &po, &nb};
        cuda::launch(k_dq_q4k, static_cast<int>(down_blocks), 1, 1, 128, 1, 1, 0, a);
      }
      cuda::sync();
      to_half_at(k_f2h, act, static_cast<size_t>(r0) * I * 4, act_h,
                 static_cast<size_t>(r0) * I * 2, static_cast<long long>(m) * I);
      cublas::gemm_f16_nt_ld(
          m, H, I,
          static_cast<unsigned char*>(act_h.data()) + static_cast<size_t>(r0) * I * 2,
          wfh_d.data(), static_cast<float*>(dv.data()) + static_cast<size_t>(r0) * H, H);
      cuda::sync();
      cuda::sync();
      std::vector<float> dv_all(static_cast<size_t>(nact) * H);
      dv.download(dv_all.data(), dv.size());
      for (int k = 0; k < m; ++k) {
        const int t = all_idx[r0 + k];
        const float wt = all_w[r0 + k];
        for (int j = 0; j < H; ++j)
          out_ref[static_cast<size_t>(t) * H + j] +=
              wt * dv_all[(static_cast<size_t>(r0 + k)) * H + j];
      }
      r0 += m;
      cuda::sync();
    }
  }

  // ---------------- grouped components path -----------------------------------
  std::vector<float> out_grp(static_cast<size_t>(T) * H, 0.f);
  {
    cuda::Buffer ax(static_cast<size_t>(nact) * H * 2);
    {
      void* px = dx.data();
      void* pi = d_idx.data();
      void* po = ax.data();
      int na = nact, hh = H;
      void* a[] = {&px, &pi, &po, &na, &hh};
      cuda::launch(k_gather, nact, 1, 1, 256, 1, 1, 0, a);
    }
    // multi-source dequant: gate, up, down into contiguous f16 slabs
    cuda::Buffer gate_fn(static_cast<size_t>(E) * I * H * 2);
    cuda::Buffer up_fn(gate_fn.size());
    cuda::Buffer down_fn(static_cast<size_t>(E) * H * I * 2);
    auto multi_dequant = [&](cuda::Buffer& srcs, cuda::Buffer& out, int bpe) {
      void* psrc = srcs.data();
      void* po = out.data();
      int b = bpe, e = E;
      void* a[] = {&psrc, &po, &b, &e};
      const long long total = static_cast<long long>(bpe) * E;
      cuda::launch(k_dq_multi, static_cast<int>((total + 7) / 8), 1, 1, 256, 1, 1, 0, a);
    };
    multi_dequant(dgate_srcs, gate_fn, gate_blocks);
    cuda::sync();
    multi_dequant(dup_srcs, up_fn, gate_blocks);
    multi_dequant(ddown_srcs, down_fn, down_blocks);

    cuda::Buffer gate(static_cast<size_t>(nact) * I * 4);
    cuda::Buffer up(static_cast<size_t>(nact) * I * 4);
    cuda::Buffer act(static_cast<size_t>(nact) * I * 4);
    cuda::Buffer dv(static_cast<size_t>(nact) * H * 4);
    std::vector<cublas::GroupedGemm> probs(E);
    auto build = [&](cuda::Buffer& abase, int a_row_bytes, cuda::Buffer& wslab,
                     cuda::Buffer& outbuf, int n, int k) {
      int r = 0;
      for (int e = 0; e < E; ++e) {
        probs[e].A = static_cast<unsigned char*>(abase.data()) +
                     static_cast<size_t>(r) * a_row_bytes;
        probs[e].B = static_cast<unsigned char*>(wslab.data()) + static_cast<size_t>(e) * n * k * 2;
        probs[e].C = static_cast<float*>(outbuf.data()) + static_cast<size_t>(r) * n;
        probs[e].m = counts[e];
        r += counts[e];
      }
      cublas::gemm_f16_nt_grouped(probs.data(), E, n, k, cuda::current_stream());
    };
    build(ax, H * 2, gate_fn, gate, I, H);
    cuda::sync();
    build(ax, H * 2, up_fn, up, I, H);
    {
      long long total = static_cast<long long>(nact) * I;
      void* pg = gate.data();
      void* pu = up.data();
      void* pa = act.data();
      void* a[] = {&pg, &pu, &pa, &total};
      cuda::launch(k_silu, static_cast<int>((total + 255) / 256), 1, 1, 256, 1, 1, 0, a);
    }
    cuda::Buffer act_h(static_cast<size_t>(nact) * I * 2);
    to_half_at(k_f2h, act, 0, act_h, 0, static_cast<long long>(nact) * I);
    build(act_h, I * 2, down_fn, dv, H, I);
    cuda::sync();
    std::vector<float> dvh(dv.size() / 4);
    dv.download(dvh.data(), dv.size());
    int r = 0;
    for (int e = 0; e < E; ++e) {
      for (int k = 0; k < counts[e]; ++k, ++r) {
        const int t = all_idx[r];
        const float wt = all_w[r];
        for (int j = 0; j < H; ++j)
          out_grp[static_cast<size_t>(t) * H + j] +=
              wt * dvh[static_cast<size_t>(r) * H + j];
      }
    }
  }

  {
    auto nan_count = [](const std::vector<float>& v) {
      int n = 0;
      for (float x : v) n += std::isnan(x) ? 1 : 0;
      return n;
    };
    check(nan_count(out_ref) == 0 && nan_count(out_grp) == 0,
          "both paths produce finite outputs");
  }
  const double rel = rel_l2(out_grp, out_ref);
  check(rel < 1e-5, "grouped path matches per-expert path (rel_l2 < 1e-5)",
        "rel_l2=" + std::to_string(rel));
  if (g_fail != 0) {
    std::fprintf(stderr, "MOE GROUPED: FAILED (%d/%d checks)\n", g_fail, g_checks);
    return 1;
  }
  std::printf("MOE GROUPED: GREEN (%d checks, rel_l2=%.3e)\n", g_checks, rel);
  return 0;
}
