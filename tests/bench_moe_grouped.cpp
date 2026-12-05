// MoE grouped-GEMM investigation benchmark: current quant_gemm kernel throughput on
// the 35B expert shape, and (once implemented) the grouped/tensor-core variant.
//
// Real shape: per MoE layer the prefill does 256 expert GEMMs
//   gate: [m=128, K=hidden] x [inter, hidden]^T
//   up  : same
//   down: [m=128, K=inter] x [hidden, inter]^T
// with 35B dims hidden=4096? (probe with actual: this bench takes them as args too).
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "engine/cublas.h"
#include "engine/cuda.h"
#include "engine/kernels.h"

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what, const std::string& detail = "") {
  if (!ok) {
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s %s\n", what.c_str(), detail.c_str());
  }
}

int q4k_row_bytes(int K) { return (K / 256) * 144; }

// Pack random Q4_K weights (values are irrelevant for the throughput measurement).
void fill_q4k(std::vector<unsigned char>& w, uint32_t& s) {
  for (auto& b : w) {
    s = s * 1664525u + 1013904223u;
    b = static_cast<unsigned char>(s >> 24);
  }
}

double bench_quant_gemm(void* fn, const std::vector<unsigned char>& w, int N, int K, int M,
                        int experts, int iters) {
  const int rowb = q4k_row_bytes(K);
  cuda::Buffer dw(static_cast<size_t>(experts) * N * rowb);
  // reuse one weight matrix for every expert (same bytes -> same throughput)
  std::vector<unsigned char> one(w.begin(), w.begin() + static_cast<size_t>(N) * rowb);
  cuda::Buffer done(one.size());
  done.upload(one.data(), one.size());
  std::vector<float> a(static_cast<size_t>(M) * K);
  uint32_t s = 7u;
  for (auto& x : a) {
    s = s * 1664525u + 1013904223u;
    x = (static_cast<float>(s >> 8) / 16777216.f) - 0.5f;
  }
  cuda::Buffer da(a.size() * 4), dc(static_cast<size_t>(M) * N * 4);
  da.upload(a.data(), a.size() * 4);
  const auto run = [&](int e) {
    void* pa = da.data();
    void* pw = static_cast<unsigned char*>(done.data());
    void* pc = dc.data();
    int m = M, n = N, k = K, ty = 0;
    long long rb = rowb;
    void* args[] = {&pa, &pw, &pc, &m, &n, &k, &ty, &rb};
    cuda::launch(fn, (N + 31) / 32, (M + 31) / 32, 1, 256, 1, 1, 0, args);
    (void)e;
  };
  run(0);
  cuda::sync();
  const auto t0 = std::chrono::steady_clock::now();
  for (int it = 0; it < iters; ++it)
    for (int e = 0; e < experts; ++e) run(e);
  cuda::sync();
  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
  const double gflop = 2.0 * M * N * K * experts / 1e9;
  std::printf("  quant_gemm: %d experts x (%d,%d,%d): %.2f ms  %.2f TF/s  (%.1f GFLOP)\n",
              experts, M, N, K, ms, gflop / ms, gflop);
  return ms;
}



// ---------------- stage breakdown of the current prefill expert path -------------
// engine path per expert matrix: dequant Q4_K blocks -> f16 slab (dequant_q4k_f16_x8),
// f32 activations -> f16 (f32_to_half), then cublas f16 tensor-core GEMM (gemm_f16_nt_ld).
void bench_expert_path(cuda::Module& mod, int H, int I, int M, int experts, int iters) {
  cublas::init();
  void* k_dq = mod.kernel("dequant_q4k_f16_x8");
  void* k_f2h = mod.kernel("f32_to_half");
  const int rowb = q4k_row_bytes(H);
  uint32_t s = 9u;
  std::vector<unsigned char> w(static_cast<size_t>(I) * rowb);
  fill_q4k(w, s);
  cuda::Buffer dw(w.size());
  dw.upload(w.data(), w.size());
  cuda::Buffer df16(static_cast<size_t>(I) * H * 2);
  std::vector<float> a(static_cast<size_t>(M) * H);
  for (auto& x : a) {
    s = s * 1664525u + 1013904223u;
    x = (static_cast<float>(s >> 8) / 16777216.f) - 0.5f;
  }
  cuda::Buffer da(a.size() * 4), dah(static_cast<size_t>(M) * H * 2),
      dc(static_cast<size_t>(M) * I * 4);
  da.upload(a.data(), a.size() * 4);
  {
    long long n = static_cast<long long>(a.size());
    void* ps = da.data();
    void* pd = dah.data();
    void* args[] = {&ps, &pd, &n};
    cuda::launch(k_f2h, static_cast<int>((n + 255) / 256), 1, 1, 256, 1, 1, 0, args);
  }
  const long long nblk = static_cast<long long>(I) * (H / 256);
  const auto timeit_stage = [&](auto&& fn) {
    fn();
    cuda::sync();
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it)
      for (int e = 0; e < experts; ++e) fn();
    cuda::sync();
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
  };
  const double dq_ms = timeit_stage([&] {
    void* ps = dw.data();
    void* po = df16.data();
    long long nb = nblk;
    void* args[] = {&ps, &po, &nb};
    cuda::launch(k_dq, static_cast<int>((nblk + 7) / 8), 1, 1, 256, 1, 1, 0, args);
  });
  const double gemm_ms = timeit_stage([&] {
    cublas::gemm_f16_nt_ld(M, I, H, dah.data(), df16.data(), static_cast<float*>(dc.data()), I);
  });
  const double both_ms = timeit_stage([&] {
    void* ps = dw.data();
    void* po = df16.data();
    long long nb = nblk;
    void* args[] = {&ps, &po, &nb};
    cuda::launch(k_dq, static_cast<int>((nblk + 7) / 8), 1, 1, 256, 1, 1, 0, args);
    cublas::gemm_f16_nt_ld(M, I, H, dah.data(), df16.data(), static_cast<float*>(dc.data()), I);
  });
  // down shape: N=H, K=I (expert down projection)
  const int down_rowb = q4k_row_bytes(I);
  std::vector<unsigned char> wd(static_cast<size_t>(H) * down_rowb);
  fill_q4k(wd, s);
  cuda::Buffer dwd(wd.size());
  dwd.upload(wd.data(), wd.size());
  cuda::Buffer df16d(static_cast<size_t>(H) * I * 2);
  cuda::Buffer dcd(static_cast<size_t>(M) * H * 4);
  cuda::Buffer dah_d(static_cast<size_t>(M) * I * 2);
  std::vector<float> ad(static_cast<size_t>(M) * I, 0.1f);
  cuda::Buffer dad(ad.size() * 4);
  dad.upload(ad.data(), ad.size() * 4);
  {
    long long n = static_cast<long long>(ad.size());
    void* ps = dad.data();
    void* pd = dah_d.data();
    void* args[] = {&ps, &pd, &n};
    cuda::launch(k_f2h, static_cast<int>((n + 255) / 256), 1, 1, 256, 1, 1, 0, args);
  }
  const long long nblkd = static_cast<long long>(H) * (I / 256);
  const double down_dq = timeit_stage([&] {
    void* ps = dwd.data();
    void* po = df16d.data();
    long long nb = nblkd;
    void* args[] = {&ps, &po, &nb};
    cuda::launch(k_dq, static_cast<int>((nblkd + 7) / 8), 1, 1, 256, 1, 1, 0, args);
  });
  const double down_gemm = timeit_stage([&] {
    cublas::gemm_f16_nt_ld(M, H, I, dah_d.data(), df16d.data(),
                           static_cast<float*>(dcd.data()), H);
  });
  const double down_both = timeit_stage([&] {
    void* ps = dwd.data();
    void* po = df16d.data();
    long long nb = nblkd;
    void* args[] = {&ps, &po, &nb};
    cuda::launch(k_dq, static_cast<int>((nblkd + 7) / 8), 1, 1, 256, 1, 1, 0, args);
    cublas::gemm_f16_nt_ld(M, H, I, dah_d.data(), df16d.data(),
                           static_cast<float*>(dcd.data()), H);
  });
  // conjoined gate+up: one GEMM with n = 2*I (weights laid out as two contiguous I rows)
  cuda::Buffer df16x2(static_cast<size_t>(2) * I * H * 2);
  cuda::Buffer dcx2(static_cast<size_t>(M) * 2 * I * 4);
  const double gemm2_ms = timeit_stage([&] {
    cublas::gemm_f16_nt_ld(M, 2 * I, H, dah.data(), df16x2.data(),
                           static_cast<float*>(dcx2.data()), 2 * I);
  });
  const double layer_gflop = 2.0 * M * (I + I + H) * H / 1e9;   // gate+up+down per expert
  std::printf(
      "  [H=%d I=%d M=%d, %d experts] dequant %.2f ms (%.0f GB/s), gemm(1) %.2f ms, "
      "dq+gemm %.2f ms, gemm(2I) %.2f ms\n",
      H, I, M, experts, dq_ms,
      static_cast<double>(I) * H * 2.0 / 1e9 / (dq_ms / 1000.0), gemm_ms, both_ms, gemm2_ms);
  const double layer_ideal_ms = both_ms * 2.0 + down_both;
  std::printf("      down stage: dequant %.2f ms, gemm %.2f ms, dq+gemm %.2f ms\n", down_dq,
              down_gemm, down_both);
  std::printf("      ideal layer (256 experts, gate+up+down, no launch/gather overhead): "
              "%.2f ms => %.1f TF/s for 206 GFLOP\n",
              layer_ideal_ms, 206.0 / layer_ideal_ms);
  (void)layer_gflop;
}

}  // namespace

int main() {
  try {
    cuda::init();
  } catch (const std::exception& e) {
    std::printf("bench_moe_grouped: SKIPPED (%s)\n", e.what());
    return 0;
  }
  const std::string src = kernels::kQuantCommon + kernels::kQuantGemm;
  cuda::Module mod(cuda::compile_ptx(src, "moe_bench"));
  void* k_qg = mod.kernel("quant_gemm");

  // Real 35B MoE dimensions: hidden H, expert inter I, 256 experts, prefill chunk 512
  // tokens -> topk=8 => ~16 tokens routed per expert (m=16..128 depending on chunk).
  // Use H=4096, I=512 for the 35B (Qwen3.6-35B-A3B style) and m=128 (4096-token chunk
  // split over 256 experts with topk 8).
  const int experts = 256;
  for (int H : {2048}) {
    const int I = 512, M = 128;
    uint32_t s = 123u;
    std::vector<unsigned char> w(static_cast<size_t>(I) * q4k_row_bytes(H));
    fill_q4k(w, s);
    bench_quant_gemm(k_qg, w, I, H, M, experts, 1);
    std::vector<unsigned char> wd(static_cast<size_t>(H) * q4k_row_bytes(I));
    fill_q4k(wd, s);
    bench_quant_gemm(k_qg, wd, H, I, M, experts, 1);
  }
  {
    const std::string src2 = kernels::kQuantCommon + kernels::kDequantF16 + kernels::kF32ToHalf;
    cuda::Module mod2(cuda::compile_ptx(src2, "moe_stage"));
    bench_expert_path(mod2, 2048, 512, 128, 256, 1);
  }
  return g_fail ? 1 : 0;
}
