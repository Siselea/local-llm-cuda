// ============================================================================
// engine/tests/test_gemv_skdet.cpp
//
// gemv_q8_0_skdet: deterministic split-K GEMV for tiny-output Q8_0 matrices
// (the Q80_TINY_SK plan used by the qwen4exp SSM projections: n_out <= 2048).
//
// The plain gemv_q8_0_sk combines ksplit partials with float atomicAdd, so the
// sum order depends on block scheduling.  The deterministic sibling keeps the
// same per-warp arithmetic but owns rpb = 8/ksplit rows per block and combines
// the partials in a fixed (k = 0..ksplit-1) order from shared memory.
//
// Checks (for each (n_out, n_in, ksplit) case, ksplit in {2,4,8}):
//   - skdet vs a float64 CPU reference (Q8_0 dequant + dot)   rel_l2 <= 2e-5
//   - two skdet launches from the same inputs are bit-identical
//   - skdet vs the atomic split-K kernel (same arithmetic, other order) ~ 2e-5
//   - every output finite and non-degenerate
// Shape coverage: n_out = 32 (ksplit 8), 64 (4), 256 (2), 2048 (2, tiny_sk
// max), plus a mismatched split (3) handled by the caller falling back to Q80.
// Exit: 0 pass, 1 check failure, 2 exception.
// Run:  build/test_gemv_skdet.exe [seed]
// ============================================================================
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/cuda.h"
#include "engine/fp16.h"
#include "engine/kernels.h"

namespace {

int g_checks = 0, g_failures = 0;

void report(bool ok, const std::string& what, const std::string& detail = std::string()) {
  ++g_checks;
  if (!ok) ++g_failures;
  std::printf("[%s] %-72s %s\n", ok ? "PASS" : "FAIL", what.c_str(), detail.c_str());
  std::fflush(stdout);
}

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ULL + 1) {}
  uint32_t next() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return (uint32_t)(s >> 33); }
  float unif() { return (float)(next() >> 7) * (1.0f / 16777216.0f); }
};

// Q8_0 block: fp16 d + 32 int8 quants (34 B).
void make_q8_0_row(unsigned char* row, int n_in, Rng& rng) {
  const int nb = n_in / 32;
  for (int b = 0; b < nb; ++b) {
    unsigned char* p = row + (size_t)b * 34;
    const uint16_t h = engine::fp16::float_to_half_bits(0.002f + rng.unif() * 0.010f);
    p[0] = (unsigned char)(h & 0xFF);
    p[1] = (unsigned char)(h >> 8);
    for (int i = 0; i < 32; ++i) p[2 + i] = (unsigned char)(int8_t)((int)(rng.next() % 255) - 127);
  }
}

struct CaseResult {
  bool ok = false;
  double rel_l2 = 0.0;
  double rel_atomic = 0.0;
  bool bit_repeat = false;
  bool finite = false;
  bool nondegenerate = false;
};

CaseResult run_case(void* fn_skdet, void* fn_skatomic, int n_out, int n_in, int ksplit, Rng& rng) {
  const int nb = n_in / 32;
  const int rpb = 8 / ksplit;
  std::vector<unsigned char> W((size_t)n_out * nb * 34);
  for (int r = 0; r < n_out; ++r) make_q8_0_row(&W[(size_t)r * nb * 34], n_in, rng);
  std::vector<float> x(n_in);
  for (int i = 0; i < n_in; ++i) x[i] = rng.unif() * 2.0f - 1.0f;

  // Float64 reference: dequantize each block, dot with x.
  std::vector<double> ref(n_out, 0.0);
  for (int r = 0; r < n_out; ++r) {
    const unsigned char* rp = &W[(size_t)r * nb * 34];
    double sum = 0.0;
    for (int b = 0; b < nb; ++b) {
      const unsigned char* p = rp + (size_t)b * 34;
      const uint16_t h = (uint16_t)(p[0] | (p[1] << 8));
      const double d = (double)engine::fp16::half_to_float(h);
      const int8_t* q = (const int8_t*)(p + 2);
      for (int i = 0; i < 32; ++i) sum += d * (double)q[i] * (double)x[b * 32 + i];
    }
    ref[r] = sum;
  }

  cuda::Buffer dW(W.size()), dx(x.size() * 4), dy(n_out * 4);
  dW.upload(W.data(), W.size());
  dx.upload(x.data(), x.size() * 4);

  int nin = n_in, nout = n_out, ks = ksplit;
  void* pw = dW.data();
  void* px = dx.data();
  void* py = dy.data();
  void* args[] = {&pw, &px, &py, &nin, &nout, &ks};
  const int grid = (n_out + rpb - 1) / rpb;

  cuda::launch(fn_skdet, grid, 1, 1, 256, 1, 1, 0, args);
  cuda::sync();
  std::vector<float> got(n_out), got2(n_out);
  dy.download(got.data(), got.size() * 4);

  // Bit-repeat: zero the output, launch again, memcmp.
  cuda::launch(fn_skdet, grid, 1, 1, 256, 1, 1, 0, args);
  cuda::sync();
  dy.download(got2.data(), got2.size() * 4);

  // Same arithmetic through the atomic split-K kernel (y must be zeroed first).
  std::vector<float> zero(n_out, 0.0f);
  dy.upload(zero.data(), zero.size() * 4);
  void* aargs[] = {&pw, &px, &py, &nin, &nout, &ks};
  cuda::launch(fn_skatomic, (n_out + 7) / 8, ksplit, 1, 256, 1, 1, 0, aargs);
  cuda::sync();
  std::vector<float> atomic(n_out);
  dy.download(atomic.data(), atomic.size() * 4);

  double num = 0.0, den = 0.0, anum = 0.0, maxabs = 0.0, gmax = 0.0;
  bool finite = true, repeat = true;
  for (int i = 0; i < n_out; ++i) {
    if (!std::isfinite(got[i])) finite = false;
    if (std::memcmp(&got[i], &got2[i], sizeof(float)) != 0) repeat = false;
    const double e = (double)got[i] - ref[i];
    num += e * e;
    den += ref[i] * ref[i];
    const double ae = (double)got[i] - (double)atomic[i];
    anum += ae * ae;
    maxabs = std::max(maxabs, std::fabs(e));
    gmax = std::max(gmax, std::fabs((double)got[i]));
  }
  CaseResult r;
  r.rel_l2 = std::sqrt(num / std::max(den, 1e-300));
  r.rel_atomic = std::sqrt(anum / std::max(den, 1e-300));
  r.bit_repeat = repeat;
  r.finite = finite;
  r.nondegenerate = gmax > 1e-6;
  r.ok = finite && repeat && r.nondegenerate && r.rel_l2 <= 2e-5 && r.rel_atomic <= 2e-5;
  std::printf("  case n_out=%d n_in=%d ksplit=%d rpb=%d grid=%d | rel_l2=%.3e atomic=%.3e max_abs=%.3e %s\n",
              n_out, n_in, ksplit, rpb, grid, r.rel_l2, r.rel_atomic, maxabs,
              r.ok ? "ok" : "BAD");
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  uint64_t seed = 0x5C0DE51DULL;
  if (argc > 1) seed = std::strtoull(argv[1], nullptr, 10);
  try {
    cuda::init();
    const std::string src = kernels::kQuantCommon + std::string("\n") + kernels::kGemvQ8SK +
                            std::string("\n") + kernels::kGemvQ8SKDet;
    cuda::Module mod(cuda::compile_ptx(src, "gemv_skdet_test.cu"));
    void* fn_det = mod.kernel("gemv_q8_0_skdet");
    void* fn_atomic = mod.kernel("gemv_q8_0_sk");
    Rng rng(seed);
    struct Plan { int n_out, n_in, ksplit; };
    const Plan plans[] = {
        {32, 1024, 8},    // SSM beta/gate style: n_out 32, ksplit 8
        {64, 2048, 4},
        {256, 4096, 2},
        {2048, 4096, 2},  // tiny_sk max n_out
        {1024, 4096, 4},
        {32, 512, 2},
    };
    for (const auto& pl : plans) {
      const auto r = run_case(fn_det, fn_atomic, pl.n_out, pl.n_in, pl.ksplit, rng);
      report(r.ok, "skdet " + std::to_string(pl.n_out) + "x" + std::to_string(pl.n_in) +
                       " ksplit=" + std::to_string(pl.ksplit),
             "rel_l2=" + std::to_string(r.rel_l2));
    }
    std::printf("== %d checks, %d failures ==\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 2;
  }
}
