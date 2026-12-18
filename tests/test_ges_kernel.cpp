// ============================================================================
// engine/tests/test_ges_kernel.cpp
//
// GES - per-slot CTA budget + grid-stride row loop: parity + bench for the two
// kernels appended at the end of kMoeFused in include/engine/kernels.h:
//
//   moe_gateup_silu_ges  - moe_gateup_silu with a per-slot CTA budget
//   moe_down_scatter_ges - moe_down_scatter with a per-slot CTA budget
//
// Contract under test (matches the comment block at the kernels):
//   slot   = blockIdx.y
//   budget = slot_budget ? slot_budget[slot] : full     (clamped to full)
//   blockIdx.x >= budget returns at once; the blocks 0..budget-1 of the slot
//   walk its rows with a grid stride.
//     gate/up : full = tiles = (inter + 7) / 8     -> loop `t += budget`, 8 rows/tile
//     down    : full = (hidden + 7) / 8            -> loop `row += budget * nwarp`
//   (down keeps one warp per row exactly like moe_down_scatter, because the
//    qrow_t dot is a 32-lane warp reduction; nwarp = blockDim.x >> 5).
//
// Shape: hidden=2048, inter=512, topk=8 -> 8 slots, one token, one expert per
// slot, idx[slot] = 0 for all slots (so down does 8 atomic adds into the same
// output rows).  Weights are synthetic and deterministic:
//   * main set: all Q4_K (type 0), same generator as test_ges_prototype.cpp;
//   * extra:    Q4_K gate/up + Q6_K down (type 2) = the Q4_K_M mix.
//
// Checks
//   gate/up : baseline moe_gateup_silu (grid 64x8) -> act_base.
//     - baseline output is non-degenerate and act[slot0,row0] matches a CPU
//       f64 reference built from the raw blocks;
//     - moe_gateup_silu_ges with uniform budgets {1,2,3,4,7,8,16,32,64} is
//       bitwise identical (max abs diff <= 1e-6 required, bitwise reported);
//     - mixed slot_budget arrays ([1,2,4,8,16,32,64,64], [3,17,1,64,5,2,33,9]);
//     - slot_budget = nullptr falls back to the full budget;
//     - a budget larger than tiles is clamped to tiles (all 128, grid.x 128);
//     - per-slot probe: budget [1,1,1,1,1,1,1,0] computes slots 0..6 and
//       leaves slot 7's rows untouched (budget 0 = no work for that slot).
//   down : baseline moe_down_scatter (grid 256x8, Q4_K) -> xout_base.
//     - non-degenerate; then budgets {1,2,3,4,7,8,16,32,64,128,256}, mixed
//       arrays, nullptr fallback and a clamped 512 all match to rel_l2 <= 1e-4
//       (only the atomic order can differ);
//     - Q4_K_M mix: same with Q6_K down weights (type_d = 2).
//   bench : CUDA events, warm-up + median of `reps` batches of `iters` layers.
//     Uniform budget b applied to gate/up (grid.x = b) with down scaled
//     proportionally (grid.x = min(4b, 256), "fraction-matched") and also with
//     the very same numeric budget b for down ("same-b"); plus the existing
//     non-ges pair for reference.
//
// Run:  build/test_ges_kernel.exe [seed] [bench_iters] [bench_reps] [only_budget]
//       only_budget > 0 restricts the bench sweep to that single budget (for
//       long power / clock probes); checks still all run.
// Exit: 0 all checks pass, 1 check failure, 2 exception, 3 not enough VRAM.
// ============================================================================
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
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

void note(const std::string& what) {
  std::printf("[INFO] %s\n", what.c_str());
  std::fflush(stdout);
}

std::string sfmt(const char* fmt, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  return std::string(buf);
}

std::string join_ints(const std::vector<int>& v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) s += ",";
    s += std::to_string(v[i]);
  }
  return s + "]";
}

struct Rng {
  uint64_t s = 0x9E3779B97F4A7C15ULL;
  uint32_t next() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return (uint32_t)(s >> 33); }
  float unif() { return (float)(next() >> 7) * (1.0f / 16777216.0f); }
};

// ---- Q4_K synthetic superblock generation (same packing as test_ges_prototype) ----
// Block = 144 B: d (half), dmin (half), 12 scale/min bytes, 128 packed nibbles.
void make_block(unsigned char* p, Rng& rng) {
  const uint16_t db = engine::fp16::float_to_half_bits(0.0002f + rng.unif() * 0.005f);
  const uint16_t dminb = engine::fp16::float_to_half_bits(0.05f * (rng.unif() * 2.0f - 1.0f));
  p[0] = (unsigned char)(db & 0xFF); p[1] = (unsigned char)(db >> 8);
  p[2] = (unsigned char)(dminb & 0xFF); p[3] = (unsigned char)(dminb >> 8);
  uint8_t sc[8], mn[8];
  for (int j = 0; j < 8; ++j) { sc[j] = (uint8_t)(rng.next() % 64); mn[j] = (uint8_t)(rng.next() % 64); }
  for (int j = 0; j < 4; ++j) {
    p[4 + j]     = (unsigned char)(sc[j] | ((sc[j + 4] >> 6) & 0x3) << 6);
    p[4 + 4 + j] = (unsigned char)(mn[j] | ((mn[j + 4] >> 6) & 0x3) << 6);
    p[4 + 8 + j] = (unsigned char)((sc[j + 4] & 0xF) | ((mn[j + 4] & 0xF) << 4));
  }
  for (int i = 0; i < 128; ++i) p[16 + i] = (unsigned char)rng.next();
}

void fill_blocks(unsigned char* dst, int n_out, int sb, Rng& rng) {
  for (int n = 0; n < n_out; ++n)
    for (int b = 0; b < sb; ++b) make_block(dst + ((size_t)n * sb + b) * 144, rng);
}

// f32 dequant of element e (0..255) of a Q4_K superblock (host mirror of qrow_dot<0>)
float deq_f32(const unsigned char* p, int e) {
  float d    = engine::fp16::half_to_float((uint16_t)(p[0] | (p[1] << 8)));
  float dmin = engine::fp16::half_to_float((uint16_t)(p[2] | (p[3] << 8)));
  const int g = e >> 6, m = e & 31;
  const uint8_t byte = p[16 + g * 32 + m];
  const bool high = (e >> 5) & 1;
  const int nib = high ? (byte >> 4) : (byte & 0xF);
  const int j = g * 2 + (high ? 1 : 0);
  const unsigned char* q = p + 4;
  int s, b;
  if (j < 4) { s = q[j] & 63; b = q[j + 4] & 63; }
  else { s = (q[j + 4] & 0xF) | ((q[j - 4] >> 2) & 0x30); b = (q[j + 4] >> 4) | ((q[j] >> 2) & 0x30); }
  return d * (float)s * (float)nib - dmin * (float)b;
}

// ---- Q6_K synthetic superblock (210 B) as qrow_dot<2> reads it:
//   ql[128] | qh[64] | sc[16] (signed) | d (half) at +208.
// sc limited to [-16,15] and d ~ 2e-4..2.4e-3 so weights stay O(0.1) like the Q4_K set.
void make_q6k_block(unsigned char* p, Rng& rng) {
  for (int i = 0; i < 128; ++i) p[i] = (unsigned char)rng.next();
  for (int i = 0; i < 64; ++i) p[128 + i] = (unsigned char)rng.next();
  for (int i = 0; i < 16; ++i) p[192 + i] = (unsigned char)((int)(rng.next() % 32u) - 16);
  const uint16_t d = engine::fp16::float_to_half_bits(0.0002f + rng.unif() * 0.0022f);
  p[208] = (unsigned char)(d & 0xFF); p[209] = (unsigned char)(d >> 8);
}

void fill_q6k_blocks(unsigned char* dst, int n_out, int sb, Rng& rng) {
  for (int n = 0; n < n_out; ++n)
    for (int b = 0; b < sb; ++b) make_q6k_block(dst + ((size_t)n * sb + b) * 210, rng);
}

double rel_l2(const float* a, const float* b, size_t n) {
  double num = 0, den = 0;
  for (size_t i = 0; i < n; ++i) {
    double d = (double)a[i] - (double)b[i];
    num += d * d; den += (double)b[i] * (double)b[i];
  }
  return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

double vec_norm(const std::vector<float>& v) {
  double s = 0;
  for (float f : v) s += (double)f * f;
  return std::sqrt(s);
}

int count_nonfinite(const std::vector<float>& v) {
  int n = 0;
  for (float f : v) if (!std::isfinite(f)) ++n;
  return n;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.f;
  for (size_t i = 0; i < a.size(); ++i) m = std::fmax(m, std::fabs(a[i] - b[i]));
  return m;
}

bool bitwise_equal(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}

// CPU f64 dot of one Q4_K row of `W` against x (n_in must be a multiple of 256)
double q4k_row_dot(const unsigned char* W, size_t row, int n_in, const float* x) {
  const int sb = n_in / 256;
  const unsigned char* rp = W + row * (size_t)sb * 144;
  double acc = 0;
  for (int b = 0; b < sb; ++b)
    for (int k = 0; k < 256; ++k)
      acc += (double)deq_f32(rp + (size_t)b * 144, k) * (double)x[b * 256 + k];
  return acc;
}

// ---- model shape ----
constexpr int kHidden = 2048;
constexpr int kInter = 512;
constexpr int kSlots = 8;                     // topk=8, one token, one expert per slot
constexpr int kTiles = (kInter + 7) / 8;      // 64  gate/up CTAs per slot at full budget
constexpr int kDownFull = (kHidden + 7) / 8;  // 256 down CTAs per slot at full budget
constexpr int kThreads = 256;
constexpr int kSbH = kHidden / 256;           // 8 superblocks per gate/up row
constexpr int kSbI = kInter / 256;            // 2 superblocks per down row
constexpr size_t kGateBytes = (size_t)kInter * kSbH * 144;   // 589824
constexpr size_t kDownBytes = (size_t)kHidden * kSbI * 144;  // 589824
constexpr size_t kDown6Bytes = (size_t)kHidden * kSbI * 210; // 860160

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);   // unbuffered: a crash must not hide progress
  const uint64_t seed = argc > 1 ? (uint64_t)std::strtoull(argv[1], nullptr, 10) : 20261218ULL;
  const int iters = argc > 2 ? std::atoi(argv[2]) : 200;
  const int reps = argc > 3 ? std::atoi(argv[3]) : 7;
  int rc = 2;
  try {
    std::printf("GES CTA-budget kernel test: hidden=%d inter=%d slots=%d (topk=8, 1 token) "
                "seed=%llu bench_iters=%d bench_reps=%d\n",
                kHidden, kInter, kSlots, (unsigned long long)seed, iters, reps);
    std::printf("weights: gate %zu B + up %zu B + down %zu B per expert (Q4_K) = %.2f MiB; "
                "+ Q6_K down set %.2f MiB\n",
                kGateBytes, kGateBytes, kDownBytes,
                (double)(kSlots * (2 * kGateBytes + kDownBytes)) / 1048576.0,
                (double)(kSlots * kDown6Bytes) / 1048576.0);

    cuda::init();
    const auto& dev = cuda::device_info();
    const cuda::MemInfo mi = cuda::mem_info();
    std::printf("device: %s  sm_%d%d  %d SMs  %.2f GiB total / %.2f GiB free\n", dev.name.c_str(),
                dev.cc_major, dev.cc_minor, dev.sm_count, (double)mi.total_bytes / 1073741824.0,
                (double)mi.free_bytes / 1073741824.0);
    if (mi.free_bytes < (200ULL << 20)) {
      std::printf("SKIP: only %.2f GiB free VRAM (< 200 MiB margin)\n",
                  (double)mi.free_bytes / 1073741824.0);
      return 3;
    }

    // ---- synthetic weights (deterministic, fixed seed) ----
    std::vector<unsigned char> Wg((size_t)kSlots * kGateBytes), Wu((size_t)kSlots * kGateBytes),
        Wd((size_t)kSlots * kDownBytes);
    for (int e = 0; e < kSlots; ++e) {
      Rng rng; rng.s = seed + 0x9E3779B97F4A7C15ULL * (uint64_t)(e + 1);
      fill_blocks(Wg.data() + (size_t)e * kGateBytes, kInter, kSbH, rng);
      fill_blocks(Wu.data() + (size_t)e * kGateBytes, kInter, kSbH, rng);
      fill_blocks(Wd.data() + (size_t)e * kDownBytes, kHidden, kSbI, rng);
    }

    Rng xrng; xrng.s = seed ^ 0xDEADBEEFCAFEULL;
    std::vector<float> x(kHidden);
    for (auto& v : x) v = (xrng.unif() * 2.0f - 1.0f) * 0.5f;
    // route weights: softmax of random logits over the 8 active experts, sum == 1
    std::vector<float> wts(kSlots);
    {
      float mx = -1e30f;
      for (int e = 0; e < kSlots; ++e) { wts[e] = (xrng.unif() * 2.0f - 1.0f) * 2.0f; mx = std::fmax(mx, wts[e]); }
      float sum = 0.f;
      for (int e = 0; e < kSlots; ++e) { wts[e] = std::exp(wts[e] - mx); sum += wts[e]; }
      for (int e = 0; e < kSlots; ++e) wts[e] /= sum;
    }

    // input probe: non-degenerate inputs for parity to mean anything
    {
      double xnorm = 0, wgsum = 0, wdsum = 0;
      for (float v : x) xnorm += (double)v * v;
      for (size_t i = 0; i < Wg.size(); i += 251) wgsum += (double)Wg[i];
      for (size_t i = 0; i < Wd.size(); i += 251) wdsum += (double)Wd[i];
      std::printf("[INFO] input probe: xnorm=%.6e x[0]=%.6f Wgsum=%.0f Wdsum=%.0f wts[0]=%.6f "
                  "deq(Wg,0)=%.6f deq(Wd,0)=%.6f\n",
                  xnorm, (double)x[0], wgsum, wdsum, (double)wts[0], (double)deq_f32(Wg.data(), 0),
                  (double)deq_f32(Wd.data(), 0));
    }

    // ---- device buffers ----
    cuda::Buffer wg_b(Wg.size()), wu_b(Wu.size()), wd_b(Wd.size());
    wg_b.upload(Wg.data(), Wg.size()); wu_b.upload(Wu.data(), Wu.size()); wd_b.upload(Wd.data(), Wd.size());
    cuda::Buffer x_b((size_t)kHidden * 4);
    x_b.upload(x.data(), x.size() * 4);
    cuda::Buffer wts_b((size_t)kSlots * 4);
    wts_b.upload(wts.data(), wts.size() * 4);
    cuda::Buffer act_b((size_t)kSlots * kInter * 4);
    cuda::Buffer xout_b((size_t)kHidden * 4);

    // ptr arrays: gp/up/dp: kSlots pointers, each slot e -> expert e's weights (1 token, topk=8)
    std::vector<void*> hg(kSlots), hu(kSlots), hd(kSlots);
    for (int e = 0; e < kSlots; ++e) {
      hg[e] = (unsigned char*)wg_b.data() + (size_t)e * kGateBytes;
      hu[e] = (unsigned char*)wu_b.data() + (size_t)e * kGateBytes;
      hd[e] = (unsigned char*)wd_b.data() + (size_t)e * kDownBytes;
    }
    cuda::Buffer pg_b((size_t)kSlots * 8), pu_b((size_t)kSlots * 8), pd_b((size_t)kSlots * 8);
    pg_b.upload(hg.data(), hg.size() * 8);
    pu_b.upload(hu.data(), hu.size() * 8);
    pd_b.upload(hd.data(), hd.size() * 8);
    std::vector<int> hidx(kSlots, 0);          // all 8 experts accumulate into token row 0
    cuda::Buffer idx_b((size_t)kSlots * 4);
    idx_b.upload(hidx.data(), hidx.size() * 4);
    cuda::Buffer bud_b((size_t)kSlots * 4);    // reusable per-slot budget array

    // ---- NVRTC module: only the strings the new kernels need ----
    std::string ptx;
    {
      const std::string src = kernels::kQuantCommon + kernels::kMoeFused;
      const auto tc0 = std::chrono::steady_clock::now();
      ptx = cuda::compile_ptx(src, "ges_kernel_test.cu");
      std::printf("nvrtc: %zu bytes PTX from %zu B source in %.1f ms\n", ptx.size(), src.size(),
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count());
    }
    cuda::Module mod(ptx);
    void* fn_zero = mod.kernel("zero_fill");
    void* fn_gate_base = mod.kernel("moe_gateup_silu");
    void* fn_down_base = mod.kernel("moe_down_scatter");
    void* fn_gate_ges = mod.kernel("moe_gateup_silu_ges");
    void* fn_down_ges = mod.kernel("moe_down_scatter_ges");
    if (!fn_zero || !fn_gate_base || !fn_down_base || !fn_gate_ges || !fn_down_ges) {
      report(false, "kernel lookup (zero_fill, moe_gateup_silu[_ges], moe_down_scatter[_ges])",
             "missing symbol");
      throw std::runtime_error("kernel lookup failed");
    }
    note("kernel lookup: zero_fill, moe_gateup_silu, moe_down_scatter, moe_gateup_silu_ges, moe_down_scatter_ges OK");

    // ---- launch helpers (args = address of the local parameter copies, host contract) ----
    const int hid = kHidden, inter = kInter, tg = 0, tu = 0, td_q4 = 0, td_q6 = 2;
    const int tiles = kTiles, dnfull = kDownFull;

    auto launch_zero = [&]() {
      void* po = xout_b.data();
      long long n = kHidden;
      void* args[] = {&po, &n};
      cuda::launch(fn_zero, 16, 1, 1, kThreads, 1, 1, 0, args);
    };

    auto launch_gate_base = [&]() {
      void* pgp = pg_b.data(); void* pup = pu_b.data(); void* pi = idx_b.data();
      void* px = x_b.data(); void* pa = act_b.data();
      int h = hid, it = inter, a = tg, b = tu;
      void* args[] = {&pgp, &pup, &pi, &px, &pa, &h, &it, &a, &b};
      cuda::launch(fn_gate_base, tiles, kSlots, 1, kThreads, 1, 1, 0, args);
    };

    auto launch_gate_ges = [&](int gx, const int* budget) {
      void* pgp = pg_b.data(); void* pup = pu_b.data(); void* pi = idx_b.data();
      void* px = x_b.data(); void* pa = act_b.data();
      int h = hid, it = inter, a = tg, b = tu, tl = tiles;
      const int* pb = budget;
      void* args[] = {&pgp, &pup, &pi, &px, &pa, &h, &it, &a, &b, &pb, &tl};
      cuda::launch(fn_gate_ges, gx, kSlots, 1, kThreads, 1, 1, 0, args);
    };

    auto launch_down_base = [&](void* dpdev, int type_d) {
      void* pdp = dpdev; void* pi = idx_b.data(); void* pw = wts_b.data();
      void* pa = act_b.data(); void* po = xout_b.data();
      int h = hid, it = inter, t = type_d;
      void* args[] = {&pdp, &pi, &pw, &pa, &po, &h, &it, &t};
      cuda::launch(fn_down_base, dnfull, kSlots, 1, kThreads, 1, 1, 0, args);
    };

    auto launch_down_ges = [&](void* dpdev, int type_d, int max_budget, int gx, const int* budget) {
      void* pdp = dpdev; void* pi = idx_b.data(); void* pw = wts_b.data();
      void* pa = act_b.data(); void* po = xout_b.data();
      int h = hid, it = inter, t = type_d, mb = max_budget;
      const int* pb = budget;
      void* args[] = {&pdp, &pi, &pw, &pa, &po, &h, &it, &t, &pb, &mb};
      cuda::launch(fn_down_ges, gx, kSlots, 1, kThreads, 1, 1, 0, args);
    };

    auto get_act = [&]() {
      std::vector<float> v((size_t)kSlots * kInter);
      cuda::sync();
      act_b.download(v.data(), v.size() * 4);
      return v;
    };
    auto get_xout = [&]() {
      std::vector<float> v(kHidden);
      cuda::sync();
      xout_b.download(v.data(), v.size() * 4);
      return v;
    };

    // ========================================================================
    // 1. baseline gate/up (existing moe_gateup_silu, grid (64, 8))
    // ========================================================================
    launch_gate_base();
    const std::vector<float> act_base = get_act();
    {
      double nrm = 0; float mx = 0; size_t nz = 0;
      for (float v : act_base) { nrm += (double)v * v; mx = std::fmax(mx, std::fabs(v)); if (v != 0.f) ++nz; }
      nrm = std::sqrt(nrm);
      std::printf("[INFO] baseline gate/up: n=%zu norm=%.4e maxabs=%.4e nonzero=%zu nonfinite=%d\n",
                  act_base.size(), nrm, (double)mx, nz, count_nonfinite(act_base));
      report(nrm > 1e-3 && count_nonfinite(act_base) == 0 && nz > act_base.size() / 2,
             "baseline gate/up output non-degenerate",
             sfmt("norm=%.3e max=%.3e nonzero=%zu/%zu", nrm, (double)mx, nz, act_base.size()));
    }
    {   // CPU f64 reference for slot 0, row 0 (gate row 0 == Wg row 0 of expert 0)
      const double g0 = q4k_row_dot(Wg.data(), 0, kHidden, x.data());
      const double u0 = q4k_row_dot(Wu.data(), 0, kHidden, x.data());
      const float gf = (float)g0;
      const float ref = (gf / (1.f + std::exp(-(double)gf))) * (float)u0;
      const double got = (double)act_base[0];
      const double rel = std::fabs(got - (double)ref) / (std::fabs((double)ref) + 1e-12);
      report(rel < 1e-4, "baseline act[slot0,row0] == CPU f64 ref silu(g0)*u0",
             sfmt("g0=%.5f u0=%.5f ref=%.6f got=%.6f rel=%.2e", g0, u0, (double)ref, got, rel));
    }

    // ========================================================================
    // 2. gate/up _ges parity (uniform budgets, mixed arrays, nullptr, clamp)
    // ========================================================================
    const int gate_budgets[] = {1, 2, 3, 4, 7, 8, 16, 32, 64};
    bool gate_all_bitwise = true;
    for (int b : gate_budgets) {
      std::vector<int> hb(kSlots, b);
      bud_b.upload(hb.data(), hb.size() * 4);
      launch_gate_ges(b, (const int*)bud_b.data());
      const std::vector<float> a = get_act();
      const float md = max_abs_diff(a, act_base);
      const bool bitw = bitwise_equal(a, act_base);
      gate_all_bitwise = gate_all_bitwise && bitw;
      report(md <= 1e-6f, sfmt("gate/up _ges uniform budget=%-2d grid=(%d,%d)", b, b, kSlots),
             sfmt("maxabs=%.3e bitwise=%s", (double)md, bitw ? "YES" : "NO"));
    }
    report(gate_all_bitwise, "gate/up _ges: all 9 uniform budgets bitwise identical to baseline", "");

    const std::vector<std::vector<int>> mixed = {
        {1, 2, 4, 8, 16, 32, 64, 64},
        {3, 17, 1, 64, 5, 2, 33, 9},
    };
    for (const auto& hv : mixed) {
      const int gx = *std::max_element(hv.begin(), hv.end());
      bud_b.upload(hv.data(), hv.size() * 4);
      launch_gate_ges(gx, (const int*)bud_b.data());
      const std::vector<float> a = get_act();
      const float md = max_abs_diff(a, act_base);
      const bool bitw = bitwise_equal(a, act_base);
      gate_all_bitwise = gate_all_bitwise && bitw;
      report(md <= 1e-6f, sfmt("gate/up _ges mixed %s grid=(%d,%d)", join_ints(hv).c_str(), gx, kSlots),
             sfmt("maxabs=%.3e bitwise=%s", (double)md, bitw ? "YES" : "NO"));
    }

    {   // nullptr fallback -> full budget (== baseline)
      launch_gate_ges(kTiles, nullptr);
      const std::vector<float> a = get_act();
      const float md = max_abs_diff(a, act_base);
      const bool bitw = bitwise_equal(a, act_base);
      gate_all_bitwise = gate_all_bitwise && bitw;
      report(md <= 1e-6f, "gate/up _ges slot_budget=nullptr (grid=(64,8)) -> full budget",
             sfmt("maxabs=%.3e bitwise=%s", (double)md, bitw ? "YES" : "NO"));
    }
    {   // clamp: budget 128 > tiles 64
      std::vector<int> hc(kSlots, 128);
      bud_b.upload(hc.data(), hc.size() * 4);
      launch_gate_ges(128, (const int*)bud_b.data());
      const std::vector<float> a = get_act();
      const float md = max_abs_diff(a, act_base);
      const bool bitw = bitwise_equal(a, act_base);
      gate_all_bitwise = gate_all_bitwise && bitw;
      report(md <= 1e-6f, "gate/up _ges clamp: budget=128 > tiles=64 clamped, grid=(128,8)",
             sfmt("maxabs=%.3e bitwise=%s", (double)md, bitw ? "YES" : "NO"));
    }
    report(gate_all_bitwise, "gate/up _ges: every variant above bitwise identical to baseline", "");

    {   // per-slot probe: budget 0 for slot 7 -> its rows must stay untouched
      const std::vector<float> sent((size_t)kSlots * kInter, -777.f);
      cuda::sync();
      act_b.upload(sent.data(), sent.size() * 4);
      const std::vector<int> hb = {1, 1, 1, 1, 1, 1, 1, 0};
      bud_b.upload(hb.data(), hb.size() * 4);
      launch_gate_ges(1, (const int*)bud_b.data());
      const std::vector<float> a = get_act();
      bool ok = true;
      for (int s = 0; s < kSlots - 1; ++s)
        for (int r = 0; r < kInter; ++r)
          if (a[(size_t)s * kInter + r] != act_base[(size_t)s * kInter + r]) ok = false;
      int untouched = 0, equals_base = 0;
      for (int r = 0; r < kInter; ++r) {
        if (a[(size_t)(kSlots - 1) * kInter + r] == -777.f) ++untouched;
        if (a[(size_t)(kSlots - 1) * kInter + r] == act_base[(size_t)(kSlots - 1) * kInter + r]) ++equals_base;
      }
      report(ok && untouched == kInter && equals_base == 0,
             "gate/up _ges per-slot probe budget=[1,1,1,1,1,1,1,0]: slots 0-6 ok, slot 7 untouched",
             sfmt("untouched_slot7=%d/%d", untouched, kInter));
    }

    // ========================================================================
    // 3. baseline down (existing moe_down_scatter, grid (256, 8), Q4_K)
    // ========================================================================
    cuda::sync();
    act_b.upload(act_base.data(), act_base.size() * 4);   // restore after the probe
    launch_zero();
    launch_down_base(pd_b.data(), td_q4);
    const std::vector<float> xout_base = get_xout();
    {
      const double nrm = vec_norm(xout_base);
      float mx = 0; size_t nz = 0;
      for (float v : xout_base) { mx = std::fmax(mx, std::fabs(v)); if (v != 0.f) ++nz; }
      std::printf("[INFO] baseline down (Q4_K, 8 slots atomic-add into row 0): norm=%.4e maxabs=%.4e "
                  "nonzero=%zu nonfinite=%d\n", nrm, (double)mx, nz, count_nonfinite(xout_base));
      report(nrm > 1e-3 && count_nonfinite(xout_base) == 0,
             "baseline down output non-degenerate",
             sfmt("norm=%.3e max=%.3e nonzero=%zu/%d", nrm, (double)mx, nz, kHidden));
    }

    // ========================================================================
    // 4. down _ges parity, Q4_K (uniform budgets, mixed, nullptr, clamp)
    // ========================================================================
    const int down_budgets[] = {1, 2, 3, 4, 7, 8, 16, 32, 64, 128, 256};
    for (int b : down_budgets) {
      std::vector<int> hb(kSlots, b);
      bud_b.upload(hb.data(), hb.size() * 4);
      launch_zero();
      launch_down_ges(pd_b.data(), td_q4, kDownFull, b, (const int*)bud_b.data());
      const std::vector<float> y = get_xout();
      const double rl = rel_l2(y.data(), xout_base.data(), kHidden);
      const float md = max_abs_diff(y, xout_base);
      report(rl <= 1e-4, sfmt("down _ges uniform budget=%-3d grid=(%d,%d) type=Q4_K", b, b, kSlots),
             sfmt("rel_l2=%.3e maxabs=%.3e", rl, (double)md));
    }
    for (const auto& hv : mixed) {
      const int gx = *std::max_element(hv.begin(), hv.end());
      bud_b.upload(hv.data(), hv.size() * 4);
      launch_zero();
      launch_down_ges(pd_b.data(), td_q4, kDownFull, gx, (const int*)bud_b.data());
      const std::vector<float> y = get_xout();
      const double rl = rel_l2(y.data(), xout_base.data(), kHidden);
      report(rl <= 1e-4, sfmt("down _ges mixed %s grid=(%d,%d) type=Q4_K", join_ints(hv).c_str(), gx, kSlots),
             sfmt("rel_l2=%.3e maxabs=%.3e", rl, (double)max_abs_diff(y, xout_base)));
    }
    {   // nullptr fallback -> full budget
      launch_zero();
      launch_down_ges(pd_b.data(), td_q4, kDownFull, kDownFull, nullptr);
      const std::vector<float> y = get_xout();
      const double rl = rel_l2(y.data(), xout_base.data(), kHidden);
      report(rl <= 1e-4, "down _ges slot_budget=nullptr (grid=(256,8)) -> full budget",
             sfmt("rel_l2=%.3e", rl));
    }
    {   // clamp: budget 512 > max_budget 256
      std::vector<int> hc(kSlots, 512);
      bud_b.upload(hc.data(), hc.size() * 4);
      launch_zero();
      launch_down_ges(pd_b.data(), td_q4, kDownFull, 512, (const int*)bud_b.data());
      const std::vector<float> y = get_xout();
      const double rl = rel_l2(y.data(), xout_base.data(), kHidden);
      report(rl <= 1e-4, "down _ges clamp: budget=512 > max_budget=256 clamped, grid=(512,8)",
             sfmt("rel_l2=%.3e", rl));
    }

    // ========================================================================
    // 5. Q4_K_M-style mix: Q4_K gate/up (already in act_b) + Q6_K down (type 2)
    // ========================================================================
    std::vector<unsigned char> Wd6((size_t)kSlots * kDown6Bytes);
    for (int e = 0; e < kSlots; ++e) {
      Rng rng; rng.s = seed ^ (0xA24BAED4963EE407ULL * (uint64_t)(e + 1));
      fill_q6k_blocks(Wd6.data() + (size_t)e * kDown6Bytes, kHidden, kSbI, rng);
    }
    cuda::Buffer wd6_b(Wd6.size());
    wd6_b.upload(Wd6.data(), Wd6.size());
    std::vector<void*> hd6(kSlots);
    for (int e = 0; e < kSlots; ++e) hd6[e] = (unsigned char*)wd6_b.data() + (size_t)e * kDown6Bytes;
    cuda::Buffer pd6_b((size_t)kSlots * 8);
    pd6_b.upload(hd6.data(), hd6.size() * 8);

    launch_zero();
    launch_down_base(pd6_b.data(), td_q6);
    const std::vector<float> xout_base6 = get_xout();
    {
      const double nrm = vec_norm(xout_base6);
      float mx = 0; size_t nz = 0;
      for (float v : xout_base6) { mx = std::fmax(mx, std::fabs(v)); if (v != 0.f) ++nz; }
      std::printf("[INFO] baseline down (Q6_K mix): norm=%.4e maxabs=%.4e nonzero=%zu nonfinite=%d\n",
                  nrm, (double)mx, nz, count_nonfinite(xout_base6));
      report(nrm > 1e-3 && count_nonfinite(xout_base6) == 0,
             "baseline down Q6_K (type_d=2) output non-degenerate",
             sfmt("norm=%.3e max=%.3e", nrm, (double)mx));
    }
    for (int b : {1, 2, 4, 8, 16, 32, 64, 128, 256}) {
      std::vector<int> hb(kSlots, b);
      bud_b.upload(hb.data(), hb.size() * 4);
      launch_zero();
      launch_down_ges(pd6_b.data(), td_q6, kDownFull, b, (const int*)bud_b.data());
      const std::vector<float> y = get_xout();
      const double rl = rel_l2(y.data(), xout_base6.data(), kHidden);
      report(rl <= 1e-4, sfmt("down _ges uniform budget=%-3d grid=(%d,%d) type=Q6_K (mix)", b, b, kSlots),
             sfmt("rel_l2=%.3e", rl));
    }
    {
      const std::vector<int> hv = {1, 2, 4, 8, 16, 32, 64, 64};
      bud_b.upload(hv.data(), hv.size() * 4);
      launch_zero();
      launch_down_ges(pd6_b.data(), td_q6, kDownFull, 64, (const int*)bud_b.data());
      const std::vector<float> y = get_xout();
      const double rl = rel_l2(y.data(), xout_base6.data(), kHidden);
      report(rl <= 1e-4, sfmt("down _ges mixed %s grid=(64,%d) type=Q6_K (mix)", join_ints(hv).c_str(), kSlots),
             sfmt("rel_l2=%.3e", rl));
    }

    // ========================================================================
    // 6. bench: CUDA events, median over `reps` batches of `iters` layers
    // ========================================================================
    auto bench_events_us = [&](auto&& enqueue, int inner, int outer) -> double {
      for (int i = 0; i < 20; ++i) enqueue();
      cuda::sync();
      std::vector<double> v;
      v.reserve((size_t)outer);
      for (int r = 0; r < outer; ++r) {
        cuda::Event e0, e1;
        e0.record();
        for (int i = 0; i < inner; ++i) enqueue();
        e1.record();
        e1.synchronize();
        v.push_back(e0.elapsed_ms(e1) * 1000.0 / (double)inner);
      }
      std::sort(v.begin(), v.end());
      return v[v.size() / 2];
    };

    note("bench: clock warm-up (800 full layers)");
    for (int i = 0; i < 800; ++i) { launch_zero(); launch_gate_base(); launch_down_base(pd_b.data(), td_q4); }
    cuda::sync();

    const double us_base_gate = bench_events_us([&] { launch_gate_base(); }, iters, reps);
    const double us_base_down = bench_events_us([&] { launch_zero(); launch_down_base(pd_b.data(), td_q4); }, iters, reps);
    const double us_base_layer = bench_events_us([&] {
      launch_zero(); launch_gate_base(); launch_down_base(pd_b.data(), td_q4);
    }, iters, reps);
    std::printf("\nBENCH base (existing moe_gateup_silu + moe_down_scatter, grid 64x8 / 256x8, Q4_K): "
                "gate %.1f us | down+zero %.1f us | layer %.1f us\n",
                us_base_gate, us_base_down, us_base_layer);

    std::vector<int> sweep = {64, 32, 16, 8, 7, 4, 2, 1};
    if (argc > 4) {
      const int only = std::atoi(argv[4]);
      if (only > 0) sweep.assign(1, only);
    }
    const bool full_sweep = sweep.size() > 1;
    struct BenchRow { int b, gxg, gxd; double us_gate, us_down, us_layer, us_layer_same; };
    std::vector<BenchRow> rows;
    cuda::Buffer bud_g_b((size_t)kSlots * 4), bud_d_b((size_t)kSlots * 4), bud_same_b((size_t)kSlots * 4);
    for (int b : sweep) {
      const int gxd = std::min(4 * b, kDownFull);   // proportional: 4x more down CTAs at full budget
      std::vector<int> hg(kSlots, b), hd(kSlots, gxd), hs(kSlots, b);
      bud_g_b.upload(hg.data(), hg.size() * 4);
      bud_d_b.upload(hd.data(), hd.size() * 4);
      bud_same_b.upload(hs.data(), hs.size() * 4);
      cuda::sync();
      const double us_gate = bench_events_us([&] {
        launch_gate_ges(b, (const int*)bud_g_b.data());
      }, iters, reps);
      const double us_down = bench_events_us([&] {
        launch_zero();
        launch_down_ges(pd_b.data(), td_q4, kDownFull, gxd, (const int*)bud_d_b.data());
      }, iters, reps);
      const double us_layer = bench_events_us([&] {
        launch_zero();
        launch_gate_ges(b, (const int*)bud_g_b.data());
        launch_down_ges(pd_b.data(), td_q4, kDownFull, gxd, (const int*)bud_d_b.data());
      }, iters, reps);
      const double us_layer_same = bench_events_us([&] {
        launch_zero();
        launch_gate_ges(b, (const int*)bud_g_b.data());
        launch_down_ges(pd_b.data(), td_q4, kDownFull, b, (const int*)bud_same_b.data());
      }, iters, reps);
      rows.push_back({b, b, gxd, us_gate, us_down, us_layer, us_layer_same});
      std::printf("[bench] budget=%-2d done: gate %.1f us  down %.1f us  layer %.1f us  layer(both=%d) %.1f us\n",
                  b, us_gate, us_down, us_layer, b, us_layer_same);
    }

    std::printf("\n");
    std::printf("BENCH _ges (CUDA events, median of %d reps x %d layers; Q4_K; hidden=%d inter=%d slots=%d; 1 token)\n",
                reps, iters, kHidden, kInter, kSlots);
    std::printf("  gate budget b -> gate grid.x = b (of 64); 'down grid' = min(4b,256) = fraction-matched down budget;\n");
    std::printf("  'same-b' = the SAME slot_budget array [b]*8 given to both kernels (down grid.x = b).\n");
    std::printf("  %-8s %-10s %-10s %10s %12s %11s %14s %9s\n", "budget", "gate grid", "down grid",
                "gate us", "down+zero us", "layer us", "layer same-b us", full_sweep ? "vs full" : "vs row1");
    for (const auto& r : rows) {
      std::printf("  %-8d %-10d %-10d %10.1f %12.1f %11.1f %14.1f %8.2fx\n", r.b, r.gxg, r.gxd,
                  r.us_gate, r.us_down, r.us_layer, r.us_layer_same,
                  r.us_layer / rows[0].us_layer);
    }
    std::printf("  base(non-ges)    64         256            %.1f %12.1f %11.1f %14s %8.2fx\n",
                us_base_gate, us_base_down, us_base_layer, "-", us_base_layer / rows[0].us_layer);
    std::printf("  NOTE: 'down+zero us' includes the zero_fill launch; 'layer us' = zero + gate + down (the whole MoE layer).\n");
    std::printf("  NOTE: full-budget _ges row (b=64) vs non-ges base measures the wrapper/grid-stride overhead.\n");

    std::printf("\n%s: %d/%d checks passed (seed=%llu iters=%d reps=%d)\n",
                g_failures == 0 ? "ALL PASS" : "FAILURES", g_checks - g_failures, g_checks,
                (unsigned long long)seed, iters, reps);
    rc = g_failures == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: %s (seed=%llu iters=%d reps=%d)\n", e.what(), (unsigned long long)seed,
                 iters, reps);
    std::printf("\nFAILURES: %d/%d checks passed before the exception\n", g_checks - g_failures, g_checks);
    rc = 2;
  }
  // Teardown order matters: every cuda::Buffer above is destroyed when the try
  // scope unwinds, so cuda::shutdown() must run after it.
  cuda::shutdown();
  return rc;
}
