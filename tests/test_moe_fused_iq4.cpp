// ============================================================================
// engine/tests/test_moe_fused_iq4.cpp
//
// IQ4_XS (type 5) parity for the fused MoE decode kernels in kMoeFused:
//   moe_gateup_silu   (gate+up+silu, one active expert slot per blockIdx.y)
//   moe_down_scatter  (down + weighted scatter-add)
// qwen4exp-35B-A3B stores routed experts as gate/up IQ4_XS (type 23) and down
// Q4_K; adding T=5 to qrow_dot / qrows4 (kernels.h) lets the single-token
// decode path use these fused kernels instead of gather+dequant+gemm+silu.
//
// Shape: hidden=2048, inter=512, topk=8 -> one token, 8 slots.
// Synthetic deterministic weights:
//   gate/up : IQ4_XS random blocks (136 B / 256 values)
//   down    : Q4_K random blocks (144 B / 256 values)
//   + an IQ4_XS down set to also cover qrow_dot<5> with n_in=512.
// Reference: CPU dequant via engine/quant_iq.h (dequant_iq4_xs) + f64 dot, and
// a host mirror of the Q4_K block for the down weights.
//
// Checks:
//   - gate/up (type_g = type_u = 5) == CPU reference for every slot (rel_l2 <= 1e-5)
//   - down Q4_K (type_d = 0) with isolated token rows (idx = slot) == CPU ref
//   - down Q4_K with all 8 slots accumulating into one row (the real routing shape)
//   - down IQ4_XS (type_d = 5) with the same two routing shapes == CPU ref
//   - non-degenerate outputs, all finite
// Exit: 0 pass, 1 check failure, 2 exception, 3 not enough VRAM.
// Run:  build/test_moe_fused_iq4.exe [seed]
// ============================================================================
#include <algorithm>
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
#include "engine/quant_iq.h"

namespace {

int g_checks = 0, g_failures = 0;

void report(bool ok, const std::string& what, const std::string& detail = std::string()) {
  ++g_checks;
  if (!ok) ++g_failures;
  std::printf("[%s] %-70s %s\n", ok ? "PASS" : "FAIL", what.c_str(), detail.c_str());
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

struct Rng {
  uint64_t s = 0x9E3779B97F4A7C15ULL;
  uint32_t next() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return (uint32_t)(s >> 33); }
  float unif() { return (float)(next() >> 7) * (1.0f / 16777216.0f); }
};

// ---- IQ4_XS synthetic block (136 B): d, scales_h, scales_l[4], qs[128] ----
void make_iq4_xs_block(unsigned char* p, Rng& rng) {
  const uint16_t d = engine::fp16::float_to_half_bits(0.0002f + rng.unif() * 0.004f);
  p[0] = (unsigned char)(d & 0xFF); p[1] = (unsigned char)(d >> 8);
  const unsigned int sh = rng.next() & 0xFFFFu;
  p[2] = (unsigned char)(sh & 0xFF); p[3] = (unsigned char)((sh >> 8) & 0xFF);
  for (int i = 0; i < 4; ++i) p[4 + i] = (unsigned char)rng.next();
  for (int i = 0; i < 128; ++i) p[8 + i] = (unsigned char)rng.next();
}

// row = n_in/256 blocks (row stride is implicit; caller indexes row * sb * 136)
void fill_iq4_xs_rows(unsigned char* dst, int n_out, int sb, Rng& rng) {
  for (int n = 0; n < n_out; ++n)
    for (int b = 0; b < sb; ++b) make_iq4_xs_block(dst + ((size_t)n * sb + b) * 136, rng);
}

// ---- Q4_K synthetic block (144 B), same generator as test_ges_kernel.cpp ----
void make_q4k_block(unsigned char* p, Rng& rng) {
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

void fill_q4k_rows(unsigned char* dst, int n_out, int sb, Rng& rng) {
  for (int n = 0; n < n_out; ++n)
    for (int b = 0; b < sb; ++b) make_q4k_block(dst + ((size_t)n * sb + b) * 144, rng);
}

// f32 dequant of element e (0..255) of a Q4_K superblock (host mirror, test_ges_kernel)
float deq_q4k_f32(const unsigned char* p, int e) {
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

double q4k_row_dot(const unsigned char* W, size_t row, int n_in, const float* x) {
  const int sb = n_in / 256;
  const unsigned char* rp = W + row * (size_t)sb * 144;
  double acc = 0;
  for (int b = 0; b < sb; ++b)
    for (int k = 0; k < 256; ++k)
      acc += (double)deq_q4k_f32(rp + (size_t)b * 144, k) * (double)x[b * 256 + k];
  return acc;
}

double iq4_xs_row_dot_ref(const unsigned char* W, size_t row, int n_in, const float* x) {
  // dequant block by block and accumulate in double: the reference the kernel's
  // warp_reduce (float) is compared against.
  const int sb = n_in / 256;
  const unsigned char* rp = W + row * (size_t)sb * 136;
  std::vector<float> deq(256);
  double acc = 0;
  for (int b = 0; b < sb; ++b) {
    cpu::dequant_iq4_xs(rp + (size_t)b * 136, deq.data());
    for (int k = 0; k < 256; ++k) acc += (double)deq[k] * (double)x[b * 256 + k];
  }
  return acc;
}

double rel_l2(const float* a, const float* b, size_t n) {
  double num = 0, den = 0;
  for (size_t i = 0; i < n; ++i) {
    double d = (double)a[i] - (double)b[i];
    num += d * d; den += (double)b[i] * (double)b[i];
  }
  return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

int count_nonfinite(const std::vector<float>& v) {
  int n = 0;
  for (float f : v) if (!std::isfinite(f)) ++n;
  return n;
}

double vec_norm(const std::vector<float>& v) {
  double s = 0;
  for (float f : v) s += (double)f * f;
  return std::sqrt(s);
}

constexpr int kHidden = 2048;
constexpr int kInter = 512;
constexpr int kSlots = 8;
constexpr int kTiles = (kInter + 7) / 8;      // 64 gate/up CTAs per slot
constexpr int kDownFull = (kHidden + 7) / 8;  // 256 down CTAs per slot
constexpr int kThreads = 256;
constexpr int kSbH = kHidden / 256;           // 8 IQ4_XS blocks per gate/up row
constexpr int kSbI = kInter / 256;            // 2 blocks per down row
constexpr size_t kGuBytes = (size_t)kInter * kSbH * 136;   // 557056 per expert (IQ4_XS)
constexpr size_t kDownBytes = (size_t)kHidden * kSbI * 144; // 589824 per expert (Q4_K)
constexpr size_t kDownIqBytes = (size_t)kHidden * kSbI * 136; // 557056 per expert (IQ4_XS)

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const uint64_t seed = argc > 1 ? (uint64_t)std::strtoull(argv[1], nullptr, 10) : 20261219ULL;
  int rc = 2;
  try {
    std::printf("moe fused IQ4_XS test: hidden=%d inter=%d slots=%d (topk=8, 1 token) seed=%llu\n",
                kHidden, kInter, kSlots, (unsigned long long)seed);

    cuda::init();
    const cuda::MemInfo mi = cuda::mem_info();
    if (mi.free_bytes < (100ULL << 20)) {
      std::printf("SKIP: only %.2f MiB free VRAM\n", (double)mi.free_bytes / 1048576.0);
      return 3;
    }

    // ---- synthetic weights ----
    std::vector<unsigned char> Wg((size_t)kSlots * kGuBytes), Wu((size_t)kSlots * kGuBytes);
    std::vector<unsigned char> Wd((size_t)kSlots * kDownBytes);
    std::vector<unsigned char> WdIq((size_t)kSlots * kDownIqBytes);
    for (int e = 0; e < kSlots; ++e) {
      Rng rng; rng.s = seed + 0x9E3779B97F4A7C15ULL * (uint64_t)(e + 1);
      fill_iq4_xs_rows(Wg.data() + (size_t)e * kGuBytes, kInter, kSbH, rng);
      fill_iq4_xs_rows(Wu.data() + (size_t)e * kGuBytes, kInter, kSbH, rng);
      fill_q4k_rows(Wd.data() + (size_t)e * kDownBytes, kHidden, kSbI, rng);
      fill_iq4_xs_rows(WdIq.data() + (size_t)e * kDownIqBytes, kHidden, kSbI, rng);
    }

    Rng xrng; xrng.s = seed ^ 0xDEADBEEFCAFEULL;
    std::vector<float> x(kHidden);
    for (auto& v : x) v = (xrng.unif() * 2.0f - 1.0f) * 0.5f;
    std::vector<float> wts(kSlots);
    {
      float mx = -1e30f;
      for (int e = 0; e < kSlots; ++e) { wts[e] = (xrng.unif() * 2.0f - 1.0f) * 2.0f; mx = std::fmax(mx, wts[e]); }
      float sum = 0.f;
      for (int e = 0; e < kSlots; ++e) { wts[e] = std::exp(wts[e] - mx); sum += wts[e]; }
      for (int e = 0; e < kSlots; ++e) wts[e] /= sum;
    }

    cuda::Buffer wg_b(Wg.size()), wu_b(Wu.size()), wd_b(Wd.size()), wdiq_b(WdIq.size());
    wg_b.upload(Wg.data(), Wg.size()); wu_b.upload(Wu.data(), Wu.size());
    wd_b.upload(Wd.data(), Wd.size()); wdiq_b.upload(WdIq.data(), WdIq.size());
    cuda::Buffer x_b((size_t)kHidden * 4);
    x_b.upload(x.data(), x.size() * 4);
    cuda::Buffer wts_b((size_t)kSlots * 4);
    wts_b.upload(wts.data(), wts.size() * 4);
    cuda::Buffer act_b((size_t)kSlots * kInter * 4);
    cuda::Buffer xout_iso_b((size_t)kSlots * kHidden * 4);   // idx = slot
    cuda::Buffer xout_one_b((size_t)kHidden * 4);            // idx = 0 (real routing)

    // ptr arrays: slot e -> expert e weights (1 token, topk=8)
    std::vector<void*> hg(kSlots), hu(kSlots), hd(kSlots), hdiq(kSlots);
    for (int e = 0; e < kSlots; ++e) {
      hg[e] = (unsigned char*)wg_b.data() + (size_t)e * kGuBytes;
      hu[e] = (unsigned char*)wu_b.data() + (size_t)e * kGuBytes;
      hd[e] = (unsigned char*)wd_b.data() + (size_t)e * kDownBytes;
      hdiq[e] = (unsigned char*)wdiq_b.data() + (size_t)e * kDownIqBytes;
    }
    cuda::Buffer pg_b((size_t)kSlots * 8), pu_b((size_t)kSlots * 8), pd_b((size_t)kSlots * 8),
        pdiq_b((size_t)kSlots * 8);
    pg_b.upload(hg.data(), hg.size() * 8); pu_b.upload(hu.data(), hu.size() * 8);
    pd_b.upload(hd.data(), hd.size() * 8); pdiq_b.upload(hdiq.data(), hdiq.size() * 8);
    std::vector<int> idx_iso(kSlots), idx_one(kSlots, 0);
    for (int e = 0; e < kSlots; ++e) idx_iso[e] = e;
    cuda::Buffer idx_iso_b((size_t)kSlots * 4), idx_one_b((size_t)kSlots * 4);
    idx_iso_b.upload(idx_iso.data(), idx_iso.size() * 4);
    idx_one_b.upload(idx_one.data(), idx_one.size() * 4);

    // ---- NVRTC module: only the strings these kernels need ----
    std::string ptx;
    {
      const std::string src = kernels::kQuantCommon + kernels::kDequantIQ4 + kernels::kMoeFused;
      ptx = cuda::compile_ptx(src, "moe_fused_iq4_test.cu");
      std::printf("nvrtc: %zu bytes PTX from %zu B source\n", ptx.size(), src.size());
    }
    cuda::Module mod(ptx);
    void* fn_gate = mod.kernel("moe_gateup_silu");
    void* fn_down = mod.kernel("moe_down_scatter");
    void* fn_zero = mod.kernel("zero_fill");
    if (!fn_gate || !fn_down) throw std::runtime_error("kernel lookup failed");

    const int hid = kHidden, inter = kInter;
    const int tg = 5, tu = 5;

    auto launch_gate = [&](int type_g, int type_u) {
      void* pgp = pg_b.data(); void* pup = pu_b.data(); void* pi = idx_one_b.data();
      void* px = x_b.data(); void* pa = act_b.data();
      int h = hid, it = inter, a = type_g, b = type_u;
      void* args[] = {&pgp, &pup, &pi, &px, &pa, &h, &it, &a, &b};
      cuda::launch(fn_gate, kTiles, kSlots, 1, kThreads, 1, 1, 0, args);
    };
    auto launch_down = [&](void* dpdev, void* idxdev, void* outdev, int type_d, long long out_n) {
      // scatter-add: clear the output first (each down launch accumulates into it)
      void* pz = outdev; long long zn = out_n;
      void* zargs[] = {&pz, &zn};
      cuda::launch(fn_zero, 64, 1, 1, 256, 1, 1, 0, zargs);
      void* pdp = dpdev; void* pi = idxdev; void* pw = wts_b.data();
      void* pa = act_b.data(); void* po = outdev;
      int h = hid, it = inter, t = type_d;
      void* args[] = {&pdp, &pi, &pw, &pa, &po, &h, &it, &t};
      cuda::launch(fn_down, kDownFull, kSlots, 1, kThreads, 1, 1, 0, args);
    };
    auto get_act = [&]() {
      std::vector<float> v((size_t)kSlots * kInter);
      cuda::sync(); act_b.download(v.data(), v.size() * 4);
      return v;
    };
    auto get_xout = [&](cuda::Buffer& b, size_t n) {
      std::vector<float> v(n);
      cuda::sync(); b.download(v.data(), v.size() * 4);
      return v;
    };

    // ========================================================================
    // 1. gate/up with IQ4_XS (types 5/5)
    // ========================================================================
    launch_gate(tg, tu);
    const std::vector<float> act = get_act();
    {
      const double nrm = vec_norm(act);
      report(nrm > 1e-3 && count_nonfinite(act) == 0,
             "gate/up IQ4_XS non-degenerate + finite",
             sfmt("norm=%.3e nonfinite=%d", nrm, count_nonfinite(act)));
    }
    {
      std::vector<float> ref((size_t)kSlots * kInter);
      for (int e = 0; e < kSlots; ++e)
        for (int r = 0; r < kInter; ++r) {
          const double g = iq4_xs_row_dot_ref(Wg.data() + (size_t)e * kGuBytes, (size_t)r, kHidden, x.data());
          const double u = iq4_xs_row_dot_ref(Wu.data() + (size_t)e * kGuBytes, (size_t)r, kHidden, x.data());
          const float gf = (float)g;
          ref[(size_t)e * kInter + r] = (gf / (1.f + std::exp(-(double)gf))) * (float)u;
        }
      const double rl = rel_l2(act.data(), ref.data(), ref.size());
      report(rl <= 1e-5, "gate/up IQ4_XS matches CPU reference (all slots/rows)", sfmt("rel_l2=%.3e", rl));
      // CPU reference must be non-trivial too
      report(vec_norm(ref) > 1e-3, "CPU reference non-degenerate", sfmt("norm=%.3e", vec_norm(ref)));
    }

    // ========================================================================
    // 2. down Q4_K (type 0), isolated token rows: idx[slot] = slot
    // ========================================================================
    {
      launch_down(pd_b.data(), idx_iso_b.data(), xout_iso_b.data(), 0, (long long)kSlots * kHidden);
      const std::vector<float> out = get_xout(xout_iso_b, (size_t)kSlots * kHidden);
      std::vector<float> ref((size_t)kSlots * kHidden);
      for (int e = 0; e < kSlots; ++e)
        for (int r = 0; r < kHidden; ++r)
          ref[(size_t)e * kHidden + r] =
              (float)(wts[e] * q4k_row_dot(Wd.data() + (size_t)e * kDownBytes, (size_t)r, kInter,
                                           act.data() + (size_t)e * kInter));
      const double rl = rel_l2(out.data(), ref.data(), ref.size());
      report(rl <= 1e-5 && count_nonfinite(out) == 0,
             "down Q4_K isolated rows matches CPU reference", sfmt("rel_l2=%.3e", rl));
    }

    // ========================================================================
    // 3. down Q4_K, all slots into row 0 (the real routing shape; atomics)
    // ========================================================================
    {
      launch_down(pd_b.data(), idx_one_b.data(), xout_one_b.data(), 0, kHidden);
      const std::vector<float> out = get_xout(xout_one_b, (size_t)kHidden);
      std::vector<float> ref((size_t)kHidden, 0.f);
      for (int e = 0; e < kSlots; ++e)
        for (int r = 0; r < kHidden; ++r)
          ref[(size_t)r] +=
              (float)(wts[e] * q4k_row_dot(Wd.data() + (size_t)e * kDownBytes, (size_t)r, kInter,
                                           act.data() + (size_t)e * kInter));
      const double rl = rel_l2(out.data(), ref.data(), ref.size());
      report(rl <= 1e-5 && count_nonfinite(out) == 0,
             "down Q4_K scatter-add row 0 matches CPU reference", sfmt("rel_l2=%.3e", rl));
    }

    // ========================================================================
    // 4. down IQ4_XS (type 5): isolated rows and scatter-add
    // ========================================================================
    {
      launch_down(pdiq_b.data(), idx_iso_b.data(), xout_iso_b.data(), 5, (long long)kSlots * kHidden);
      const std::vector<float> out = get_xout(xout_iso_b, (size_t)kSlots * kHidden);
      std::vector<float> ref((size_t)kSlots * kHidden);
      for (int e = 0; e < kSlots; ++e)
        for (int r = 0; r < kHidden; ++r)
          ref[(size_t)e * kHidden + r] =
              (float)(wts[e] * iq4_xs_row_dot_ref(WdIq.data() + (size_t)e * kDownIqBytes, (size_t)r,
                                                  kInter, act.data() + (size_t)e * kInter));
      const double rl = rel_l2(out.data(), ref.data(), ref.size());
      report(rl <= 1e-5 && count_nonfinite(out) == 0,
             "down IQ4_XS isolated rows matches CPU reference", sfmt("rel_l2=%.3e", rl));

      launch_down(pdiq_b.data(), idx_one_b.data(), xout_one_b.data(), 5, kHidden);
      const std::vector<float> out1 = get_xout(xout_one_b, (size_t)kHidden);
      std::vector<float> ref1((size_t)kHidden, 0.f);
      for (int e = 0; e < kSlots; ++e)
        for (int r = 0; r < kHidden; ++r)
          ref1[(size_t)r] += (float)(wts[e] * iq4_xs_row_dot_ref(
                                       WdIq.data() + (size_t)e * kDownIqBytes, (size_t)r, kInter,
                                       act.data() + (size_t)e * kInter));
      const double rl1 = rel_l2(out1.data(), ref1.data(), ref1.size());
      report(rl1 <= 1e-5 && count_nonfinite(out1) == 0,
             "down IQ4_XS scatter-add row 0 matches CPU reference", sfmt("rel_l2=%.3e", rl1));
    }

    rc = g_failures ? 1 : 0;
  } catch (const std::exception& e) {
    std::printf("EXCEPTION: %s\n", e.what());
    rc = 2;
  }
  std::printf("RESULT %s (%d checks, %d failures)\n", g_failures ? "FAIL" : "ALL PASS", g_checks,
              g_failures);
  return rc;
}
