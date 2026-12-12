// engine/tests/test_ges_prototype.cpp
// ============================================================================
// GES (Grouped Expert Splitting) prototype.
//
// Idea under test: split one MoE layer into one independent task per expert and
// give each expert its own group of accelerator units (CTA slots on the SM
// array), with gate/up/silu/down fused into a single persistent kernel per
// expert instead of one launch per expert per matrix.  Sum the per-expert
// partials at the end (atomicAdd weighted reduce).
//
// Model shape (Huihui-35B-A3B Q4_K_M, engine/docs/sprint-12gb/*.json):
//   hidden = 2048, expert_feed_forward_length = 512, Q4_K_M weights.
// This prototype runs 8 experts with top-8 == every slot active, i.e. the GES
// worst case (active experts == expert units).  Q4_K_M bytes per expert:
//   gate 512x2048 + up 512x2048 + down 2048x512 = 3 * 589824 B = 1.69 MiB.
//
// Paths compared, all for ONE MoE layer, one token (decode, n = 1):
//   A  gemv_q4k chain (legacy product path, engine/src/runner.cpp:3567)
//        zero + per expert {gemv gate, gemv up, silu_mul, gemv down, axpy}
//        = 41 launches
//   B  q4km_gemv_decode chain (t4 GEMV, same chain shape)
//        = 41 launches
//   C  moe_gateup_silu + moe_down_scatter (current product fused path,
//      engine/include/engine/kernels.h:2223/2240) = 3 launches
//   D  GES fused single kernel (this file) = 2 launches
//
// Parity: GES output vs A, vs C and vs a CPU f64 reference (rel_l2 <= 1e-5).
// Bench:  decode n=1 per-layer us + projected tok/s; prefill n=256 tok/s.
//
// Build (from engine/):  bash build.sh test_ges_prototype.exe
// Run:                   ./build/test_ges_prototype.exe [seed] [ctas_per_expert] [iters]
// ============================================================================
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "engine/cuda.h"
#include "engine/fp16.h"
#include "engine/kernels.h"
#include "engine/q4km_kernels.h"

namespace {

int g_checks = 0, g_failures = 0;

void report(bool ok, const std::string& what, double metric, double thr) {
  ++g_checks;
  if (!ok) ++g_failures;
  std::printf("[%s] %-58s", ok ? "PASS" : "FAIL", what.c_str());
  if (metric >= 0) std::printf("  rel = %.3e (thr %.0e)", metric, thr);
  std::printf("\n");
  std::fflush(stdout);
}

void note(const std::string& what) {
  std::printf("[INFO] %s\n", what.c_str());
  std::fflush(stdout);
}

struct Rng {
  uint64_t s = 0x9E3779B97F4A7C15ULL;
  uint32_t next() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return (uint32_t)(s >> 33); }
  // next() yields 31 bits (s >> 33); unif() must divide 24 of them by 2^24 to
  // cover [0,1).  The original >> 8 kept only 23 bits, so unif() lived in
  // [0, 0.5): every x was negative, every gate pre-activation g <= 0 with
  // |g| ~ 1000, exp(-g) overflowed, silu(g) underflowed to -0 and ALL parity
  // checks were vacuous (every output zero).  Found via the output probe below.
  float unif() { return (float)(next() >> 7) * (1.0f / 16777216.0f); }
};

// ---- Q4_K synthetic superblock generation (same packing as test_q4km_kernels) ----
void make_block(unsigned char* p, Rng& rng, int mode) {
  uint16_t db, dminb;
  if (mode == 0) {
    // Realistic-ish Q4_K_M block: deq = d*s*q - dmin*m must be able to go
    // NEGATIVE, so dmin is signed (an all-negative dmin forced deq >= 0 and,
    // with the unif() bug above, drove every silu into underflow).  Scales are
    // kept small so gate pre-activations stay inside f32 silu's linear region
    // (exp overflows f32 at g < -88; measured |g| < ~70 for this generator).
    db    = engine::fp16::float_to_half_bits(0.0002f + rng.unif() * 0.005f);
    dminb = engine::fp16::float_to_half_bits(0.05f * (rng.unif() * 2.0f - 1.0f));
  } else {
    auto rnd_half = [&]() {
      uint32_t s = rng.next() & 1u, e = rng.next() % 4u, m = rng.next() & 0x3FFu;
      return (uint16_t)((s << 15) | (e << 10) | m);
    };
    db = rnd_half(); dminb = rnd_half();
  }
  p[0] = (unsigned char)(db & 0xFF); p[1] = (unsigned char)(db >> 8);
  p[2] = (unsigned char)(dminb & 0xFF); p[3] = (unsigned char)(dminb >> 8);
  uint8_t sc[8], mn[8];
  static const int edge[4] = { 0, 1, 62, 63 };
  for (int j = 0; j < 8; ++j) {
    sc[j] = mode == 0 ? (uint8_t)(rng.next() % 64) : (uint8_t)edge[rng.next() & 3];
    mn[j] = mode == 0 ? (uint8_t)(rng.next() % 64) : (uint8_t)edge[rng.next() & 3];
  }
  for (int j = 0; j < 4; ++j) {
    p[4 + j]     = (unsigned char)(sc[j] | ((sc[j + 4] >> 6) & 0x3) << 6);
    p[4 + 4 + j] = (unsigned char)(mn[j] | ((mn[j + 4] >> 6) & 0x3) << 6);
    p[4 + 8 + j] = (unsigned char)((sc[j + 4] & 0xF) | ((mn[j + 4] & 0xF) << 4));
  }
  for (int i = 0; i < 128; ++i) p[16 + i] = (unsigned char)rng.next();
}

void fill_blocks(unsigned char* dst, int n_out, int sb, Rng& rng, int mode) {
  for (int n = 0; n < n_out; ++n)
    for (int b = 0; b < sb; ++b)
      make_block(dst + ((size_t)n * sb + b) * 144, rng, mode);
}

// f32 dequant of element e (0..255) of a superblock, mirroring kernel arithmetic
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

double rel_l2(const float* a, const float* b, size_t n) {
  double num = 0, den = 0;
  for (size_t i = 0; i < n; ++i) {
    double d = (double)a[i] - (double)b[i];
    num += d * d; den += (double)b[i] * (double)b[i];
  }
  return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

// ---- model shape ----
constexpr int kHidden  = 2048;
constexpr int kInter   = 512;
constexpr int kExperts = 8;      // top-8 == all slots active (GES worst case)
constexpr int kSbH     = kHidden / 256;   // 8 superblocks per gate/up row
constexpr int kSbI     = kInter / 256;    // 2 superblocks per down row
constexpr size_t kGateBytes = (size_t)kInter * kSbH * 144;   // 589824
constexpr size_t kDownBytes = (size_t)kHidden * kSbI * 144;  // 589824

// ============================================================================
// GES NVRTC source
// ============================================================================
const char* kGesSrc = R"cuda(
// ---- GES prototype ---------------------------------------------------------
// Q4_K row dot with the SAME arithmetic order as gemv_q4k (8 elements per lane,
// one 256-element superblock per step, f32 accumulation, warp shuffle reduce),
// so GES-vs-legacy parity is limited only by the reduction order.
__device__ __forceinline__ float ges_qrow_dot(const unsigned char* __restrict__ W, int row,
                                              const float* __restrict__ x, int n_in, int lane) {
  const int sb_count = n_in >> 8;
  const int k0 = lane * 8;
  const int g = k0 >> 6, r = k0 & 63, half = r >> 5, l0 = r & 31;
  const int sub = g * 2 + half;
  const unsigned char* rp = W + (long long)row * sb_count * 144;
  float acc = 0.f;
  for (int sb = 0; sb < sb_count; ++sb) {
    const unsigned char* p = rp + sb * 144;
    const float d = half_to_float(*(const unsigned short*)(p));
    const float dmin = half_to_float(*(const unsigned short*)(p + 2));
    int sc = 0, mn = 0;
    q4k_scale_min(sub, p + 4, &sc, &mn);
    const float scale = d * (float)sc, bias = dmin * (float)mn;
    const unsigned char* q = p + 16 + g * 32 + l0;
    const float* xp = x + (sb << 8) + k0;
    float lp = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int byte = q[i];
      const int nib = half ? (byte >> 4) : (byte & 0xF);
      lp += (scale * (float)nib - bias) * xp[i];
    }
    acc += lp;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  return acc;   // valid in lane 0
}

extern "C" __global__ void ges_zero_f32(float* __restrict__ p, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long stride = (long long)gridDim.x * blockDim.x;
  for (long long k = i; k < n; k += stride) p[k] = 0.f;
}

// y += w * b
extern "C" __global__ void ges_axpy_w(float* __restrict__ y, const float* __restrict__ b,
                                      float w, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long stride = (long long)gridDim.x * blockDim.x;
  for (long long k = i; k < n; k += stride) y[k] += w * b[k];
}

// ges_fused_layer: ONE launch per MoE layer.  grid = experts * ctas_per_expert,
// so every expert owns a fixed group of CTA slots ("its own accelerator units")
// and runs gate -> up -> silu -> down as one persistent kernel over one matrix
// chain: act = silu(Wg x) * (Wu x);  y += w_e * Wd act.
//
// Every CTA of an expert must be co-resident, because phase 2 spins on bars[e]
// until all ctas_per_expert CTAs of that expert finished phase 1.  The grid is
// sized for that on a 28-SM GA106; the bounded spin turns a violated residency
// assumption into a countable timeout (timeouts[e]) instead of a hard hang.
extern "C" __global__ void ges_fused_layer(const unsigned char* __restrict__ Wg,
                                           const unsigned char* __restrict__ Wu,
                                           const unsigned char* __restrict__ Wd,
                                           const float* __restrict__ x,
                                           const float* __restrict__ wroute,
                                           float* __restrict__ act,
                                           int* __restrict__ bars,
                                           int* __restrict__ timeouts,
                                           float* __restrict__ y,
                                           int hidden, int inter, int ctas_per_expert,
                                           int ticket_base) {
  extern __shared__ float sx[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int e = blockIdx.x / ctas_per_expert;         // which expert this CTA serves
  const int c = blockIdx.x - e * ctas_per_expert;     // unit index inside the group
  const int stride = ctas_per_expert * 8;             // rows advanced per step (8 warps)
  const long long gstride = (long long)(hidden >> 8) * 144;
  const long long dstride = (long long)(inter >> 8) * 144;
  const unsigned char* wg = Wg + (long long)e * inter * gstride;
  const unsigned char* wu = Wu + (long long)e * inter * gstride;
  const unsigned char* wd = Wd + (long long)e * hidden * dstride;

  for (int i = tid; i < hidden; i += blockDim.x) sx[i] = x[i];
  __syncthreads();

  float* ae = act + (long long)e * inter;
  for (int i = c * 8 + warp; i < inter; i += stride) {
    const float gv = ges_qrow_dot(wg, i, sx, hidden, lane);
    const float uv = ges_qrow_dot(wu, i, sx, hidden, lane);
    if (lane == 0) ae[i] = (gv / (1.f + expf(-gv))) * uv;
  }

  __syncthreads();
  __threadfence();               // publish act[] to the other CTAs of this expert
  if (tid == 0) {
    atomicAdd(&bars[e], 1);
    const int target = ticket_base + ctas_per_expert;
    int spin = 0;
    while (*(volatile int*)&bars[e] < target) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
      __nanosleep(64);
#endif
      if (++spin > 4000000) { atomicAdd(&timeouts[e], 1); break; }
    }
  }
  __threadfence();
  __syncthreads();

  const float w = wroute[e];
  for (int r = c * 8 + warp; r < hidden; r += stride) {
    const float v = ges_qrow_dot(wd, r, ae, inter, lane);
    if (lane == 0) atomicAdd(&y[r], w * v);
  }
}
)cuda";

template <class F>
double bench_us(F&& enqueue, int iters) {
  for (int i = 0; i < 25; ++i) enqueue();
  cuda::sync();
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) enqueue();
  cuda::sync();
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)iters;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);  // unbuffered: a crash must not hide progress
  const uint64_t seed = argc > 1 ? (uint64_t)std::strtoull(argv[1], nullptr, 10) : 20261212ULL;
  const int ctas_arg  = argc > 2 ? std::atoi(argv[2]) : 3;
  const int iters     = argc > 3 ? std::atoi(argv[3]) : 100;
  int rc = 2;
  try {
    std::printf("GES prototype: hidden=%d inter=%d experts=%d top=%d seed=%llu ctas=%d iters=%d\n",
                kHidden, kInter, kExperts, kExperts, (unsigned long long)seed, ctas_arg, iters);
    std::printf("weights: gate %zu B + up %zu B + down %zu B per expert (Q4_K_M) = %.2f MiB/layer\n",
                kGateBytes, kGateBytes, kDownBytes,
                (double)(kExperts * (2 * kGateBytes + kDownBytes)) / 1048576.0);

    cuda::init();
    const auto& dev = cuda::device_info();
    const cuda::MemInfo mi = cuda::mem_info();
    std::printf("device: %s  sm_%d%d  %d SMs  %.2f GiB total / %.2f GiB free\n", dev.name.c_str(),
                dev.cc_major, dev.cc_minor, dev.sm_count,
                (double)mi.total_bytes / 1073741824.0, (double)mi.free_bytes / 1073741824.0);
    // prototype footprint is ~40 MiB; require a small margin, never load a model
    if (mi.free_bytes < (200ULL << 20)) {
      std::printf("SKIP: only %.2f GiB free VRAM (< 200 MiB margin)\n",
                  (double)mi.free_bytes / 1073741824.0);
      return 3;
    }

    // ---- synthetic Q4_K_M expert weights ----
    std::vector<unsigned char> Wg(kExperts * kGateBytes), Wu(kExperts * kGateBytes),
                               Wd(kExperts * kDownBytes);
    for (int e = 0; e < kExperts; ++e) {
      Rng rng; rng.s = seed + 0x9E3779B97F4A7C15ULL * (uint64_t)(e + 1);
      fill_blocks(Wg.data() + (size_t)e * kGateBytes, kInter, kSbH, rng, 0);
      fill_blocks(Wu.data() + (size_t)e * kGateBytes, kInter, kSbH, rng, 0);
      fill_blocks(Wd.data() + (size_t)e * kDownBytes, kHidden, kSbI, rng, 0);
    }

    Rng xrng; xrng.s = seed ^ 0xDEADBEEFCAFEULL;
    std::vector<float> x(kHidden);
    for (auto& v : x) v = (xrng.unif() * 2.0f - 1.0f) * 0.5f;
    // route weights: softmax of random logits over the 8 active experts, sum == 1
    std::vector<float> wroute(kExperts);
    {
      float mx = -1e30f;
      for (int e = 0; e < kExperts; ++e) { wroute[e] = (xrng.unif() * 2.0f - 1.0f) * 2.0f; mx = std::fmax(mx, wroute[e]); }
      float sum = 0.f;
      for (int e = 0; e < kExperts; ++e) { wroute[e] = std::exp(wroute[e] - mx); sum += wroute[e]; }
      for (int e = 0; e < kExperts; ++e) wroute[e] /= sum;
    }

    // Input-magnitude probe (localizes an all-zero-output failure): every input
    // to the f64 reference must be non-degenerate for parity to mean anything.
    {
      double xnorm = 0, wgsum = 0, wdsum = 0;
      for (float v : x) xnorm += (double)v * v;
      for (size_t i = 0; i < Wg.size(); i += 251) wgsum += (double)Wg[i];
      for (size_t i = 0; i < Wd.size(); i += 251) wdsum += (double)Wd[i];
      std::printf("[INFO] input probe: xnorm=%.6e x[0]=%.6f Wgsum=%.0f Wdsum=%.0f "
                  "wroute[0]=%.6f deq(Wg,0)=%.6f deq(Wg,64)=%.6f deq(Wd,0)=%.6f\n",
                  xnorm, (double)x[0], wgsum, wdsum, (double)wroute[0],
                  (double)deq_f32(Wg.data(), 0), (double)deq_f32(Wg.data(), 64),
                  (double)deq_f32(Wd.data(), 0));
      std::fflush(stdout);
    }

    // ---- device buffers ----
    cuda::Buffer wg_b(Wg.size()), wu_b(Wu.size()), wd_b(Wd.size());
    wg_b.upload(Wg.data(), Wg.size()); wu_b.upload(Wu.data(), Wu.size()); wd_b.upload(Wd.data(), Wd.size());
    cuda::Buffer x_b((size_t)kHidden * 4);
    x_b.upload(x.data(), x.size() * 4);
    cuda::Buffer wr_b((size_t)kExperts * 4);
    wr_b.upload(wroute.data(), wroute.size() * 4);
    cuda::Buffer act_b((size_t)kExperts * kInter * 4);
    cuda::Buffer y_b((size_t)kHidden * 4);
    cuda::Buffer bar_b((size_t)2 * kExperts * 4);      // bars[E] then timeouts[E]
    {
      std::vector<int> zeros(2 * kExperts, 0);
      bar_b.upload(zeros.data(), zeros.size() * 4);
    }
    // per-expert scratch for the legacy chains
    cuda::Buffer g_b((size_t)kInter * 4), u_b((size_t)kInter * 4), xd_b((size_t)kHidden * 4);

    // pointer arrays for the product fused pair (kernels.h:2223/2240)
    std::vector<const unsigned char*> hg(kExperts), hu(kExperts), hd(kExperts);
    for (int e = 0; e < kExperts; ++e) {
      hg[e] = (const unsigned char*)wg_b.data() + (size_t)e * kGateBytes;
      hu[e] = (const unsigned char*)wu_b.data() + (size_t)e * kGateBytes;
      hd[e] = (const unsigned char*)wd_b.data() + (size_t)e * kDownBytes;
    }
    cuda::Buffer pg_b((size_t)kExperts * 8), pu_b((size_t)kExperts * 8), pd_b((size_t)kExperts * 8);
    pg_b.upload(hg.data(), hg.size() * 8);
    pu_b.upload(hu.data(), hu.size() * 8);
    pd_b.upload(hd.data(), hd.size() * 8);
    std::vector<int> hidx(kExperts);
    for (int e = 0; e < kExperts; ++e) hidx[e] = 0;    // all experts accumulate into row 0
    cuda::Buffer idx_b((size_t)kExperts * 4);
    idx_b.upload(hidx.data(), hidx.size() * 4);

    // ---- NVRTC module ----
    std::string src = kernels::kQuantCommon + kGesSrc + kernels::kGemvQ4K + kernels::kSiluMul +
                      kernels::kMoeFused + q4km::kGemvDecode + q4km::kGemmPrefill;
    bool have_moe = true;
    std::string ptx;
    const auto tc0 = std::chrono::steady_clock::now();
    try {
      ptx = cuda::compile_ptx(src, "ges_test.cu");
    } catch (const std::exception& e) {
      note(std::string("full module failed to compile (") + e.what() +
           ") -- retrying without kernels::kMoeFused; baseline C is skipped");
      have_moe = false;
      src = kernels::kQuantCommon + kGesSrc + kernels::kGemvQ4K + kernels::kSiluMul +
            q4km::kGemvDecode + q4km::kGemmPrefill;
      ptx = cuda::compile_ptx(src, "ges_test.cu");
    }
    std::printf("nvrtc: %zu bytes PTX in %.1f ms\n", ptx.size(),
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count());
    cuda::Module mod(ptx);
    void* fn_zero   = mod.kernel("ges_zero_f32");
    void* fn_axpy   = mod.kernel("ges_axpy_w");
    void* fn_fused  = mod.kernel("ges_fused_layer");
    void* fn_gemv   = mod.kernel("gemv_q4k");
    void* fn_silu   = mod.kernel("silu_mul");
    void* fn_g0     = mod.kernel("q4km_gemv_decode");
    void* fn_gemm   = mod.kernel("q4km_gemm_prefill");
    void* fn_gup    = have_moe ? mod.kernel("moe_gateup_silu") : nullptr;
    void* fn_dsc    = have_moe ? mod.kernel("moe_down_scatter") : nullptr;
    if (!fn_zero || !fn_axpy || !fn_fused || !fn_gemv || !fn_silu || !fn_g0 || !fn_gemm) {
      report(false, "kernel lookup (ges/gemv/silu/decode/gemm)", -1, -1);
      std::printf("\nFAILURES: %d/%d\n", g_failures, g_checks);
      return 1;
    }

    // ---- launch parameter copies ----
    const int hidden = kHidden, inter = kInter, type0 = 0;
    const int blk = 256;
    const int gx_g = (kInter + 7) / 8;
    const int gx_d = (kHidden + 7) / 8;
    const long long n_hidden = kHidden;
    const q4km::GemvCfg cfg_g = q4km::gemv_decode_cfg(kHidden, kInter);   // 8 KiB staged x
    const q4km::GemvCfg cfg_d = q4km::gemv_decode_cfg(kInter, kHidden);   // 2 KiB staged act
    const size_t shared_x = (size_t)kHidden * 4;                         // GES stages x

    const float* xp = (const float*)x_b.data();
    float* yp = (float*)y_b.data();
    float* actp = (float*)act_b.data();
    int* barsp = (int*)bar_b.data();
    int* top = barsp + kExperts;
    const unsigned char* Wg_dev = (const unsigned char*)wg_b.data();
    const unsigned char* Wu_dev = (const unsigned char*)wu_b.data();
    const unsigned char* Wd_dev = (const unsigned char*)wd_b.data();
    const float* wrp = (const float*)wr_b.data();
    const unsigned char* const* gdev = (const unsigned char* const*)pg_b.data();
    const unsigned char* const* udev = (const unsigned char* const*)pu_b.data();
    const unsigned char* const* ddev = (const unsigned char* const*)pd_b.data();
    const int* idxdev = (const int*)idx_b.data();

    // GES barrier tickets are monotonic across the whole run (bars[] is never
    // reset), so a fused launch never needs a second zeroing kernel.
    int ticket = 0;

    // ---- per-layer launch sequences (decode, one token) ----
    auto do_zero = [&](float* p, long long n) {
      float* zp = p; long long zn = n;
      void* a[] = { (void*)&zp, (void*)&zn };
      cuda::launch(fn_zero, 16, 1, 1, blk, 1, 1, 0, a);
    };

    auto enqueue_A = [&](float* yd) {   // legacy gemv_q4k chain, 41 launches
      do_zero(yd, n_hidden);
      for (int e = 0; e < kExperts; ++e) {
        const unsigned char* wg = (const unsigned char*)wg_b.data() + (size_t)e * kGateBytes;
        const unsigned char* wu = (const unsigned char*)wu_b.data() + (size_t)e * kGateBytes;
        const unsigned char* wd = (const unsigned char*)wd_b.data() + (size_t)e * kDownBytes;
        float* gp = (float*)g_b.data(); float* up = (float*)u_b.data(); float* dp = (float*)xd_b.data();
        int ni = kHidden, no = kInter;
        void* a1[] = { (void*)&wg, (void*)&xp, (void*)&gp, (void*)&ni, (void*)&no };
        void* a2[] = { (void*)&wu, (void*)&xp, (void*)&up, (void*)&ni, (void*)&no };
        cuda::launch(fn_gemv, gx_g, 1, 1, blk, 1, 1, 0, a1);
        cuda::launch(fn_gemv, gx_g, 1, 1, blk, 1, 1, 0, a2);
        long long total = kInter;
        void* a3[] = { (void*)&gp, (void*)&up, (void*)&gp, (void*)&total };
        cuda::launch(fn_silu, (kInter + 255) / 256, 1, 1, blk, 1, 1, 0, a3);
        int ni2 = kInter, no2 = kHidden;
        void* a4[] = { (void*)&wd, (void*)&gp, (void*)&dp, (void*)&ni2, (void*)&no2 };
        cuda::launch(fn_gemv, gx_d, 1, 1, blk, 1, 1, 0, a4);
        float wv = wroute[e];
        long long nh = kHidden;
        void* a5[] = { (void*)&yd, (void*)&dp, (void*)&wv, (void*)&nh };
        cuda::launch(fn_axpy, 16, 1, 1, blk, 1, 1, 0, a5);
      }
    };

    auto enqueue_B = [&](float* yd) {   // t4 q4km_gemv_decode chain, 41 launches
      do_zero(yd, n_hidden);
      for (int e = 0; e < kExperts; ++e) {
        const unsigned char* wg = (const unsigned char*)wg_b.data() + (size_t)e * kGateBytes;
        const unsigned char* wu = (const unsigned char*)wu_b.data() + (size_t)e * kGateBytes;
        const unsigned char* wd = (const unsigned char*)wd_b.data() + (size_t)e * kDownBytes;
        float* gp = (float*)g_b.data(); float* up = (float*)u_b.data(); float* dp = (float*)xd_b.data();
        int ni = kHidden, no = kInter;
        void* a1[] = { (void*)&wg, (void*)&xp, (void*)&gp, (void*)&ni, (void*)&no };
        void* a2[] = { (void*)&wu, (void*)&xp, (void*)&up, (void*)&ni, (void*)&no };
        cuda::launch(fn_g0, cfg_g.grid_x, 1, 1, cfg_g.block, 1, 1, cfg_g.shared, a1);
        cuda::launch(fn_g0, cfg_g.grid_x, 1, 1, cfg_g.block, 1, 1, cfg_g.shared, a2);
        long long total = kInter;
        void* a3[] = { (void*)&gp, (void*)&up, (void*)&gp, (void*)&total };
        cuda::launch(fn_silu, (kInter + 255) / 256, 1, 1, blk, 1, 1, 0, a3);
        int ni2 = kInter, no2 = kHidden;
        void* a4[] = { (void*)&wd, (void*)&gp, (void*)&dp, (void*)&ni2, (void*)&no2 };
        cuda::launch(fn_g0, cfg_d.grid_x, 1, 1, cfg_d.block, 1, 1, cfg_d.shared, a4);
        float wv = wroute[e];
        long long nh = kHidden;
        void* a5[] = { (void*)&yd, (void*)&dp, (void*)&wv, (void*)&nh };
        cuda::launch(fn_axpy, 16, 1, 1, blk, 1, 1, 0, a5);
      }
    };

    auto enqueue_C = [&](float* yd) {   // product fused pair, 3 launches
      do_zero(yd, n_hidden);
      if (!have_moe) return;
      void* a1[] = { (void*)&gdev, (void*)&udev, (void*)&idxdev, (void*)&xp, (void*)&actp,
                     (void*)&hidden, (void*)&inter, (void*)&type0, (void*)&type0 };
      cuda::launch(fn_gup, gx_g, kExperts, 1, blk, 1, 1, 0, a1);
      const float* wtp = wrp;
      void* a2[] = { (void*)&ddev, (void*)&idxdev, (void*)&wtp, (void*)&actp, (void*)&yd,
                     (void*)&hidden, (void*)&inter, (void*)&type0 };
      cuda::launch(fn_dsc, gx_d, kExperts, 1, blk, 1, 1, 0, a2);
    };

    auto enqueue_GES = [&](float* yd, int ctas) {   // GES fused, 2 launches
      do_zero(yd, n_hidden);
      int cta = ctas, tb = ticket;
      ticket += ctas;
      void* a[] = { (void*)&Wg_dev, (void*)&Wu_dev, (void*)&Wd_dev, (void*)&xp, (void*)&wrp,
                    (void*)&actp, (void*)&barsp, (void*)&top, (void*)&yd,
                    (void*)&hidden, (void*)&inter, (void*)&cta, (void*)&tb };
      cuda::launch(fn_fused, kExperts * ctas, 1, 1, blk, 1, 1, shared_x, a);
    };

    // ---- CPU f64 reference for one token ----
    std::vector<float> y_ref(kHidden, 0.0f);
    {
      std::vector<double> yacc(kHidden, 0.0), act(kInter);
      for (int e = 0; e < kExperts; ++e) {
        const unsigned char* wg = Wg.data() + (size_t)e * kGateBytes;
        const unsigned char* wu = Wu.data() + (size_t)e * kGateBytes;
        const unsigned char* wd = Wd.data() + (size_t)e * kDownBytes;
        for (int i = 0; i < kInter; ++i) {
          const unsigned char* rg = wg + (size_t)i * kSbH * 144;
          const unsigned char* ru = wu + (size_t)i * kSbH * 144;
          double g = 0, u = 0;
          for (int b = 0; b < kSbH; ++b)
            for (int k = 0; k < 256; ++k) {
              const int kk = b * 256 + k;
              g += (double)deq_f32(rg + (size_t)b * 144, k) * (double)x[kk];
              u += (double)deq_f32(ru + (size_t)b * 144, k) * (double)x[kk];
            }
          act[i] = (g / (1.0 + std::exp(-g))) * u;
        }
        for (int r = 0; r < kHidden; ++r) {
          const unsigned char* rd = wd + (size_t)r * kSbI * 144;
          double acc = 0;
          for (int b = 0; b < kSbI; ++b)
            for (int k = 0; k < 256; ++k)
              acc += (double)deq_f32(rd + (size_t)b * 144, k) * act[b * 256 + k];
          yacc[r] += (double)wroute[e] * acc;
        }
      }
      for (int i = 0; i < kHidden; ++i) y_ref[i] = (float)yacc[i];
    }

    // ---- parity ----
    std::vector<float> y_A(kHidden), y_C(kHidden), y_G(kHidden);
    cuda::Buffer yA_b((size_t)kHidden * 4), yC_b((size_t)kHidden * 4), yG_b((size_t)kHidden * 4);
    enqueue_A((float*)yA_b.data()); cuda::sync();
    yA_b.download(y_A.data(), y_A.size() * 4);
    enqueue_C((float*)yC_b.data()); cuda::sync();
    yC_b.download(y_C.data(), y_C.size() * 4);
    enqueue_GES((float*)yG_b.data(), ctas_arg); cuda::sync();
    yG_b.download(y_G.data(), y_G.size() * 4);

    report(rel_l2(y_G.data(), y_A.data(), kHidden) < 1e-5,
           "GES vs legacy gemv_q4k chain (A)", rel_l2(y_G.data(), y_A.data(), kHidden), 1e-5);
    if (have_moe)
      report(rel_l2(y_G.data(), y_C.data(), kHidden) < 1e-5,
             "GES vs product fused pair (C)", rel_l2(y_G.data(), y_C.data(), kHidden), 1e-5);
    report(rel_l2(y_G.data(), y_ref.data(), kHidden) < 1e-4,
           "GES vs CPU f64 reference", rel_l2(y_G.data(), y_ref.data(), kHidden), 1e-4);
    report(rel_l2(y_A.data(), y_ref.data(), kHidden) < 1e-4,
           "legacy A vs CPU f64 reference", rel_l2(y_A.data(), y_ref.data(), kHidden), 1e-4);

    // Output-magnitude probe: guards against a degenerate (all-zero) weight or
    // reference silently making every parity check pass with rel = 0.
    {
      double nref = 0, nA = 0, maxdiff = 0;
      for (int i = 0; i < kHidden; ++i) {
        nref += (double)y_ref[i] * y_ref[i];
        nA += (double)y_A[i] * y_A[i];
        const double d = std::fabs((double)y_A[i] - (double)y_ref[i]);
        if (d > maxdiff) maxdiff = d;
      }
      std::printf("[INFO] output probe: ||y_ref||=%.6e ||y_A||=%.6e max|y_A-y_ref|=%.6e "
                  "y_ref[0]=%.17g y_A[0]=%.17g\n",
                  std::sqrt(nref), std::sqrt(nA), maxdiff, (double)y_ref[0], (double)y_A[0]);
      // Inline f64 recompute of expert-0/row-0 gate dot: if this is nonzero while
      // y_ref is zero, the reference block itself is not running as written.
      double g0 = 0;
      for (int b = 0; b < kSbH; ++b)
        for (int k = 0; k < 256; ++k)
          g0 += (double)deq_f32(Wg.data() + (size_t)b * 144, k) * (double)x[b * 256 + k];
      std::printf("[INFO] inline g0(expert0,row0)=%.17g\n", g0);
      if (!(nref > 0)) report(false, "CPU f64 reference is non-degenerate", -1, -1);
    }

    // co-residency evidence: any spin timeout means phase 2 read a partial act
    {
      std::vector<int> hb(2 * kExperts, 0);
      bar_b.download(hb.data(), hb.size() * 4);
      int tmo = 0;
      for (int e = 0; e < kExperts; ++e) tmo += hb[kExperts + e];
      report(tmo == 0, "GES barrier co-residency (spin timeouts == 0)", (double)tmo, 0);
    }

    // Clock ramp: a cold RTX 3060 sits near 300 MHz for the first few ms of
    // work, so whichever path is timed first would look worse than it is.  Burn
    // ~200 ms of real MoE work (all chains) before the first timed region.
    for (int i = 0; i < 40; ++i) { enqueue_A(yp); enqueue_GES(yp, ctas_arg); }
    if (have_moe)
      for (int i = 0; i < 40; ++i) enqueue_C(yp);
    cuda::sync();

    // ---- decode bench (one token, one MoE layer) ----
    const double mb = (double)(kExperts * (2 * kGateBytes + kDownBytes)) / 1048576.0;
    const int bn = 8;   // MoE layers resident on the GPU in the current 8/40 split
    auto row = [&](const char* name, int launches, double us, const char* extra) {
      std::printf("  %-34s %3d  %9.1f  %7.1f  %8.0f  %s\n", name, launches, us,
                  mb / (us * 1e-3), 1e6 / (us * bn), extra);
    };
    std::printf("\nbench decode (one token, top-8 of 8 experts, one MoE layer, %d iters):\n", iters);
    std::printf("  %-34s %3s  %9s  %7s  %8s\n", "path", "lch", "us/layer", "GB/s", "tok/s*");
    const double us_A = bench_us([&] { enqueue_A(yp); }, iters);
    const double us_B = bench_us([&] { enqueue_B(yp); }, iters);
    double us_C = -1, us_G = -1, us_G1 = -1, us_G2 = -1, us_G4 = -1, us_G7 = -1;
    if (have_moe) us_C = bench_us([&] { enqueue_C(yp); }, iters);
    us_G = bench_us([&] { enqueue_GES(yp, ctas_arg); }, iters);
    row("A gemv_q4k chain (legacy)", 41, us_A, "");
    row("B q4km_gemv_decode chain", 41, us_B, "");
    if (have_moe) row("C gateup+down_scatter (product)", 3, us_C, "");
    row("D GES fused (this kernel)", 2, us_G, "");
    std::printf("  * tok/s = 1e6/(us*%d): projected decode rate if all %d GPU MoE layers used this path\n",
                bn, bn);

    std::printf("\n  speedups (per layer, >1 means faster):\n");
    std::printf("    D/A = %.2fx   D/B = %.2fx", us_A / us_G, us_B / us_G);
    if (have_moe) std::printf("   D/C = %.2fx   C/A = %.2fx", us_C / us_G, us_A / us_C);
    std::printf("\n");

    // ---- ctas_per_expert sweep (unit granularity) ----
    std::printf("\nbench GES unit sweep (ctas per expert = SM slots per expert, %d CTAs/SM cap on %d SMs):\n",
                28 / kExperts + 1, dev.sm_count);
    std::printf("  %-10s %-8s %9s  %8s  %8s\n", "ctas", "grid", "us/layer", "GB/s", "vsD");
    const int sweep[] = { 1, 2, 3, 4, 7 };
    for (int cs : sweep) {
      std::vector<float> ys(kHidden);
      cuda::Buffer yb((size_t)kHidden * 4);
      enqueue_GES((float*)yb.data(), cs); cuda::sync();
      yb.download(ys.data(), ys.size() * 4);
      const double r = rel_l2(ys.data(), y_ref.data(), kHidden);
      const double us = bench_us([&] { enqueue_GES(yp, cs); }, iters);
      if (cs == 1) us_G1 = us; else if (cs == 2) us_G2 = us; else if (cs == 4) us_G4 = us; else if (cs == 7) us_G7 = us;
      std::printf("  %-10d %-8d %9.1f  %8.1f  %7.2fx  rel=%.2e %s\n", cs, kExperts * cs, us,
                  mb / (us * 1e-3), us_G / us, r, r < 1e-4 ? "ok" : "BAD");
      if (!(r < 1e-4)) {
        report(false, "GES parity at ctas=" + std::to_string(cs), r, 1e-4);
      }
    }
    (void)us_G1; (void)us_G2; (void)us_G4; (void)us_G7;

    // ---- prefill bench (n = 256) ----
    {
      const int M = 256;
      std::printf("\nbench prefill (n=%d tokens, top-8 of 8 experts, one MoE layer):\n", M);
      cuda::Buffer a_in((size_t)M * kHidden * 4), pf_g((size_t)M * kInter * 4),
                   pf_u((size_t)M * kInter * 4), pf_d((size_t)M * kHidden * 4),
                   pf_y((size_t)M * kHidden * 4);
      std::vector<float> ha((size_t)M * kHidden);
      Rng arng; arng.s = seed + 777;
      for (auto& v : ha) v = (arng.unif() * 2.0f - 1.0f) * 0.5f;
      a_in.upload(ha.data(), ha.size() * 4);
      const float* ap = (const float*)a_in.data();
      float* gp = (float*)pf_g.data(); float* up = (float*)pf_u.data();
      float* dpp = (float*)pf_d.data(); float* ypf = (float*)pf_y.data();

      auto enqueue_pf_gemm = [&]() {   // 41 launches
        do_zero(ypf, (long long)M * kHidden);
        for (int e = 0; e < kExperts; ++e) {
          const unsigned char* wg = (const unsigned char*)wg_b.data() + (size_t)e * kGateBytes;
          const unsigned char* wu = (const unsigned char*)wu_b.data() + (size_t)e * kGateBytes;
          const unsigned char* wd = (const unsigned char*)wd_b.data() + (size_t)e * kDownBytes;
          int MM = M, N1 = kInter, K1 = kHidden;
          void* a1[] = { (void*)&wg, (void*)&ap, (void*)&gp, (void*)&MM, (void*)&N1, (void*)&K1 };
          void* a2[] = { (void*)&wu, (void*)&ap, (void*)&up, (void*)&MM, (void*)&N1, (void*)&K1 };
          const q4km::GemmCfg c1 = q4km::gemm_prefill_cfg(M, kInter);
          cuda::launch(fn_gemm, c1.grid_x, c1.grid_y, 1, c1.block, 1, 1, c1.shared, a1);
          cuda::launch(fn_gemm, c1.grid_x, c1.grid_y, 1, c1.block, 1, 1, c1.shared, a2);
          long long total = (long long)M * kInter;
          void* a3[] = { (void*)&gp, (void*)&up, (void*)&gp, (void*)&total };
          cuda::launch(fn_silu, (int)((total + 255) / 256), 1, 1, blk, 1, 1, 0, a3);
          int N2 = kHidden, K2 = kInter;
          void* a4[] = { (void*)&wd, (void*)&gp, (void*)&dpp, (void*)&MM, (void*)&N2, (void*)&K2 };
          const q4km::GemmCfg c2 = q4km::gemm_prefill_cfg(M, kHidden);
          cuda::launch(fn_gemm, c2.grid_x, c2.grid_y, 1, c2.block, 1, 1, c2.shared, a4);
          float wv = wroute[e];
          long long nh = (long long)M * kHidden;
          void* a5[] = { (void*)&ypf, (void*)&dpp, (void*)&wv, (void*)&nh };
          cuda::launch(fn_axpy, 256, 1, 1, blk, 1, 1, 0, a5);
        }
      };
      auto enqueue_pf_ges = [&]() {   // 2 launches per token
        do_zero(ypf, (long long)M * kHidden);
        for (int t = 0; t < M; ++t) {
          const float* xt = ap + (size_t)t * kHidden;
          float* yt = ypf + (size_t)t * kHidden;
          int cta = ctas_arg, tb = ticket;
          ticket += ctas_arg;
          void* a[] = { (void*)&Wg_dev, (void*)&Wu_dev, (void*)&Wd_dev, (void*)&xt, (void*)&wrp,
                        (void*)&actp, (void*)&barsp, (void*)&top, (void*)&yt,
                        (void*)&hidden, (void*)&inter, (void*)&cta, (void*)&tb };
          cuda::launch(fn_fused, kExperts * ctas_arg, 1, 1, blk, 1, 1, shared_x, a);
        }
      };
      const int pf_iters = 10;
      const double us_gemm = bench_us(enqueue_pf_gemm, pf_iters);
      const double us_ges = bench_us(enqueue_pf_ges, 3);
      const double flops = 2.0 * (double)M * kExperts * (2.0 * kInter * kHidden + (double)kHidden * kInter);
      std::printf("  %-34s %3s  %9s  %8s  %8s\n", "path", "lch", "us/batch", "tok/s", "TFLOP/s");
      std::printf("  %-34s %3d  %9.1f  %8.0f  %8.2f\n", "q4km_gemm_prefill x8 (+silu,axpy)", 41,
                  us_gemm, 1e6 * M / us_gemm, flops / (us_gemm * 1e6));
      std::printf("  %-34s %3d  %9.1f  %8.0f  %8.2f\n", "GES fused launched per token", 2 * M,
                  us_ges, 1e6 * M / us_ges, flops / (us_ges * 1e6));
      std::printf("  => GES is decode-only: the batched prefill path is %.1fx faster per layer\n",
                  us_ges / us_gemm);
    }

    std::printf("\n%s: %d/%d checks passed (seed=%llu ctas=%d iters=%d)\n",
                g_failures == 0 ? "ALL PASS" : "FAILURES", g_checks - g_failures, g_checks,
                (unsigned long long)seed, ctas_arg, iters);
    rc = g_failures == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: %s (seed=%llu ctas=%d iters=%d)\n", e.what(),
                 (unsigned long long)seed, ctas_arg, iters);
    rc = 2;
  }
  // Teardown order matters: every cuda::Buffer above is destroyed when the try
  // scope unwinds, so cuda::shutdown() must run after it.  Calling it inside the
  // scope (cudaFree on an already-reset context) exited with 0xC0000005.
  cuda::shutdown();
  return rc;
}
