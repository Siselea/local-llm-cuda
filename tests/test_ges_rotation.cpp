// engine/tests/test_ges_rotation.cpp
// ============================================================================
// GES ROTATION variants prototype (t18).
//
// Builds on test_ges_prototype.cpp (GES = one fused kernel per expert group,
// gate/up/silu/down in one persistent launch, weighted atomicAdd reduce).
// This file measures the ROTATION extensions:
//
//   variant a (intra-layer wave rotation): fewer expert slots S than experts
//     (S < 8).  Slot group runs W = 8/S waves; in wave w every slot takes the
//     next expert (sched[s*W+w]) instead of a fixed one.  Weights stay
//     resident, so this measures the pure rotation scheduling cost (extra
//     barriers + wave loop) -- the mechanism a product would use when the SM
//     budget per expert is capped.
//
//   variant b mechanism (cross-layer expert streaming): the GPU holds only
//     S expert slots; experts stream in over PCIe just-in-time.  Simulated
//     here with the product's own primitives: PinnedBuffer host arena
//     (cuda.cpp:444 cuMemHostAlloc, same type as the moe_offload pinned pool,
//     moe_offload.cpp:397), Buffer::upload_async on a copy stream (cuda.cpp:553),
//     Event::record_on / stream_wait cross-stream ordering (cuda.h:191-194),
//     explicit compute stream.  Double buffering: wave w+1's reserve experts
//     copy into the other slot set while wave w computes; a set is only
//     re-copied after its previous compute finished (ev_comp[w-2] wait) =
//     "算完立即卸载，预备专家顶上".
//
// Model shape (Huihui-35B-A3B Q4_K_M): hidden=2048, inter=512, 8 experts,
// top-8 == all experts active per token.  1.6875 MiB weights per expert,
// 13.5 MiB per layer, 40 MoE layers => 540 MiB of weight traffic per token
// if every layer streams from host/disk.
//
// Measured here (all real, no theory-as-result):
//   1. parity: rotation output vs legacy gemv_q4k chain A (rel_l2 <= 1e-5),
//      vs CPU f64 reference (<= 1e-4), vs static GES fused D (<= 1e-5),
//      plus the t15 non-degeneracy probes (input + output + inline g0).
//   2. decode us/layer: A (41 launches) / C product fused pair (3) /
//      D static GES (2) / rotation S=8,4,2,1 (2 launches each, resident).
//   3. H2D bandwidth: pinned (PinnedBuffer) vs pageable (std::vector),
//      1.69 / 13.5 / 32 MiB -- the physical ceiling of variant b.
//   4. streaming rotation sim (S=2,4; overlap on/off) + copy-only and
//      compute-only components, per-layer latency.
//   5. file-read bandwidth on a real >200MB file (page-cache caveat noted).
//   6. streaming floor: 540 MiB/token at the measured H2D / file rates.
//
// Build (from engine/):  bash build.sh test_ges_rotation.exe
// Run:                   ./build/test_ges_rotation.exe [seed] [ctas] [iters] [file]
// Exit: 0 = all pass, 1 = check failed, 2 = error, 3 = SKIP (<200 MiB free VRAM)
// ============================================================================
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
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
  // next() yields 31 bits (s >> 33); >>7 keeps 24 bits so unif() covers [0,1).
  // (The original >>8 kept unif in [0,0.5) and made every parity check vacuous
  // -- see test_ges_prototype.cpp and the t15 fix notes.)
  float unif() { return (float)(next() >> 7) * (1.0f / 16777216.0f); }
};

// ---- Q4_K synthetic superblock generation (identical to test_ges_prototype) ----
void make_block(unsigned char* p, Rng& rng, int mode) {
  uint16_t db, dminb;
  if (mode == 0) {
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
constexpr int kExperts = 8;      // top-8 == all slots active
constexpr int kSbH     = kHidden / 256;   // 8 superblocks per gate/up row
constexpr int kSbI     = kInter / 256;    // 2 superblocks per down row
constexpr size_t kGateBytes = (size_t)kInter * kSbH * 144;   // 589824
constexpr size_t kDownBytes = (size_t)kHidden * kSbI * 144;  // 589824
constexpr size_t kExpertBytes = 3 * kGateBytes;              // 1.6875 MiB
constexpr size_t kLayerBytes  = (size_t)kExperts * kExpertBytes;  // 13.5 MiB

// ============================================================================
// NVRTC source: GES fused layer (verbatim from test_ges_prototype) + rotation
// kernels (new).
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

// ges_fused_layer: ONE launch per MoE layer, fixed expert -> slot mapping.
// (static GES path D from test_ges_prototype.cpp)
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

const char* kRotSrc = R"cuda(
// ---- GES rotation kernels (t18) --------------------------------------------
// ges_rot_layer: variant a, intra-layer wave rotation over RESIDENT weights.
// S expert slots, W = 8/S waves.  grid = S * ctas_per_expert; slot s runs
// expert sched[s*W+w] in wave w -- the "reserve expert takes over the slot"
// pattern without any transfer (measures pure rotation scheduling cost).
// Per-slot monotonic ticket barrier: wave w's target is
// ticket_base + (w+1)*ctas_per_expert, so bars[] never needs resetting.
extern "C" __global__ void ges_rot_layer(const unsigned char* __restrict__ Wg,
                                         const unsigned char* __restrict__ Wu,
                                         const unsigned char* __restrict__ Wd,
                                         const float* __restrict__ x,
                                         const float* __restrict__ wroute,
                                         float* __restrict__ act,
                                         int* __restrict__ bars,
                                         int* __restrict__ timeouts,
                                         float* __restrict__ y,
                                         const int* __restrict__ sched,
                                         int hidden, int inter, int ctas_per_expert,
                                         int W, int ticket_base) {
  extern __shared__ float sx[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int s = blockIdx.x / ctas_per_expert;         // expert slot
  const int c = blockIdx.x - s * ctas_per_expert;     // unit index inside the slot
  const int stride = ctas_per_expert * 8;
  const long long gstride = (long long)(hidden >> 8) * 144;
  const long long dstride = (long long)(inter >> 8) * 144;

  for (int i = tid; i < hidden; i += blockDim.x) sx[i] = x[i];
  __syncthreads();

  for (int w = 0; w < W; ++w) {
    const int e = sched[s * W + w];
    const unsigned char* wg = Wg + (long long)e * inter * gstride;
    const unsigned char* wu = Wu + (long long)e * inter * gstride;
    const unsigned char* wd = Wd + (long long)e * hidden * dstride;
    float* ae = act + (long long)e * inter;
    for (int i = c * 8 + warp; i < inter; i += stride) {
      const float gv = ges_qrow_dot(wg, i, sx, hidden, lane);
      const float uv = ges_qrow_dot(wu, i, sx, hidden, lane);
      if (lane == 0) ae[i] = (gv / (1.f + expf(-gv))) * uv;
    }

    __syncthreads();
    __threadfence();
    if (tid == 0) {
      atomicAdd(&bars[s], 1);
      const int target = ticket_base + (w + 1) * ctas_per_expert;
      int spin = 0;
      while (*(volatile int*)&bars[s] < target) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        __nanosleep(64);
#endif
        if (++spin > 4000000) { atomicAdd(&timeouts[s], 1); break; }
      }
    }
    __threadfence();
    __syncthreads();

    const float wv = wroute[e];
    for (int r = c * 8 + warp; r < hidden; r += stride) {
      const float v = ges_qrow_dot(wd, r, ae, inter, lane);
      if (lane == 0) atomicAdd(&y[r], wv * v);
    }
    __syncthreads();   // slot retires expert e before the reserve takes over
  }
}

// ges_rot_stream: variant b mechanism, ONE wave per launch.  Slot s runs
// expert (e_base + s) from per-slot weight base pointers W?_arr[s] (the slot
// arena buffers live at disjoint addresses, so a single contiguous base cannot
// describe them).  Routing weight and act stay indexed by absolute expert id.
// Host drives the double-buffered copy pipeline around these launches.
extern "C" __global__ void ges_rot_stream(const unsigned char* const* __restrict__ Wg_arr,
                                          const unsigned char* const* __restrict__ Wu_arr,
                                          const unsigned char* const* __restrict__ Wd_arr,
                                          const float* __restrict__ x,
                                          const float* __restrict__ wroute,
                                          float* __restrict__ act,
                                          int* __restrict__ bars,
                                          int* __restrict__ timeouts,
                                          float* __restrict__ y,
                                          int e_base,
                                          int hidden, int inter, int ctas_per_expert,
                                          int ticket_base) {
  extern __shared__ float sx[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int s = blockIdx.x / ctas_per_expert;
  const int c = blockIdx.x - s * ctas_per_expert;
  const int stride = ctas_per_expert * 8;
  const long long gstride = (long long)(hidden >> 8) * 144;
  const long long dstride = (long long)(inter >> 8) * 144;
  const int e = e_base + s;
  const unsigned char* wg = Wg_arr[s];
  const unsigned char* wu = Wu_arr[s];
  const unsigned char* wd = Wd_arr[s];

  for (int i = tid; i < hidden; i += blockDim.x) sx[i] = x[i];
  __syncthreads();

  float* ae = act + (long long)e * inter;
  for (int i = c * 8 + warp; i < inter; i += stride) {
    const float gv = ges_qrow_dot(wg, i, sx, hidden, lane);
    const float uv = ges_qrow_dot(wu, i, sx, hidden, lane);
    if (lane == 0) ae[i] = (gv / (1.f + expf(-gv))) * uv;
  }

  __syncthreads();
  __threadfence();
  if (tid == 0) {
    atomicAdd(&bars[s], 1);
    const int target = ticket_base + ctas_per_expert;
    int spin = 0;
    while (*(volatile int*)&bars[s] < target) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
      __nanosleep(64);
#endif
      if (++spin > 4000000) { atomicAdd(&timeouts[s], 1); break; }
    }
  }
  __threadfence();
  __syncthreads();

  const float wv = wroute[e];
  for (int r = c * 8 + warp; r < hidden; r += stride) {
    const float v = ges_qrow_dot(wd, r, ae, inter, lane);
    if (lane == 0) atomicAdd(&y[r], wv * v);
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
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const uint64_t seed = argc > 1 ? (uint64_t)std::strtoull(argv[1], nullptr, 10) : 20261212ULL;
  const int ctas_arg  = argc > 2 ? std::atoi(argv[2]) : 3;
  const int iters     = argc > 3 ? std::atoi(argv[3]) : 60;
  int rc = 2;
  try {
    std::printf("GES rotation: hidden=%d inter=%d experts=%d top=%d seed=%llu ctas=%d iters=%d\n",
                kHidden, kInter, kExperts, kExperts, (unsigned long long)seed, ctas_arg, iters);
    std::printf("weights: %.4f MiB/expert, %.2f MiB/layer (Q4_K_M), 40 MoE layers => %.0f MiB/token\n",
                (double)kExpertBytes / 1048576.0, (double)kLayerBytes / 1048576.0,
                40.0 * (double)kLayerBytes / 1048576.0);

    cuda::init();
    const auto& dev = cuda::device_info();
    const cuda::MemInfo mi = cuda::mem_info();
    std::printf("device: %s  sm_%d%d  %d SMs  %.2f GiB total / %.2f GiB free\n", dev.name.c_str(),
                dev.cc_major, dev.cc_minor, dev.sm_count,
                (double)mi.total_bytes / 1073741824.0, (double)mi.free_bytes / 1073741824.0);
    if (mi.free_bytes < (200ULL << 20)) {
      std::printf("SKIP: only %.2f GiB free VRAM (< 200 MiB margin)\n",
                  (double)mi.free_bytes / 1073741824.0);
      return 3;
    }

    // ---- synthetic Q4_K_M expert weights (identical generator to t15) ----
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
    std::vector<float> wroute(kExperts);
    {
      float mx = -1e30f;
      for (int e = 0; e < kExperts; ++e) { wroute[e] = (xrng.unif() * 2.0f - 1.0f) * 2.0f; mx = std::fmax(mx, wroute[e]); }
      float sum = 0.f;
      for (int e = 0; e < kExperts; ++e) { wroute[e] = std::exp(wroute[e] - mx); sum += wroute[e]; }
      for (int e = 0; e < kExperts; ++e) wroute[e] /= sum;
    }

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
    // bar layout (48 ints): bars: GES 8 @0..7 | ROT per-S regions @8 (S1@8,S2@9,S4@11,S8@15) | pad @23
    //                       timeouts @24: GES 24..31 | ROT per-S regions @32 (mirror) | pad @47
    // Per-S ROT regions fix a real bug: one shared bars[] between fn_fused (8 bars,
    // +3/launch) and ges_rot_layer (S bars, +W*3/launch) left high-index slots stale
    // -> deterministic 18 spin timeouts (6 slots x 3 CTAs) + 0.26s wasted per launch.
    cuda::Buffer bar_b((size_t)48 * 4);
    {
      std::vector<int> zeros(48, 0);
      bar_b.upload(zeros.data(), zeros.size() * 4);
    }
    cuda::Buffer sched_b((size_t)kExperts * 4);        // rotation schedule (rebuilt per S)
    cuda::Buffer g_b((size_t)kInter * 4), u_b((size_t)kInter * 4), xd_b((size_t)kHidden * 4);

    // pointer arrays for the product fused pair (chain C)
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
    std::vector<int> hidx(kExperts, 0);
    cuda::Buffer idx_b((size_t)kExperts * 4);
    idx_b.upload(hidx.data(), hidx.size() * 4);

    // ---- pinned host arena: all 8 experts, expert-major [gate|up|down] ----
    // Same primitive as the moe_offload pinned pool (cuda::PinnedBuffer,
    // moe_offload.cpp:397).  13.5 MiB of locked host RAM.
    cuda::PinnedBuffer pin(kLayerBytes);
    {
      unsigned char* pd = (unsigned char*)pin.data();
      for (int e = 0; e < kExperts; ++e) {
        std::memcpy(pd + (size_t)e * kExpertBytes, Wg.data() + (size_t)e * kGateBytes, kGateBytes);
        std::memcpy(pd + (size_t)e * kExpertBytes + kGateBytes, Wu.data() + (size_t)e * kGateBytes, kGateBytes);
        std::memcpy(pd + (size_t)e * kExpertBytes + 2 * kGateBytes, Wd.data() + (size_t)e * kDownBytes, kDownBytes);
      }
    }
    const unsigned char* pin_base = (const unsigned char*)pin.data();

    // ---- NVRTC module ----
    std::string src = kernels::kQuantCommon + kGesSrc + kRotSrc + kernels::kGemvQ4K +
                      kernels::kSiluMul + kernels::kMoeFused;
    bool have_moe = true;
    std::string ptx;
    const auto tc0 = std::chrono::steady_clock::now();
    try {
      ptx = cuda::compile_ptx(src, "ges_rot_test.cu");
    } catch (const std::exception& e) {
      note(std::string("full module failed to compile (") + e.what() +
           ") -- retrying without kernels::kMoeFused; chain C is skipped");
      have_moe = false;
      src = kernels::kQuantCommon + kGesSrc + kRotSrc + kernels::kGemvQ4K + kernels::kSiluMul;
      ptx = cuda::compile_ptx(src, "ges_rot_test.cu");
    }
    std::printf("nvrtc: %zu bytes PTX in %.1f ms\n", ptx.size(),
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count());
    cuda::Module mod(ptx);
    void* fn_zero  = mod.kernel("ges_zero_f32");
    void* fn_axpy  = mod.kernel("ges_axpy_w");
    void* fn_fused = mod.kernel("ges_fused_layer");
    void* fn_gemv  = mod.kernel("gemv_q4k");
    void* fn_silu  = mod.kernel("silu_mul");
    void* fn_rot   = mod.kernel("ges_rot_layer");
    void* fn_rst   = mod.kernel("ges_rot_stream");
    void* fn_gup   = have_moe ? mod.kernel("moe_gateup_silu") : nullptr;
    void* fn_dsc   = have_moe ? mod.kernel("moe_down_scatter") : nullptr;
    if (!fn_zero || !fn_axpy || !fn_fused || !fn_gemv || !fn_silu || !fn_rot || !fn_rst) {
      report(false, "kernel lookup (ges/rot/gemv/silu)", -1, -1);
      std::printf("\nFAILURES: %d/%d\n", g_failures, g_checks);
      return 1;
    }

    // ---- launch parameters ----
    const int hidden = kHidden, inter = kInter, type0 = 0;
    const int blk = 256;
    const int gx_g = (kInter + 7) / 8;
    const int gx_d = (kHidden + 7) / 8;
    const long long n_hidden = kHidden;
    const size_t shared_x = (size_t)kHidden * 4;
    const float* xp = (const float*)x_b.data();
    float* yp = (float*)y_b.data();
    float* actp = (float*)act_b.data();
    int* barsp = (int*)bar_b.data();          // +0: GES bars[8]
    int* topp = barsp + 24;                   // +0: GES timeouts[8]
    const int rot_bar_off[9] = { 0, 0, 1, 0, 3, 0, 0, 0, 7 };  // S -> offset in ROT region (base 8)
    auto rot_bars = [&](int S) { return barsp + 8 + rot_bar_off[S]; };
    auto rot_tops = [&](int S) { return topp + 8 + rot_bar_off[S]; };
    const unsigned char* Wg_dev = (const unsigned char*)wg_b.data();
    const unsigned char* Wu_dev = (const unsigned char*)wu_b.data();
    const unsigned char* Wd_dev = (const unsigned char*)wd_b.data();
    const float* wrp = (const float*)wr_b.data();
    const unsigned char* const* gdev = (const unsigned char* const*)pg_b.data();
    const unsigned char* const* udev = (const unsigned char* const*)pu_b.data();
    const unsigned char* const* ddev = (const unsigned char* const*)pd_b.data();
    const int* idxdev = (const int*)idx_b.data();
    int* schedp = (int*)sched_b.data();

    int ticket_ges = 0;          // monotonic per bar family (regions never reset)
    int ticket_rot[9] = {0};     // per-S ROT bar regions

    auto do_zero = [&](float* p, long long n, void* stream = nullptr) {
      float* zp = p; long long zn = n;
      void* a[] = { (void*)&zp, (void*)&zn };
      cuda::launch(fn_zero, 16, 1, 1, blk, 1, 1, 0, a, stream);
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

    auto enqueue_GES = [&](float* yd, int ctas) {   // static GES fused, 2 launches
      do_zero(yd, n_hidden);
      int cta = ctas, tb = ticket_ges;
      ticket_ges += ctas;
      int* gb = barsp; int* gt = topp;   // GES bar region
      void* a[] = { (void*)&Wg_dev, (void*)&Wu_dev, (void*)&Wd_dev, (void*)&xp, (void*)&wrp,
                    (void*)&actp, (void*)&gb, (void*)&gt, (void*)&yd,
                    (void*)&hidden, (void*)&inter, (void*)&cta, (void*)&tb };
      cuda::launch(fn_fused, kExperts * ctas, 1, 1, blk, 1, 1, shared_x, a);
    };

    // rotation schedule for S slots: slot s runs experts {w*S+s}, wave w.
    auto set_schedule = [&](int S) {
      const int W = kExperts / S;
      std::vector<int> h(kExperts);
      for (int s = 0; s < S; ++s)
        for (int w = 0; w < W; ++w) h[s * W + w] = w * S + s;
      sched_b.upload(h.data(), h.size() * 4);
      return W;
    };

    auto enqueue_ROT = [&](float* yd, int S) {   // resident rotation, 2 launches
      do_zero(yd, n_hidden);
      const int W = set_schedule(S);
      // schedule upload is on the default stream before the kernel: ordered.
      int cta = ctas_arg, Wv = W;
      int* rb = rot_bars(S); int* rt = rot_tops(S);   // per-S bar region
      int tb = ticket_rot[S];
      ticket_rot[S] += W * ctas_arg;
      void* a[] = { (void*)&Wg_dev, (void*)&Wu_dev, (void*)&Wd_dev, (void*)&xp, (void*)&wrp,
                    (void*)&actp, (void*)&rb, (void*)&rt, (void*)&yd, (void*)&schedp,
                    (void*)&hidden, (void*)&inter, (void*)&cta, (void*)&Wv, (void*)&tb };
      cuda::launch(fn_rot, S * ctas_arg, 1, 1, blk, 1, 1, shared_x, a);
    };

    // ---- CPU f64 reference for one token (identical to t15) ----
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
    std::vector<float> y_A(kHidden), y_C(kHidden), y_D(kHidden), y_R2(kHidden), y_R8(kHidden);
    cuda::Buffer yA_b((size_t)kHidden * 4), yC_b((size_t)kHidden * 4), yD_b((size_t)kHidden * 4),
                 yR2_b((size_t)kHidden * 4), yR8_b((size_t)kHidden * 4);
    enqueue_A((float*)yA_b.data()); cuda::sync();
    yA_b.download(y_A.data(), y_A.size() * 4);
    enqueue_C((float*)yC_b.data()); cuda::sync();
    yC_b.download(y_C.data(), y_C.size() * 4);
    enqueue_GES((float*)yD_b.data(), ctas_arg); cuda::sync();
    yD_b.download(y_D.data(), y_D.size() * 4);
    enqueue_ROT((float*)yR2_b.data(), 2); cuda::sync();
    yR2_b.download(y_R2.data(), y_R2.size() * 4);
    enqueue_ROT((float*)yR8_b.data(), 8); cuda::sync();
    yR8_b.download(y_R8.data(), y_R8.size() * 4);

    std::printf("\nparity (one token, top-8 of 8, one MoE layer):\n");
    report(rel_l2(y_R2.data(), y_A.data(), kHidden) < 1e-5,
           "rotation S=2 vs legacy gemv_q4k chain (A)", rel_l2(y_R2.data(), y_A.data(), kHidden), 1e-5);
    report(rel_l2(y_R8.data(), y_A.data(), kHidden) < 1e-5,
           "rotation S=8 vs legacy gemv_q4k chain (A)", rel_l2(y_R8.data(), y_A.data(), kHidden), 1e-5);
    report(rel_l2(y_R2.data(), y_ref.data(), kHidden) < 1e-4,
           "rotation S=2 vs CPU f64 reference", rel_l2(y_R2.data(), y_ref.data(), kHidden), 1e-4);
    report(rel_l2(y_R2.data(), y_D.data(), kHidden) < 1e-5,
           "rotation S=2 vs static GES fused (D)", rel_l2(y_R2.data(), y_D.data(), kHidden), 1e-5);
    report(rel_l2(y_A.data(), y_ref.data(), kHidden) < 1e-4,
           "legacy A vs CPU f64 reference", rel_l2(y_A.data(), y_ref.data(), kHidden), 1e-4);

    {
      double nref = 0, nR = 0, maxdiff = 0;
      for (int i = 0; i < kHidden; ++i) {
        nref += (double)y_ref[i] * y_ref[i];
        nR += (double)y_R2[i] * y_R2[i];
        const double d = std::fabs((double)y_R2[i] - (double)y_ref[i]);
        if (d > maxdiff) maxdiff = d;
      }
      std::printf("[INFO] output probe: ||y_ref||=%.6e ||y_R2||=%.6e max|y_R2-y_ref|=%.6e "
                  "y_ref[0]=%.17g y_R2[0]=%.17g\n",
                  std::sqrt(nref), std::sqrt(nR), maxdiff, (double)y_ref[0], (double)y_R2[0]);
      double g0 = 0;
      for (int b = 0; b < kSbH; ++b)
        for (int k = 0; k < 256; ++k)
          g0 += (double)deq_f32(Wg.data() + (size_t)b * 144, k) * (double)x[b * 256 + k];
      std::printf("[INFO] inline g0(expert0,row0)=%.17g\n", g0);
      if (!(nref > 0)) report(false, "CPU f64 reference is non-degenerate", -1, -1);
      if (!(nR > 0)) report(false, "rotation output is non-degenerate", -1, -1);
    }

    {
      std::vector<int> hb(48, 0);
      bar_b.download(hb.data(), hb.size() * 4);
      int tmo = 0;
      for (int i = 24; i < 48; ++i) tmo += hb[i];   // all timeout slots (GES + ROT regions)
      report(tmo == 0, "rotation barrier co-residency (spin timeouts == 0)", (double)tmo, 0);
    }

    // Clock ramp burn (~200 ms of real work) before the first timed region.
    for (int i = 0; i < 40; ++i) { enqueue_A(yp); enqueue_GES(yp, ctas_arg); enqueue_ROT(yp, 2); }
    if (have_moe) for (int i = 0; i < 40; ++i) enqueue_C(yp);
    cuda::sync();

    // Contention probe: 10 timed GES launches after clock-ramp burn (idle ~450 us).
    // If the GPU is shared (e.g. strata.exe at 100%), wall time explodes and bench
    // numbers are inflated -- say so in the log instead of silently reporting garbage.
    {
      const auto p0 = std::chrono::steady_clock::now();
      for (int i = 0; i < 10; ++i) enqueue_GES(yp, ctas_arg);
      cuda::sync();
      const double p_us = std::chrono::duration<double, std::micro>(
          std::chrono::steady_clock::now() - p0).count() / 10.0;
      std::printf("[INFO] contention probe: GES launch %.1f us (idle ~450 us)\n", p_us);
      if (p_us > 2000.0)
        std::printf("[WARN] GPU appears contended (probe %.1f us >> idle ~450 us): "
                    "bench numbers inflated, barrier timeouts may be environmental\n", p_us);
    }

    // ---- decode bench: resident paths, us per layer ----
    const double mb = (double)kLayerBytes / 1048576.0;
    const int bn = 8;   // GPU-resident MoE layers in the current 8/40 split
    auto row = [&](const char* name, int launches, double us, const char* extra) {
      std::printf("  %-34s %3d  %9.1f  %7.1f  %8.0f  %s\n", name, launches, us,
                  mb / (us * 1e-3), 1e6 / (us * bn), extra);
    };
    std::printf("\nbench decode (one token, top-8 of 8 experts, one MoE layer, %d iters):\n", iters);
    std::printf("  %-34s %3s  %9s  %7s  %8s\n", "path", "lch", "us/layer", "GB/s", "tok/s*");
    const double us_A = bench_us([&] { enqueue_A(yp); }, iters);
    double us_C = -1;
    if (have_moe) us_C = bench_us([&] { enqueue_C(yp); }, iters);
    const double us_D = bench_us([&] { enqueue_GES(yp, ctas_arg); }, iters);
    double us_R8 = -1, us_R4 = -1, us_R2 = -1, us_R1 = -1;
    us_R8 = bench_us([&] { enqueue_ROT(yp, 8); }, iters);
    us_R4 = bench_us([&] { enqueue_ROT(yp, 4); }, iters);
    us_R2 = bench_us([&] { enqueue_ROT(yp, 2); }, iters);
    us_R1 = bench_us([&] { enqueue_ROT(yp, 1); }, iters);
    row("A gemv_q4k chain (legacy)", 41, us_A, "");
    if (have_moe) row("C gateup+down_scatter (product)", 3, us_C, "");
    row("D GES fused static (t15)", 2, us_D, "");
    row("R rotation S=8 (W=1)", 2, us_R8, "");
    row("R rotation S=4 (W=2)", 2, us_R4, "");
    row("R rotation S=2 (W=4)", 2, us_R2, "");
    row("R rotation S=1 (W=8)", 2, us_R1, "");
    std::printf("  * tok/s = 1e6/(us*%d): projected decode rate if all %d GPU MoE layers\n", bn, bn);
    std::printf("  speedups per layer: D/A=%.2fx  R8/D=%.2fx  R2/D=%.2fx  R1/D=%.2fx",
                us_A / us_D, us_D / us_R8, us_D / us_R2, us_D / us_R1);
    if (have_moe) std::printf("  D/C=%.2fx  R2/C=%.2fx", us_D / us_C, us_C / us_R2);
    std::printf("\n");

    // ---- H2D bandwidth: pinned vs pageable ----
    std::printf("\nbench H2D bandwidth (upload_async + sync, %d iters each):\n", 20);
    const size_t kH2DMax = (size_t)32 << 20;
    cuda::PinnedBuffer hsrc(kH2DMax);
    std::vector<unsigned char> vsrc(kH2DMax);
    {
      unsigned char* ph = (unsigned char*)hsrc.data();
      for (size_t i = 0; i < kH2DMax; i += 97) ph[i] = (unsigned char)(i * 31 + 7);
      for (int e = 0; e < kExperts; ++e)
        std::memcpy(ph + (size_t)e * kExpertBytes, Wg.data() + (size_t)e * kGateBytes, kGateBytes);
      vsrc.assign(kH2DMax, 0);
      std::memcpy(vsrc.data(), ph, kH2DMax);
    }
    cuda::Buffer hdst(kH2DMax);
    struct H2DSize { const char* name; size_t bytes; };
    const H2DSize h2d_sizes[] = {
      { "1 expert (1.69 MiB)", kExpertBytes },
      { "1 layer (13.5 MiB)", kLayerBytes },
      { "32 MiB", kH2DMax },
    };
    std::printf("  %-22s %10s %10s\n", "size", "pinned", "pageable");
    double h2d_pinned_layer_gbs = 0, h2d_pageable_layer_gbs = 0;
    for (const auto& hs : h2d_sizes) {
      double res[2];
      for (int src_i = 0; src_i < 2; ++src_i) {
        const void* srcp = src_i == 0 ? (const void*)hsrc.data() : (const void*)vsrc.data();
        for (int i = 0; i < 5; ++i) { hdst.upload_async(srcp, hs.bytes); cuda::sync(); }
        const auto t0 = std::chrono::steady_clock::now();
        const int nit = 20;
        for (int i = 0; i < nit; ++i) { hdst.upload_async(srcp, hs.bytes); cuda::sync(); }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        res[src_i] = (double)hs.bytes * nit / sec / 1e9;   // GB/s
      }
      std::printf("  %-22s %9.2f  %9.2f  (GB/s)\n", hs.name, res[0], res[1]);
      if (hs.bytes == kLayerBytes) {
        h2d_pinned_layer_gbs = res[0]; h2d_pageable_layer_gbs = res[1];
      }
    }

    // ---- streaming rotation sim (variant b mechanism) ----
    // S slots, W = 8/S waves.  Double-buffered slot arenas (2 sets), pinned
    // host arena source, copy stream C1 + compute stream C2 (explicit streams:
    // the legacy default stream would serialize against C1 and fake the result).
    std::printf("\nbench streaming rotation (S slots, W=8/S waves, pinned host -> VRAM slot arena):\n");
    void* C1 = cuda::create_stream();
    void* C2 = cuda::create_stream();
    auto stream_bench = [&](int S, bool overlap, bool copy_only, bool compute_only, int nit) {
      const int W = kExperts / S;
      // slot arenas: set p in {0,1}, slot s, matrix in {g,u,d}
      std::vector<cuda::Buffer> sg(2 * S), su(2 * S), sd(2 * S);
      for (int i = 0; i < 2 * S; ++i) { sg[i] = cuda::Buffer(kGateBytes); su[i] = cuda::Buffer(kGateBytes); sd[i] = cuda::Buffer(kGateBytes); }
      // per-wave pointer arrays (3 matrices x W waves x S pointers)
      std::vector<std::vector<const unsigned char*>> harr_g(W, std::vector<const unsigned char*>(S)),
            harr_u(W, std::vector<const unsigned char*>(S)), harr_d(W, std::vector<const unsigned char*>(S));
      std::vector<cuda::Buffer> darr_g(W), darr_u(W), darr_d(W);
      for (int w = 0; w < W; ++w) {
        darr_g[w] = cuda::Buffer((size_t)S * 8); darr_u[w] = cuda::Buffer((size_t)S * 8); darr_d[w] = cuda::Buffer((size_t)S * 8);
        for (int s = 0; s < S; ++s) {
          const int e = w * S + s;
          if (compute_only) {
            harr_g[w][s] = Wg_dev + (size_t)e * kGateBytes;
            harr_u[w][s] = Wu_dev + (size_t)e * kGateBytes;
            harr_d[w][s] = Wd_dev + (size_t)e * kDownBytes;
          } else {
            const int p = w & 1;
            harr_g[w][s] = (const unsigned char*)sg[(size_t)p * S + s].data();
            harr_u[w][s] = (const unsigned char*)su[(size_t)p * S + s].data();
            harr_d[w][s] = (const unsigned char*)sd[(size_t)p * S + s].data();
          }
        }
        darr_g[w].upload(harr_g[w].data(), harr_g[w].size() * 8);
        darr_u[w].upload(harr_u[w].data(), harr_u[w].size() * 8);
        darr_d[w].upload(harr_d[w].data(), harr_d[w].size() * 8);
      }
      std::vector<cuda::Event> ev_copy(W), ev_comp(W);
      auto launch_wave = [&](int w, void* stream) {
        const unsigned char* const* pg = (const unsigned char* const*)darr_g[w].data();
        const unsigned char* const* pu = (const unsigned char* const*)darr_u[w].data();
        const unsigned char* const* pd = (const unsigned char* const*)darr_d[w].data();
        int ebase = w * S, cta = ctas_arg;
        int* rb = rot_bars(S); int* rt = rot_tops(S);   // per-S bar region
        int tb = ticket_rot[S];
        ticket_rot[S] += ctas_arg;
        void* a[] = { (void*)&pg, (void*)&pu, (void*)&pd, (void*)&xp, (void*)&wrp,
                      (void*)&actp, (void*)&rb, (void*)&rt, (void*)&yp,
                      (void*)&ebase, (void*)&hidden, (void*)&inter, (void*)&cta, (void*)&tb };
        cuda::launch(fn_rst, S * ctas_arg, 1, 1, blk, 1, 1, shared_x, a, stream);
      };
      auto copy_wave = [&](int w) {   // on g_stream (set_stream(C1) outside)
        const int p = w & 1;
        for (int s = 0; s < S; ++s) {
          const int e = w * S + s;
          const unsigned char* hp = pin_base + (size_t)e * kExpertBytes;
          sg[(size_t)p * S + s].upload_async(hp, kGateBytes);
          su[(size_t)p * S + s].upload_async(hp + kGateBytes, kGateBytes);
          sd[(size_t)p * S + s].upload_async(hp + 2 * kGateBytes, kDownBytes);
        }
      };
      auto enqueue = [&]() {
        if (copy_only) {
          cuda::set_stream(C1);
          for (int w = 0; w < W; ++w) copy_wave(w);
          cuda::set_stream(nullptr);
          return;
        }
        if (overlap) {
          cuda::set_stream(C1);
          for (int w = 0; w < W; ++w) {
            if (w >= 2) ev_comp[w - 2].stream_wait(C1);   // set (w&1) freed by compute(w-2)
            copy_wave(w);
            ev_copy[w].record_on(C1);
          }
          cuda::set_stream(nullptr);
          for (int w = 0; w < W; ++w) {
            ev_copy[w].stream_wait(C2);
            launch_wave(w, C2);
            ev_comp[w].record_on(C2);
          }
        } else {
          // serialized: copies then compute, all on C2 (FIFO); compute_only skips copies
          cuda::set_stream(C2);
          for (int w = 0; w < W; ++w) {
            if (!compute_only) copy_wave(w);
            launch_wave(w, C2);
          }
          cuda::set_stream(nullptr);
        }
      };
      // per-layer latency: sync per iteration (no cross-iteration pipelining credit)
      do_zero(yp, n_hidden, C2);
      cuda::stream_sync(C2);
      for (int i = 0; i < 5; ++i) { enqueue(); cuda::stream_sync(C2); cuda::stream_sync(C1); }
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < nit; ++i) { enqueue(); cuda::stream_sync(C2); cuda::stream_sync(C1); }
      const auto t1 = std::chrono::steady_clock::now();
      return std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)nit;
    };
    const int snit = 30;
    const double ss_c2_off = stream_bench(2, false, false, false, snit);
    const double ss_c2_on  = stream_bench(2, true,  false, false, snit);
    const double ss_c4_off = stream_bench(4, false, false, false, snit);
    const double ss_c4_on  = stream_bench(4, true,  false, false, snit);
    const double ss_c2_copy = stream_bench(2, false, true,  false, snit);
    const double ss_c2_comp = stream_bench(2, false, false, true,  snit);
    const double ss_c4_copy = stream_bench(4, false, true,  false, snit);
    const double ss_c4_comp = stream_bench(4, false, false, true,  snit);
    std::printf("  %-40s %10s\n", "cell", "us/layer");
    std::printf("  %-40s %10.1f\n", "stream S=2 overlap OFF (copy+compute serial)", ss_c2_off);
    std::printf("  %-40s %10.1f\n", "stream S=2 overlap ON  (double-buffered)", ss_c2_on);
    std::printf("  %-40s %10.1f\n", "stream S=4 overlap OFF", ss_c4_off);
    std::printf("  %-40s %10.1f\n", "stream S=4 overlap ON", ss_c4_on);
    std::printf("  %-40s %10.1f\n", "component: S=2 copies only (H2D 13.5 MiB)", ss_c2_copy);
    std::printf("  %-40s %10.1f\n", "component: S=2 compute only (resident)", ss_c2_comp);
    std::printf("  %-40s %10.1f\n", "component: S=4 copies only", ss_c4_copy);
    std::printf("  %-40s %10.1f\n", "component: S=4 compute only", ss_c4_comp);
    std::printf("  reference: D static resident = %.1f us/layer\n", us_D);
    cuda::destroy_stream(C1);
    cuda::destroy_stream(C2);

    // ---- file-read bandwidth (real on-disk file, page-cache caveat) ----
    double file_gbs = 0;
    {
      const char* fpath = argc > 4 ? argv[4] : "../1401-install/downloads/1401-Windows-2.7.2.zip";
      std::FILE* f = std::fopen(fpath, "rb");
      if (!f) {
        note(std::string("file-read bench skipped: cannot open ") + fpath);
      } else {
        std::fseek(f, 0, SEEK_END);
        const long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        std::vector<char> buf(1 << 20);
        size_t total = 0, r;
        const auto t0 = std::chrono::steady_clock::now();
        while ((r = std::fread(buf.data(), 1, buf.size(), f)) > 0) total += r;
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        file_gbs = (double)total / sec / 1e9;
        std::printf("\nfile read: %s  %.1f MiB in %.1f ms = %.2f GB/s\n", fpath,
                    (double)total / 1048576.0, sec * 1e3, file_gbs);
        std::printf("  (page-cache state unknown; strata.exe is active on this host -- treat as\n"
                    "   a warm-ish upper bound for cold model-file reads, not a guarantee)\n");
        std::fclose(f);
      }
    }

    // ---- streaming floor arithmetic (inputs above are measured) ----
    std::printf("\nstreaming floor (40 MoE layers x 13.5 MiB = 540 MiB of weights per token):\n");
    // 540 MiB = 566.23 MB; ms = MB / (GB/s) exactly (1e6/1e9 scaling cancels).
    if (h2d_pinned_layer_gbs > 0)
      std::printf("  all-host-pinned streaming: 540 MiB / %.2f GB/s = %.1f ms/token\n",
                  h2d_pinned_layer_gbs, 540.0 * 1.048576 / h2d_pinned_layer_gbs);
    if (file_gbs > 0)
      std::printf("  all-disk streaming:        540 MiB / %.2f GB/s = %.1f ms/token\n",
                  file_gbs, 540.0 * 1.048576 / file_gbs);
    std::printf("  current product decode (8/40 layers GPU, rest CPU + offload): 45.35 ms/token\n");
    std::printf("  compute floor (D static, GPU-resident experts only): 8 layers x %.1f us = %.2f ms/token\n",
                us_D, 8.0 * us_D / 1e3);

    std::printf("\n%s: %d/%d checks passed (seed=%llu ctas=%d iters=%d)\n",
                g_failures == 0 ? "ALL PASS" : "FAILURES", g_checks - g_failures, g_checks,
                (unsigned long long)seed, ctas_arg, iters);
    rc = g_failures == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: %s (seed=%llu ctas=%d iters=%d)\n", e.what(),
                 (unsigned long long)seed, ctas_arg, iters);
    rc = 2;
  }
  return rc;
}
