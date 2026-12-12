// engine/include/engine/q4km_kernels.h
// ============================================================================
// Optimized Q4_K_M kernels for RTX 3060 (sm_86) -- team sprint task t4.
// Implements the t2 design: (1) FP16 tensor-core GEMM for prefill with
// in-kernel dequant, (2) warp-level vectorized GEMV for decode.
//
// The kernels are NVRTC source strings compiled at runtime via
// cuda::compile_ptx() -- same mechanism as kernels.h / runner.cpp.
// src/q4km_kernels.cu holds a byte-for-byte mirror of both kernel bodies for
// offline review; tests/test_q4km_kernels.cpp enforces the sync between the
// two (and verifies numerics against a CPU reference).
//
// Q4_K block layout (ggml / llama.cpp compatible, identical to the decoder in
// kernels::kQuantCommon):
//   144 B per 256-element superblock:
//     [0:2]    half d        (block scale)
//     [2:4]    half dmin     (block min)
//     [4:16]   sc[12]        (6-bit scale/min pairs for 8 sub-blocks of 32)
//     [16:144] qs[128]       (256 4-bit values)
//   Element e (0..255): g = e>>6, m = e&31 -> byte qs[g*32+m];
//     low nibble  -> element g*64 + m        (sub-block g*2)
//     high nibble -> element g*64 + 32 + m   (sub-block g*2+1)
//   value = d * sc * nib - dmin * mn   (f32 arithmetic)
//
// Constraints (checked host-side by callers):
//   * n_in % 256 == 0 for both kernels (Q4_K superblock granularity).
//   * The GEMV stages x into dynamic shared memory when n_in <= 10240 floats
//     (40 KiB); beyond that it reads x directly from global memory. The
//     threshold is hard-coded in BOTH q4km::gemv_decode_cfg() and the kernel.
// ============================================================================
#pragma once

#include <cstddef>
#include <string>
#include "engine/fp16.h"

namespace q4km {

// Standalone device prelude: engine fp16 helpers + ggml q4k_scale_min.
// Textually identical to kernels::kQuantCommon. Modules that already link
// kernels::kQuantCommon (e.g. runner.cu, the unit test) must NOT concatenate
// this prelude again -- q4k_scale_min would be redefined.
inline const std::string kCommon = engine::fp16::kDeviceSrc + R"cuda(
// 6-bit scale/min pair per 32-element sub-block (ggml get_scale_min_k4)
__device__ __forceinline__ void q4k_scale_min(int j, const unsigned char* q, int* sc, int* mn) {
  if (j < 4) {
    *sc = q[j] & 63; *mn = q[j + 4] & 63;
  } else {
    *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 2) & 0x30);
    *mn = (q[j + 4] >> 4) | ((q[j] >> 2) & 0x30);
  }
}
)cuda";

// ---------------------------------------------------------------------------
// Decode GEMV: y[n_out] = W (Q4_K, [n_out][n_in]) x x[n_in]
//
// One warp per output row, 8 warps per block. Each lane owns 4 quantized
// bytes per superblock = 16 elements (low nibbles of bytes m0..m0+3 map to
// elements g*64+m0+i, high nibbles to g*64+32+m0+i), so ONE 32-bit load
// covers exactly those 16 elements -- zero over-read. The baseline gemv_q4k
// issues 8 scalar byte loads per 8 elements and re-reads every byte twice
// (once by a low-nibble lane, once by a high-nibble lane).
//
// Per superblock, per lane:
//   * one 16 B header load (d | dmin | sc[12]) -- broadcast within the warp,
//   * one 4 B quantized load,
//   * two 6-bit scale unpacks (sub-blocks g*2 and g*2+1),
//   * two float4 x loads (shared-memory staged when they fit),
//   * 16 fused multiply-adds.
// ---------------------------------------------------------------------------
inline const char* kGemvDecode = R"cuda(
// Per-superblock partial dot product for one lane's 16 elements. Extracted as
// a helper so q4km_gemv_decode can keep two superblocks in flight (its sb loop
// is 2-way unrolled with independent accumulators).
// === q4km_gemv_helper begin ===
__device__ __forceinline__ float q4km_gemv_sb(const unsigned char* p, const float* x,
                                              const float* sx, bool staged, int sb,
                                              int g, int m0) {
  // One 16 B load covers the whole block header: d | dmin | sc[12].
  const uint4 hdr = *(const uint4*)p;
  const float d    = half_to_float(hdr.x & 0xFFFFu);
  const float dmin = half_to_float(hdr.x >> 16);
  const unsigned char* scb = (const unsigned char*)&hdr + 4; // scale bytes q[0..11]
  int sc0, mn0, sc1, mn1;
  q4k_scale_min(g * 2,     scb, &sc0, &mn0);   // sub-block for low nibbles
  q4k_scale_min(g * 2 + 1, scb, &sc1, &mn1);   // sub-block for high nibbles
  const float s0 = d * (float)sc0, b0 = dmin * (float)mn0;
  const float s1 = d * (float)sc1, b1 = dmin * (float)mn1;
  // One 32-bit load = 4 quant bytes = 16 elements (no over-read).
  const unsigned int q = *(const unsigned int*)(p + 16 + g * 32 + m0);
  const float* xr = staged ? sx + sb * 256 + g * 64 + m0
                           : x  + sb * 256 + g * 64 + m0;
  const float4 xa = *(const float4*)xr;        // low-nibble elements
  const float4 xb = *(const float4*)(xr + 32); // high-nibble elements
  const float xav[4] = { xa.x, xa.y, xa.z, xa.w };
  const float xbv[4] = { xb.x, xb.y, xb.z, xb.w };
  float a = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    a += (s0 * (float)((q >> (8 * i)) & 0xF)     - b0) * xav[i];
    a += (s1 * (float)((q >> (8 * i + 4)) & 0xF) - b1) * xbv[i];
  }
  return a;
}
// === q4km_gemv_helper end ===

extern "C" __global__ void q4km_gemv_decode(const unsigned char* __restrict__ W,
                                            const float* __restrict__ x,
                                            float* __restrict__ y,
                                            int n_in, int n_out) {
  // === q4km_gemv_decode begin ===
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row  = blockIdx.x * 8 + warp;
  const bool row_ok = row < n_out;
  const int sb_count = n_in >> 8;          // superblocks of 256 elements
  const int g  = lane >> 3;               // quant group 0..3
  const int m0 = (lane & 7) * 4;          // first byte of this lane in the group

  // Stage x into shared memory when it fits (all 8 warps reuse it).
  // Threshold must match q4km::gemv_decode_cfg() (40 KiB).
  extern __shared__ float sx[];
  const bool staged = n_in <= 10240;
  if (staged) {
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) sx[i] = x[i];
  }
  __syncthreads();

  float acc = 0.0f;
  if (row_ok) {
    const unsigned char* wr = W + (size_t)row * sb_count * 144;
    // 2-way unrolled superblock loop with independent accumulators: while one
    // superblock computes, the next one's header/quant loads are already in
    // flight, which roughly halves the exposed per-warp memory latency.
    float acc0 = 0.0f, acc1 = 0.0f;
    int sb = 0;
    for (; sb + 1 < sb_count; sb += 2) {
      acc0 += q4km_gemv_sb(wr + (size_t)sb * 144,       x, sx, staged, sb,     g, m0);
      acc1 += q4km_gemv_sb(wr + (size_t)(sb + 1) * 144, x, sx, staged, sb + 1, g, m0);
    }
    if (sb < sb_count) acc0 += q4km_gemv_sb(wr + (size_t)sb * 144, x, sx, staged, sb, g, m0);
    acc = acc0 + acc1;
    // Warp tree reduction.
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
  }
  // === q4km_gemv_decode end ===
}
)cuda";

// ---------------------------------------------------------------------------
// Prefill GEMM: C[M,N] = A[M,K] (f32) x dequant(W)^T, W Q4_K [N][K/256 blocks]
//
// FP16 tensor cores (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32) with
// in-kernel dequantization: A tiles convert f32->f16 on the way into shared
// memory; W tiles dequantize to f16 straight from Q4_K bytes. BM=64, BN=64,
// BK=64; 128 threads = 4 warps; each warp computes a 32x32 C tile with 8
// m16n8 accumulator fragments (32 f32 registers).
//
// Single-buffered: per k-tile load+dequant -> __syncthreads -> mma ->
// __syncthreads. M and N remainders are handled by predication (zero-filled
// smem + predicated stores); K must be a multiple of 256 (Q4_K granularity).
// ---------------------------------------------------------------------------
inline const char* kGemmPrefill = R"cuda(
extern "C" __global__ void q4km_gemm_prefill(const unsigned char* __restrict__ W,
                                             const float* __restrict__ A,
                                             float* __restrict__ C,
                                             int M, int N, int K) {
  // === q4km_gemm_prefill begin ===
  const int n0 = blockIdx.x * 64, m0 = blockIdx.y * 64;
  const int tid  = threadIdx.x;                 // 0..127
  const int warp = tid >> 5, lane = tid & 31;
  const int wi = warp >> 1, wj = warp & 1;      // 2x2 warp grid
  const int mw = wi * 32, nw = wj * 32;         // warp origin inside C tile

  __shared__ unsigned short sA[64 * 72];        // pad-72 stride: ldmatrix is
  __shared__ unsigned short sW[64 * 72];        // bank-conflict free (144 B)

  float acc[2][4][4];                           // [m-half][n8-tile][frag]
  #pragma unroll
  for (int a = 0; a < 2; ++a)
    #pragma unroll
    for (int b = 0; b < 4; ++b)
      #pragma unroll
      for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.0f;

  const int k_tiles = K >> 6;                   // BK = 64
  for (int ki = 0; ki < k_tiles; ++ki) {
    const int k0 = ki * 64;
    // ---- load A tile: 64 rows x 64 cols, f32 -> f16 ----
    {
      const int r = tid >> 1, h = tid & 1;      // row, column half
      const int gm = m0 + r;
      unsigned short* dst = sA + r * 72 + h * 32;
      if (gm < M) {
        const float* src = A + (size_t)gm * K + k0 + h * 32;
        #pragma unroll
        for (int i = 0; i < 32; i += 4) {
          const float4 v = *(const float4*)(src + i);
          dst[i + 0] = float_to_half_bits(v.x);
          dst[i + 1] = float_to_half_bits(v.y);
          dst[i + 2] = float_to_half_bits(v.z);
          dst[i + 3] = float_to_half_bits(v.w);
        }
      } else {
        #pragma unroll
        for (int i = 0; i < 32; ++i) dst[i] = 0;
      }
    }
    // ---- dequant W tile: 64 rows x 64 cols, Q4_K -> f16 ----
    {
      const int r = tid >> 1, h = tid & 1;      // row, byte half
      const int gn = n0 + r;
      const int b   = k0 >> 8;                  // Q4_K block index
      const int off = k0 & 255;                 // offset inside block (0/64/128/192)
      const int g   = off >> 6;                 // quant group 0..3
      unsigned short* dst = sW + r * 72;
      if (gn < N) {
        const unsigned char* wr = W + (size_t)gn * (K >> 8) * 144 + (size_t)b * 144;
        const uint4 hdr = *(const uint4*)wr;    // d | dmin | sc[12]
        const float d    = half_to_float(hdr.x & 0xFFFFu);
        const float dmin = half_to_float(hdr.x >> 16);
        const unsigned char* scb = (const unsigned char*)&hdr + 4; // scale bytes start at block offset 4
        int sc0, mn0, sc1, mn1;
        q4k_scale_min(g * 2,     scb, &sc0, &mn0);
        q4k_scale_min(g * 2 + 1, scb, &sc1, &mn1);
        const float s0 = d * (float)sc0, b0 = dmin * (float)mn0;
        const float s1 = d * (float)sc1, b1 = dmin * (float)mn1;
        const uint4 qs = *(const uint4*)(wr + 16 + g * 32 + h * 16); // 16 B = 32 nibbles
        const unsigned char* qb = (const unsigned char*)&qs;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          // low nibble:  element g*64 + h*16 + i        -> sW col h*16 + i
          dst[h * 16 + i]      = float_to_half_bits(s0 * (float)(qb[i] & 0xF)      - b0);
          // high nibble: element g*64 + 32 + h*16 + i   -> sW col 32 + h*16 + i
          dst[32 + h * 16 + i] = float_to_half_bits(s1 * (float)((qb[i] >> 4) & 0xF) - b1);
        }
      } else {
        #pragma unroll
        for (int i = 0; i < 64; ++i) dst[i] = 0;
      }
    }
    __syncthreads();
    // ---- mma: 4 k16 steps x 8 m16n8k16 tiles per warp ----
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const int kc = kk * 16;
      unsigned int a[2][4];
      // A fragments: lanes 0-15 -> rows 0-15 @ col kc; lanes 16-31 -> rows 0-15 @ col kc+8.
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const unsigned addr = (unsigned)__cvta_generic_to_shared(
            &sA[(mw + mi * 16 + (lane & 15)) * 72 + kc + ((lane >> 4) << 3)]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a[mi][0]), "=r"(a[mi][1]), "=r"(a[mi][2]), "=r"(a[mi][3])
                     : "r"(addr));
      }
      unsigned int bb[2][4];
      // B fragments (transposed): two x4 loads cover the warp's 32 columns.
      #pragma unroll
      for (int nh = 0; nh < 2; ++nh) {
        const int nb = nw + nh * 16;
        const unsigned addr = (unsigned)__cvta_generic_to_shared(
            &sW[(nb + (lane & 7) + ((lane >> 4) << 3)) * 72
                + kc + ((lane >> 3) & 1) * 8]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(bb[nh][0]), "=r"(bb[nh][1]), "=r"(bb[nh][2]), "=r"(bb[nh][3])
                     : "r"(addr));
      }
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const unsigned int b0 = bb[nt >> 1][(nt & 1) * 2 + 0];
          const unsigned int b1 = bb[nt >> 1][(nt & 1) * 2 + 1];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       : "+f"(acc[mi][nt][0]), "+f"(acc[mi][nt][1]),
                         "+f"(acc[mi][nt][2]), "+f"(acc[mi][nt][3])
                       : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]),
                         "r"(b0), "r"(b1));
        }
    }
    __syncthreads();
  }
  // ---- epilogue: direct f32 stores, predicated on M/N remainders ----
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi)
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int r0 = m0 + mw + mi * 16 + (lane >> 2);   // abs row of c0/c1
      const int r8 = r0 + 8;                            // abs row of c2/c3
      const int c0 = n0 + nw + nt * 8 + (lane & 3) * 2; // abs col (even)
      if (r0 < M && c0 + 1 < N) {
        C[(size_t)r0 * N + c0]     = acc[mi][nt][0];
        C[(size_t)r0 * N + c0 + 1] = acc[mi][nt][1];
      }
      if (r8 < M && c0 + 1 < N) {
        C[(size_t)r8 * N + c0]     = acc[mi][nt][2];
        C[(size_t)r8 * N + c0 + 1] = acc[mi][nt][3];
      }
    }
  // === q4km_gemm_prefill end ===
}
)cuda";

// Launch configurations. gemv_decode_cfg's 10240-float staging threshold must
// stay in sync with the hard-coded `n_in <= 10240` inside q4km_gemv_decode.
struct GemvCfg { int grid_x; int block; size_t shared; };
inline GemvCfg gemv_decode_cfg(int n_in, int n_out) {
  const bool staged = n_in <= 10240;   // keep in sync with the kernel
  return { (n_out + 7) / 8, 256, staged ? (size_t)n_in * 4 : 0 };
}

struct GemmCfg { int grid_x; int grid_y; int block; size_t shared; };
inline GemmCfg gemm_prefill_cfg(int M, int N) {
  return { (N + 63) / 64, (M + 63) / 64, 128, 0 };   // smem is static (18 KiB)
}

// Standalone module source (fp16 helpers + q4k_scale_min + both kernels).
// Use this for tools that compile the kernels on their own; runner.cu and the
// unit test build their source from kernels::kQuantCommon instead.
inline std::string full_src() { return kCommon + kGemvDecode + kGemmPrefill; }

}  // namespace q4km
