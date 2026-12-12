// engine/src/q4km_kernels.cu
// ============================================================================
// Offline mirror of the two Q4_K_M kernels in include/engine/q4km_kernels.h.
//
// This machine has no CUDA toolkit (the engine compiles its kernels at runtime
// through NVRTC + the driver API -- see src/cuda.cpp), so this file is NOT
// part of build.sh. It exists so the kernels can be reviewed and diffed.
// NOTE: the bodies below reference half_to_float / float_to_half_bits /
// q4k_scale_min, which live in the NVRTC prelude (engine::fp16::kDeviceSrc +
// q4km::kCommon); prepend that prelude before any standalone nvcc compile,
// e.g.  nvcc -arch=sm_86 -ptx  (with the prelude pasted above the kernels).
//
// tests/test_q4km_kernels.cpp extract-checks that the kernel bodies between
// the "=== q4km_* begin/end ===" sentinels below are byte-identical (modulo
// trailing whitespace) to the R"cuda(...)" strings in the header, so the two
// copies can never drift apart.
//
// Block layout / dequant semantics: see the header comment. Requires
// n_in % 256 == 0 (GEMV) and K % 256 == 0 (GEMM).
// ============================================================================
#include <cuda_runtime.h>

// ---- GEMV (decode): identical body to q4km::kGemvDecode ----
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

// ---- GEMM (prefill): identical body to q4km::kGemmPrefill ----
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
