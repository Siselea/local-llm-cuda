#include "engine/quant_iq.h"

#include "engine/fp16.h"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace cpu {

// ggml ggml-common.h: GGML_TABLE_BEGIN(int8_t, kvalues_iq4nl, 16)
const std::int8_t kIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

namespace {

inline std::uint16_t load_u16_le(const unsigned char* p) {
  return static_cast<std::uint16_t>(static_cast<std::uint16_t>(p[0]) |
                                    (static_cast<std::uint16_t>(p[1]) << 8));
}

inline float load_fp16(const unsigned char* p) {
  return engine::fp16::half_to_float(load_u16_le(p));
}

// Low 4 scale bits live in scales_l (two nibbles per byte); the high 2 bits live
// in scales_h (two bits per sub-block, sub-block 0 in the lowest bits).
inline int subblock_scale(const unsigned char* scales_l, std::uint16_t scales_h, int ib) {
  const int lo = (scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F;
  const int hi = static_cast<int>((scales_h >> (2 * ib)) & 3u);
  return lo | (hi << 4);
}

#if defined(__AVX2__)
inline float hsum256_ps(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

// One 32-value IQ4_XS sub-block: dequantize with the byte-shuffle LUT and return
// sum_{j=0}^{31} (float)(dl * lut[index_j]) * x[j].  Each product is rounded to
// float before the horizontal sum, matching dequant_iq4_xs()'s weight rounding.
inline float dot_subblock_avx2(const unsigned char* q, float dl, const float* x) {
  const __m256i table = _mm256_broadcastsi128_si256(
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4NlValues)));
  const __m128i mask0f = _mm_set1_epi8(0x0F);
  const __m128i qv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
  const __m128i lo = _mm_and_si128(qv, mask0f);
  // Shift each byte's high nibble into the low nibble (16-bit shifts + mask keep
  // the neighbouring byte from leaking in).
  const __m128i hi = _mm_and_si128(_mm_srli_epi16(qv, 4), mask0f);
  // Lane 0 = low-nibble LUT values (out[0..15]), lane 1 = high-nibble values
  // (out[16..31]).
  const __m256i idx = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
  const __m256i vals = _mm256_shuffle_epi8(table, idx);
  const __m128i lane0 = _mm256_castsi256_si128(vals);
  const __m128i lane1 = _mm256_extracti128_si256(vals, 1);
  const __m256 dlv = _mm256_set1_ps(dl);
  // cvtepi8_epi32 reads the low 8 bytes and sign-extends: each vector is 8 weights.
  const __m256 w0 = _mm256_mul_ps(dlv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lane0)));
  const __m256 w1 = _mm256_mul_ps(
      dlv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lane0, 8))));
  const __m256 w2 = _mm256_mul_ps(dlv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lane1)));
  const __m256 w3 = _mm256_mul_ps(
      dlv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lane1, 8))));
  const __m256 p0 = _mm256_mul_ps(w0, _mm256_loadu_ps(x + 0));
  const __m256 p1 = _mm256_mul_ps(w1, _mm256_loadu_ps(x + 8));
  const __m256 p2 = _mm256_mul_ps(w2, _mm256_loadu_ps(x + 16));
  const __m256 p3 = _mm256_mul_ps(w3, _mm256_loadu_ps(x + 24));
  return hsum256_ps(_mm256_add_ps(_mm256_add_ps(p0, p1), _mm256_add_ps(p2, p3)));
}
#endif

}  // namespace

void dequant_iq4_nl(const void* block, float* out) {
  const unsigned char* p = static_cast<const unsigned char*>(block);
  const float d = load_fp16(p);
  const unsigned char* qs = p + 2;
  for (int j = 0; j < 16; ++j) {
    const unsigned char q = qs[j];
    out[j] = d * static_cast<float>(kIq4NlValues[q & 0x0Fu]);
    out[j + 16] = d * static_cast<float>(kIq4NlValues[q >> 4]);
  }
}

void dequant_iq4_xs(const void* block, float* out) {
  const unsigned char* p = static_cast<const unsigned char*>(block);
  const float d = load_fp16(p);
  const std::uint16_t scales_h = load_u16_le(p + 2);
  const unsigned char* scales_l = p + 4;
  const unsigned char* qs = p + 8;
  for (int ib = 0; ib < 8; ++ib) {
    const int ls = subblock_scale(scales_l, scales_h, ib);
    const float dl = d * static_cast<float>(ls - 32);
    const unsigned char* q = qs + ib * 16;
    float* o = out + ib * 32;
    for (int j = 0; j < 16; ++j) {
      const unsigned char qb = q[j];
      o[j] = dl * static_cast<float>(kIq4NlValues[qb & 0x0Fu]);
      o[j + 16] = dl * static_cast<float>(kIq4NlValues[qb >> 4]);
    }
  }
}

int iq4_xs_dot(const void* row, const float* x, int n_in, float* out) {
  if (out == nullptr || n_in < 0 || (n_in % kIq4XsBlockElems) != 0) return -1;
  if (n_in == 0) {
    *out = 0.0f;
    return 0;
  }
  if (row == nullptr || x == nullptr) return -1;

  const unsigned char* p = static_cast<const unsigned char*>(row);
  const int n_blocks = n_in / kIq4XsBlockElems;
  double acc = 0.0;
#if defined(__AVX2__)
  for (int b = 0; b < n_blocks; ++b, p += kIq4XsBlockBytes, x += kIq4XsBlockElems) {
    const float d = load_fp16(p);
    const std::uint16_t scales_h = load_u16_le(p + 2);
    const unsigned char* scales_l = p + 4;
    const unsigned char* qs = p + 8;
    for (int ib = 0; ib < 8; ++ib) {
      const int ls = subblock_scale(scales_l, scales_h, ib);
      const float dl = d * static_cast<float>(ls - 32);
      acc += static_cast<double>(dot_subblock_avx2(qs + ib * 16, dl, x + ib * 32));
    }
  }
#else
  for (int b = 0; b < n_blocks; ++b, p += kIq4XsBlockBytes, x += kIq4XsBlockElems) {
    const float d = load_fp16(p);
    const std::uint16_t scales_h = load_u16_le(p + 2);
    const unsigned char* scales_l = p + 4;
    const unsigned char* qs = p + 8;
    for (int ib = 0; ib < 8; ++ib) {
      const int ls = subblock_scale(scales_l, scales_h, ib);
      const float dl = d * static_cast<float>(ls - 32);
      const unsigned char* q = qs + ib * 16;
      const float* xb = x + ib * 32;
      for (int j = 0; j < 16; ++j) {
        const unsigned char qb = q[j];
        // Round each dequantized weight to float exactly as dequant_iq4_xs() does
        // before widening the product to double for a stable accumulation.
        const float w0 = dl * static_cast<float>(kIq4NlValues[qb & 0x0Fu]);
        const float w1 = dl * static_cast<float>(kIq4NlValues[qb >> 4]);
        acc += static_cast<double>(w0) * static_cast<double>(xb[j]);
        acc += static_cast<double>(w1) * static_cast<double>(xb[j + 16]);
      }
    }
  }
#endif
  *out = static_cast<float>(acc);
  return 0;
}

}  // namespace cpu
