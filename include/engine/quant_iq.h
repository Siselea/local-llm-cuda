// GGML IQ4_XS / IQ4_NL dequantization (CPU reference implementation).
//
// Wire format -- copied from ggml's ggml-common.h and dequantize_row_iq4_* in
// ggml-quants.c (llama.cpp master, verified 2026-12-18):
//
//   block_iq4_nl  (18 bytes, 32 values)
//     uint16_t d;          // fp16 scale, little endian
//     uint8_t  qs[16];     // two 4-bit LUT indices per byte
//
//   block_iq4_xs  (136 bytes, 256 values)
//     uint16_t d;          // fp16 block scale, little endian
//     uint16_t scales_h;   // 2 high scale bits for each of the 8 sub-blocks
//     uint8_t  scales_l[4];// 4 low scale bits for each of the 8 sub-blocks
//     uint8_t  qs[128];    // two 4-bit LUT indices per byte
//
// For each 32-value IQ4_XS sub-block ib:
//   ls = (scales_l[ib/2] >> (4*(ib%2)) & 0xf) | ((scales_h >> (2*ib) & 3) << 4)
//   dl = d * float(ls - 32)
//   y[ib*32 + j     ] = dl * kIq4NlValues[qs[ib*16 + j] & 0xf]
//   y[ib*32 + j + 16] = dl * kIq4NlValues[qs[ib*16 + j] >>  4]
//
// This mirrors ggml's operation order and rounding exactly (fp16 -> fp32, then two
// separate fp32 multiplications), so results are bit-identical to
// dequantize_row_iq4_xs / dequantize_row_iq4_nl for the same block bytes.
#pragma once

#include <cstdint>

namespace cpu {

inline constexpr int kIq4NlBlockElems = 32;
inline constexpr int kIq4NlBlockBytes = 18;  // 2 + 16
inline constexpr int kIq4XsBlockElems = 256;
inline constexpr int kIq4XsBlockBytes = 136;  // 2 + 2 + 4 + 128

// ggml's kvalues_iq4nl[16] (int8): the non-linear 4-bit lookup table shared by
// IQ4_NL and IQ4_XS.
extern const std::int8_t kIq4NlValues[16];

// Dequantize one IQ4_NL block (18 bytes) into 32 floats.
void dequant_iq4_nl(const void* block, float* out);

// Dequantize one IQ4_XS block (136 bytes) into 256 floats.
void dequant_iq4_xs(const void* block, float* out);

// Fused dequantize + dot product for one IQ4_XS row:
//   *out = sum_{i=0}^{n_in-1} dequant_iq4_xs(row)[i] * x[i]
// `n_in` must be a non-negative multiple of kIq4XsBlockElems; `row` points at
// n_in/256 consecutive 136-byte blocks.  With n_in == 0 *out is set to 0 (row/x
// are not read).  Each dequantized weight is rounded to float exactly as in
// dequant_iq4_xs(); 32-value sub-block partial sums are then accumulated into a
// double.  The AVX2 path forms each sub-block sum with float32 vector arithmetic,
// so the dot product agrees with a double-precision reference to float32 accuracy
// (it is not bitwise identical).
// Returns 0 on success, -1 on invalid arguments (*out is left untouched).
int iq4_xs_dot(const void* row, const float* x, int n_in, float* out);

}  // namespace cpu
