#pragma once
// Qwen4-35B-A3B (arch qwen4exp) kernels: hyper-connection mixer / inject,
// PLE table row dequant + gated convolution, indexer block keys and sparse
// attention.  Appended to the runner CUDA source after kernels::kDequantIQ4
// (uses half_to_float / iq4nl_lut from there).

namespace qwen4 {

inline const char* kQwen4Kernels = R"cuda(
// ---- block-wide sum reduction (blockDim multiple of 32, <= 1024) ----
__device__ __forceinline__ float q4_reduce_sum(float v, float* sh) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  if (lane == 0) sh[wid] = v;
  __syncthreads();
  const int nw = (int)(blockDim.x >> 5);
  float r = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.f;
  if (wid == 0) {
    for (int o = 16; o > 0; o >>= 1) r += __shfl_down_sync(0xffffffffu, r, o);
    if (threadIdx.x == 0) sh[0] = r;
  }
  __syncthreads();
  const float res = sh[0];
  __syncthreads();
  return res;
}

// y[r,:] = x[r,:] * rsqrt(mean(x[r,g]^2) + eps) * w[g*grp + i] over groups of grp.
// grid = rows * (n / grp), block = 256.
extern "C" __global__ void q4_grms(const float* __restrict__ x, const float* __restrict__ w,
                                   float* __restrict__ y, int rows, int n, int grp, float eps) {
  __shared__ float sh[32];
  const int ng = n / grp;
  const int g = (int)blockIdx.x % ng;
  const int r = (int)blockIdx.x / ng;
  const long long base = (long long)r * n + (long long)g * grp;
  float ss = 0.f;
  for (int i = threadIdx.x; i < grp; i += blockDim.x) {
    const float v = x[base + i];
    ss += v * v;
  }
  const float tot = q4_reduce_sum(ss, sh);
  const float inv = rsqrtf(tot / (float)grp + eps);
  for (int i = threadIdx.x; i < grp; i += blockDim.x)
    y[base + i] = x[base + i] * inv * w[(long long)g * grp + i];
}

// a = silu(u / 4)
extern "C" __global__ void q4_silu_quarter(const float* __restrict__ u, float* __restrict__ a,
                                           long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float x = u[i] * 0.25f;
    a[i] = x / (1.f + expf(-x));
  }
}

// mixed[t,d] = (1/hc) * sum_s sigmoid(mlog[t,s,d]) * hn[t,s,d]
// inj[t,s] = 2 * sigmoid(injraw[t,s] / 4) when injraw != 0.
extern "C" __global__ void q4_hc_combine(const float* __restrict__ hn,
                                         const float* __restrict__ mlog,
                                         float* __restrict__ mixed,
                                         const float* __restrict__ injraw,
                                         float* __restrict__ inj, int rows, int H, int hc) {
  const int t = (int)blockIdx.x;
  if (t >= rows) return;
  const long long base = (long long)t * hc * H;
  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    float acc = 0.f;
    for (int s = 0; s < hc; ++s) {
      const float m = mlog[base + (long long)s * H + d];
      acc += (1.f / (1.f + expf(-m))) * hn[base + (long long)s * H + d];
    }
    mixed[(long long)t * H + d] = acc / (float)hc;
  }
  if (injraw != 0 && threadIdx.x < hc) {
    inj[(long long)t * hc + threadIdx.x] =
        2.f / (1.f + expf(-injraw[(long long)t * hc + threadIdx.x] * 0.25f));
  }
}

// h[t,s,d] += inj[t,s] * y[t,d]
extern "C" __global__ void q4_hc_inject(float* __restrict__ h, const float* __restrict__ inj,
                                        const float* __restrict__ y, int rows, int H, int hc) {
  const int t = (int)blockIdx.x;
  if (t >= rows) return;
  const long long base = (long long)t * hc * H;
  const long long yb = (long long)t * H;
  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    const float v = y[yb + d];
    for (int s = 0; s < hc; ++s)
      h[base + (long long)s * H + d] += inj[(long long)t * hc + s] * v;
  }
}

// h[t,s,d] = x[t,d] for all streams (start of a sequence)
extern "C" __global__ void q4_broadcast_h(const float* __restrict__ x, float* __restrict__ h,
                                          int rows, int H, int hc) {
  const long long total = (long long)rows * H;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (long long)gridDim.x * blockDim.x) {
    const int t = (int)(i / H);
    const int d = (int)(i % H);
    const long long base = (long long)t * hc * H;
    const float v = x[i];
    for (int s = 0; s < hc; ++s) h[base + (long long)s * H + d] = v;
  }
}

// h[t,s,d] += y[t,d]  (PLE residual, broadcast over streams)
extern "C" __global__ void q4_ple_add(const float* __restrict__ y, float* __restrict__ h,
                                      int rows, int H, int hc) {
  const long long total = (long long)rows * hc * H;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (long long)gridDim.x * blockDim.x) {
    h[i] += y[i];
  }
}

// raw: [rows, 16, 72] IQ4_NL head rows; out: [rows, 16*128] dequantized embeddings.
// grid = rows, block = 256.
extern "C" __global__ void q4_ple_dequant(const unsigned char* __restrict__ raw,
                                          float* __restrict__ out, int rows) {
  const int t = (int)blockIdx.x;
  if (t >= rows) return;
  const unsigned char* r = raw + (long long)t * 16 * 72;
  float* o = out + (long long)t * 2048;
  for (int idx = threadIdx.x; idx < 2048; idx += blockDim.x) {
    const int h = idx >> 7;
    const int d = idx & 127;
    const int b = d >> 5;
    const int j = d & 31;
    const unsigned char* p = r + h * 72 + b * 18;
    const float dd = half_to_float(*(const unsigned short*)p);
    const unsigned char* qs = p + 2;
    const int nib = (j < 16) ? (qs[j] & 0xF) : (qs[j - 16] >> 4);
    o[idx] = dd * iq4nl_lut(nib);
  }
}

// G[t,s,d] = sigmoid(sign(g)*sqrt(max(|g|,1e-6))) * value[t,d], g = dot(kn,qn)/sqrt(2048)
// kn/qn/value: [rows, hc*H]; G: [rows, hc*H].  grid = rows, block = 256.
extern "C" __global__ void q4_ple_gate(const float* __restrict__ kn,
                                       const float* __restrict__ qn,
                                       const float* __restrict__ value,
                                       float* __restrict__ G, int rows, int H, int hc,
                                       float inv_sqrt_h) {
  const int t = (int)blockIdx.x;
  if (t >= rows) return;
  __shared__ float sh[32];
  __shared__ float sg[8];
  const long long base = (long long)t * hc * H;
  for (int s = 0; s < hc; ++s) {
    float dsum = 0.f;
    for (int d = threadIdx.x; d < H; d += blockDim.x)
      dsum += kn[base + (long long)s * H + d] * qn[base + (long long)s * H + d];
    const float dot = q4_reduce_sum(dsum, sh);
    if (threadIdx.x == 0) {
      const float g = dot * inv_sqrt_h;
      const float ag = fabsf(g);
      const float gs0 = sqrtf(ag > 1e-6f ? ag : 1e-6f);
      const float gs = (g < 0.f) ? -gs0 : gs0;
      sg[s] = 1.f / (1.f + expf(-gs));
    }
    __syncthreads();
  }
  for (int s = 0; s < hc; ++s) {
    const float gs = sg[s];
    for (int d = threadIdx.x; d < H; d += blockDim.x)
      G[base + (long long)s * H + d] = gs * value[(long long)t * H + d];
  }
}

// y[t,c] = G[t,c] + silu(sum_k w[c*4+k] * src(t-lag_k)), lags = {9,6,3,0};
// src(<0) comes from the 9-row conv state (state[(idx+9)*C+c], oldest first).
// grid = (C/256, rows), block = 256.
extern "C" __global__ void q4_ple_conv(const float* __restrict__ Gn,
                                       const float* __restrict__ G,
                                       const float* __restrict__ w,
                                       const float* __restrict__ state,
                                       float* __restrict__ y, int rows, int C) {
  const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int t = (int)blockIdx.y;
  const float ww[4] = {w[c * 4 + 0], w[c * 4 + 1], w[c * 4 + 2], w[c * 4 + 3]};
  const int lags[4] = {9, 6, 3, 0};
  float acc = 0.f;
  for (int k = 0; k < 4; ++k) {
    const int idx = t - lags[k];
    const float v = (idx >= 0) ? Gn[(long long)idx * C + c] : state[(long long)(idx + 9) * C + c];
    acc += ww[k] * v;
  }
  y[(long long)t * C + c] = G[(long long)t * C + c] + acc / (1.f + expf(-acc));
}

// state' = last 9 rows of Gn (oldest first); state is updated in place.
extern "C" __global__ void q4_ple_conv_state(const float* __restrict__ Gn,
                                             float* __restrict__ state, int rows, int C) {
  const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  float v[9];
  for (int i = 0; i < 9; ++i) v[i] = state[(long long)i * C + c];
  for (int i = 0; i < 9; ++i) {
    const int src = rows - 9 + i;
    float nv;
    if (src >= 0) {
      nv = Gn[(long long)src * C + c];
    } else {
      const int old = i + rows;
      nv = (old < 9) ? v[old] : Gn[(long long)(old - 9) * C + c];
    }
    state[(long long)i * C + c] = nv;
  }
}

// Indexer query: [rows, 4, 128] -> RMSNorm128 (plain weight qnorm) -> RoPE64 at
// absolute position start_pos + t.  grid = rows*4, block = 128.
extern "C" __global__ void q4_idx_q_norm_rope(const float* __restrict__ qraw,
                                              const float* __restrict__ qnorm,
                                              const float* __restrict__ invfreq,
                                              float* __restrict__ qout, int rows, int start_pos,
                                              int D, float eps) {
  __shared__ float sh[32];
  __shared__ float xs[128];
  const int t = (int)blockIdx.x / 4;
  if (t >= rows) return;
  const int h = (int)blockIdx.x % 4;
  const int d = threadIdx.x;
  const long long base = ((long long)t * 4 + h) * D;
  const float m = qraw[base + d];
  const float ss = q4_reduce_sum(m * m, sh);
  const float x = m * rsqrtf(ss / (float)D + eps) * qnorm[d];
  xs[d] = x;
  __syncthreads();
  float y = x;
  if (d < 64) {
    const int i = d & 31;
    const float ang = (float)(start_pos + t) * invfreq[i];
    const float c = cosf(ang), sn = sinf(ang);
    if (d < 32) y = xs[d] * c - xs[d + 32] * sn;
    else y = xs[d] * c + xs[d - 32] * sn;
  }
  qout[base + d] = y;
}

// Indexer block keys: kb[j,:] = RoPE_{4j}(RMSNorm_128(mean4(kraw[4j..4j+3]))).
// kraw: [nb*4, D]; knorm: [D]; invfreq: [32]; kb: [nb, D].  grid = nb, block = 128.
extern "C" __global__ void q4_idx_block_keys(const float* __restrict__ kraw,
                                             const float* __restrict__ knorm,
                                             const float* __restrict__ invfreq,
                                             float* __restrict__ kb, int nb, int D, float eps) {
  __shared__ float sh[32];
  __shared__ float xs[128];
  const int j = (int)blockIdx.x;
  if (j >= nb) return;
  const int d = threadIdx.x;
  float m = 0.f;
  for (int i = 0; i < 4; ++i) m += kraw[(long long)(j * 4 + i) * D + d];
  m *= 0.25f;
  const float ss = q4_reduce_sum(m * m, sh);
  const float x = m * rsqrtf(ss / (float)D + eps) * knorm[d];
  xs[d] = x;
  __syncthreads();
  float y = x;
  if (d < 64) {
    const int i = d & 31;
    const float ang = (float)(4 * j) * invfreq[i];
    const float c = cosf(ang), sn = sinf(ang);
    if (d < 32) y = xs[d] * c - xs[d + 32] * sn;
    else y = xs[d] * c + xs[d - 32] * sn;
  }
  kb[(long long)j * D + d] = y;
}

// scores[t,j] = (1/sqrt(D)) * sum_h relu(dot(q[t,h,:], kb[j,:])), h < n_head (4),
// for j < nb = (start_pos + t + 1) / 4.  grid = T, block = 128.
extern "C" __global__ void q4_idx_scores(const float* __restrict__ q,
                                         const float* __restrict__ kb,
                                         float* __restrict__ scores, int T, int nbmax,
                                         int n_head, int D, int start_pos, float inv_sqrt_d) {
  const int t = (int)blockIdx.x;
  if (t >= T) return;
  const int nb = (start_pos + t + 1) >> 2;
  const float* qb = q + (long long)t * n_head * D;
  for (int j = threadIdx.x; j < nb; j += blockDim.x) {
    const float* kbj = kb + (long long)j * D;
    float s = 0.f;
    for (int h = 0; h < n_head; ++h) {
      const float* qh = qb + (long long)h * D;
      float dot = 0.f;
      for (int d = 0; d < D; ++d) dot += qh[d] * kbj[d];
      s += (dot > 0.f) ? dot : 0.f;
    }
    scores[(long long)t * nbmax + j] = s * inv_sqrt_d;
  }
}

// Sparse attention over the selected token list.
// q [T, n_head, D]; kc/vc [n_kv, max_seq, D]; sel [T, 2052]; cnt [T]; out [T, n_head, D].
// One block per (query, head), blockDim.x == D (256), online softmax in registers.
extern "C" __global__ void q4_sparse_attn(const float* __restrict__ q,
                                          const float* __restrict__ kc,
                                          const float* __restrict__ vc,
                                          const int* __restrict__ sel,
                                          const int* __restrict__ cnt,
                                          float* __restrict__ out, int T, int n_head, int n_kv,
                                          int D, int max_seq, float scale) {
  __shared__ float sh[32];
  const int t = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int d = threadIdx.x;
  if (d >= D) return;
  const float qv = q[((long long)t * n_head + h) * D + d];
  const int kvh = (h * n_kv) / n_head;
  const int n = cnt[t];
  const int* S = sel + (long long)t * 2052;
  const float* kbase = kc + (long long)kvh * max_seq * D;
  const float* vbase = vc + (long long)kvh * max_seq * D;
  float m = -1e30f, l = 0.f, acc = 0.f;
  for (int i = 0; i < n; ++i) {
    const int j = S[i];
    const float dot = qv * kbase[(long long)j * D + d];
    const float dot_sum = q4_reduce_sum(dot, sh);
    const float s = dot_sum * scale;
    const float m_new = fmaxf(m, s);
    const float alpha = __expf(m - m_new);
    const float beta = __expf(s - m_new);
    l = l * alpha + beta;
    acc = acc * alpha + beta * vbase[(long long)j * D + d];
    m = m_new;
  }
  out[((long long)t * n_head + h) * D + d] = acc / l;
}
)cuda";

}  // namespace qwen4
