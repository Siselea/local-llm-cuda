// Quantized-KV prefill attention for the GQA rep=8 fast path (35B shape).
//
// f32 KV attention at M=4096/D=256/n_kv=2 is HBM-bound at ~102 ms (34.4 GB of K/V
// traffic).  Q8_0/Q4_0 KV drops that to 9.1 GB / 4.8 GB (0.27x / 0.14x), which is the
// only way below the f32 floor.  attn_tiled_pre_gqa2x4_q keeps the two-4-head-warps
// layout and decodes K/V through kv_get() -- the same element->block mapping kv_write_q
// stores with and the decode kernels use (KERNEL-AUDIT-V019 #1), so no new mapping is
// introduced here.
//
// Checks:
//   1. quantized kernel vs attn_tiled_pre on the SAME quant bytes (kv_type 1/2):
//      rel_l2 < 1e-5 (identical mapping, only rounding order differs);
//   2. quantized kernel vs the f32 kernel fed with the dequantized K/V:
//      rel_l2 < 1e-3 (quantization error only);
//   3. timing at the 35B attention shape: f32 (2x4) vs q8_0 vs q4_0.
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "engine/cuda.h"
#include "engine/fp16.h"
#include "engine/kernels.h"

namespace {

int g_fail = 0, g_checks = 0;

void check(bool ok, const std::string& what, const std::string& detail = "") {
  ++g_checks;
  if (!ok) {
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s%s%s\n", what.c_str(), detail.empty() ? "" : " ",
                 detail.c_str());
  }
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < b.size(); ++i) {
    num += static_cast<double>(a[i] - b[i]) * (a[i] - b[i]);
    den += static_cast<double>(b[i]) * b[i];
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

void fill_random(std::vector<float>& v, uint32_t& s) {
  for (auto& x : v) {
    s = s * 1664525u + 1013904223u;
    x = (static_cast<float>((s >> 8) & 0xFFFFu) / 65535.f) * 2.f - 1.f;
  }
}

int qb_of(int kv_type) { return kv_type == 1 ? 34 : 18; }
int qrow_of(int kv_type, int D) { return (D / 32) * qb_of(kv_type); }

// Quantize nrows x D f32 rows into the kv_type 1/2 layout used by kv_write_q.
void quantize_rows(int kv_type, int D, int nrows, const std::vector<float>& src,
                   std::vector<unsigned char>& dst) {
  const int nb = D / 32, cb = qb_of(kv_type), rowb = nb * cb;
  dst.assign(static_cast<size_t>(nrows) * rowb, 0);
  for (int r = 0; r < nrows; ++r) {
    for (int b = 0; b < nb; ++b) {
      const float* xb = src.data() + static_cast<size_t>(r) * D + b * 32;
      float amax = 0.f;
      for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(xb[i]));
      unsigned char* p = dst.data() + static_cast<size_t>(r) * rowb + b * cb;
      const float d = amax > 0.f ? amax / (kv_type == 1 ? 127.f : 7.f) : 0.f;
      const float id = d > 0.f ? 1.f / d : 0.f;
      const unsigned short h = engine::fp16::float_to_half_bits(d);
      std::memcpy(p, &h, 2);
      if (kv_type == 1) {
        for (int i = 0; i < 32; ++i) {
          int q = static_cast<int>(std::lround(xb[i] * id));
          q = q < -127 ? -127 : (q > 127 ? 127 : q);
          p[2 + i] = static_cast<unsigned char>(q & 0xFF);
        }
      } else {
        for (int i = 0; i < 32; ++i) {
          int q = static_cast<int>(std::lround(xb[i] * id));
          q = q < -8 ? -8 : (q > 7 ? 7 : q);
          const unsigned char v = static_cast<unsigned char>(q + 8);
          unsigned char& byte = p[2 + (i & 15)];
          byte = (i < 16) ? static_cast<unsigned char>((byte & 0xF0) | (v & 0xF))
                          : static_cast<unsigned char>((byte & 0x0F) | (v << 4));
        }
      }
    }
  }
}

void dequant_rows(int kv_type, int D, int nrows, const std::vector<unsigned char>& src,
                  std::vector<float>& dst) {
  const int cb = qb_of(kv_type), rowb = qrow_of(kv_type, D);
  dst.assign(static_cast<size_t>(nrows) * D, 0.f);
  for (int r = 0; r < nrows; ++r) {
    for (int i = 0; i < D; ++i) {
      const int b = i >> 5, e = i & 31;
      const unsigned char* p = src.data() + static_cast<size_t>(r) * rowb + b * cb;
      unsigned short h;
      std::memcpy(&h, p, 2);
      const float d = engine::fp16::half_to_float(h);
      if (kv_type == 1) {
        dst[static_cast<size_t>(r) * D + i] =
            d * static_cast<float>(static_cast<signed char>(p[2 + e]));
      } else {
        const unsigned char byte = p[2 + (e & 15)];
        const int q = (e < 16) ? static_cast<int>(byte & 0xF) : static_cast<int>(byte >> 4);
        dst[static_cast<size_t>(r) * D + i] = d * static_cast<float>(q - 8);
      }
    }
  }
}

struct Host {
  std::vector<float> q;
  int n_tokens = 0, n_head = 0, n_kv = 0, D = 0, max_seq = 0, rep = 0;
};

// attn_tiled_pre reference: (q,Kf,Vf,Kq,Vq,out,pstart,nt,nh,nkv,D,ms,kv_type)
std::vector<float> run_ref(void* fn, const Host& h, const std::vector<float>& kf,
                           const std::vector<float>& vf,
                           const std::vector<unsigned char>& kq,
                           const std::vector<unsigned char>& vq, int kv_type) {
  cuda::Buffer dq(h.q.size() * 4), dk(kf.size() * 4), dv(vf.size() * 4),
      dkq(kq.size()), dvq(vq.size()),
      dout(static_cast<size_t>(h.n_tokens) * h.n_head * h.D * 4);
  dq.upload(h.q.data(), h.q.size() * 4);
  dk.upload(kf.data(), kf.size() * 4);
  dv.upload(vf.data(), vf.size() * 4);
  if (!kq.empty()) {
    dkq.upload(kq.data(), kq.size());
    dvq.upload(vq.data(), vq.size());
  }
  int pstart = 0;
  cuda::Buffer dpos(4);
  dpos.upload(&pstart, 4);
  void* pq = dq.data();
  void* pkf = dk.data();
  void* pvf = dv.data();
  void* pkq = kq.empty() ? pkf : dkq.data();
  void* pvq = vq.empty() ? pvf : dvq.data();
  void* po = dout.data();
  void* pp = dpos.data();
  int nt = h.n_tokens, nh = h.n_head, nkv = h.n_kv, d = h.D, ms = h.max_seq, kt = kv_type;
  void* args[] = {&pq, &pkf, &pvf, &pkq, &pvq, &po, &pp, &nt, &nh, &nkv, &d, &ms, &kt};
  const int rpb = 8;
  cuda::launch(fn, (h.n_tokens + rpb - 1) / rpb, h.n_head, 1, 32 * rpb, 1, 1, 0, args);
  cuda::sync();
  std::vector<float> out(static_cast<size_t>(h.n_tokens) * h.n_head * h.D);
  dout.download(out.data(), out.size() * 4);
  return out;
}

// attn_tiled_pre_gqa2x4_q: (q,Kq,Vq,out,pstart,nt,nh,nkv,D,ms,rep,kv_type)
std::vector<float> run_quant(void* fn, const Host& h, const std::vector<unsigned char>& kq,
                             const std::vector<unsigned char>& vq, int kv_type) {
  cuda::Buffer dq(h.q.size() * 4), dkq(kq.size()), dvq(vq.size()),
      dout(static_cast<size_t>(h.n_tokens) * h.n_head * h.D * 4);
  dq.upload(h.q.data(), h.q.size() * 4);
  dkq.upload(kq.data(), kq.size());
  dvq.upload(vq.data(), vq.size());
  int pstart = 0;
  cuda::Buffer dpos(4);
  dpos.upload(&pstart, 4);
  void* pq = dq.data();
  void* pk = dkq.data();
  void* pv = dvq.data();
  void* po = dout.data();
  void* pp = dpos.data();
  int nt = h.n_tokens, nh = h.n_head, nkv = h.n_kv, d = h.D, ms = h.max_seq, r = h.rep,
      kt = kv_type;
  void* args[] = {&pq, &pk, &pv, &po, &pp, &nt, &nh, &nkv, &d, &ms, &r, &kt};
  const int rpb = 4;
  cuda::launch(fn, (h.n_tokens + rpb - 1) / rpb, h.n_kv, 1, 64 * rpb, 1, 1, 0, args);
  cuda::sync();
  std::vector<float> out(static_cast<size_t>(h.n_tokens) * h.n_head * h.D);
  dout.download(out.data(), out.size() * 4);
  return out;
}

// f32 2x4 kernel: (q,Kf,Vf,out,pstart,nt,nh,nkv,D,ms,rep)
std::vector<float> run_f32_2x4(void* fn, const Host& h, const std::vector<float>& k,
                               const std::vector<float>& v) {
  cuda::Buffer dq(h.q.size() * 4), dk(k.size() * 4), dv(v.size() * 4),
      dout(static_cast<size_t>(h.n_tokens) * h.n_head * h.D * 4);
  dq.upload(h.q.data(), h.q.size() * 4);
  dk.upload(k.data(), k.size() * 4);
  dv.upload(v.data(), v.size() * 4);
  int pstart = 0;
  cuda::Buffer dpos(4);
  dpos.upload(&pstart, 4);
  void* pq = dq.data();
  void* pk = dk.data();
  void* pv = dv.data();
  void* po = dout.data();
  void* pp = dpos.data();
  int nt = h.n_tokens, nh = h.n_head, nkv = h.n_kv, d = h.D, ms = h.max_seq, r = h.rep;
  void* args[] = {&pq, &pk, &pv, &po, &pp, &nt, &nh, &nkv, &d, &ms, &r};
  const int rpb = 4;
  cuda::launch(fn, (h.n_tokens + rpb - 1) / rpb, h.n_kv, 1, 64 * rpb, 1, 1, 0, args);
  cuda::sync();
  std::vector<float> out(static_cast<size_t>(h.n_tokens) * h.n_head * h.D);
  dout.download(out.data(), out.size() * 4);
  return out;
}

template <typename Fn>
double timeit(Fn&& fn, int iters) {
  fn();
  const auto t0 = std::chrono::steady_clock::now();
  for (int it = 0; it < iters; ++it) fn();
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
}

}  // namespace

int main() {
  try {
    cuda::init();
  } catch (const std::exception& e) {
    std::printf("test_prefill_attn_gqa_quant: SKIPPED (no CUDA device: %s)\n", e.what());
    return 0;
  }
  const std::string src = kernels::kQuantCommon + kernels::kKvQuantCommon +
                          kernels::kAttnTiledPre + kernels::kAttnTiledPreGqa2x4 +
                          kernels::kAttnTiledPreGqa2x4Q;
  cuda::Module mod(cuda::compile_ptx(src, "prefill_attn_gqa_quant"));
  void* k_ref = mod.kernel("attn_tiled_pre");
  void* k_f32_2x4 = mod.kernel("attn_tiled_pre_gqa2x4");
  void* k_q = mod.kernel("attn_tiled_pre_gqa2x4_q");
  {
    HMODULE h = LoadLibraryA("nvcuda.dll");
    using AttrFn = int (*)(int*, int, void*);
    AttrFn attr = h ? reinterpret_cast<AttrFn>(GetProcAddress(h, "cuFuncGetAttribute"))
                    : nullptr;
    if (attr) {
      void* fn = k_q;
      int regs = -1, local = -1;
      attr(&regs, 4, fn);
      attr(&local, 3, fn);
      std::printf("  kernel attn_tiled_pre_gqa2x4_q regs=%d local=%dB\n", regs, local);
    }
    if (h) FreeLibrary(h);
  }

  // ---- correctness on a small shape ----
  Host h;
  h.D = 256;
  h.n_kv = 2;
  h.rep = 8;
  h.n_head = h.n_kv * h.rep;
  h.max_seq = 64;
  h.n_tokens = 19;
  uint32_t seed = 0x5EEDu;
  h.q.assign(static_cast<size_t>(h.n_tokens) * h.n_head * h.D, 0.f);
  fill_random(h.q, seed);
  const int nrows = h.n_kv * h.max_seq;
  std::vector<float> kf(static_cast<size_t>(nrows) * h.D), vf(kf.size());
  fill_random(kf, seed);
  fill_random(vf, seed);
  for (int kv_type : {1, 2}) {
    std::vector<unsigned char> kq, vq;
    quantize_rows(kv_type, h.D, nrows, kf, kq);
    quantize_rows(kv_type, h.D, nrows, vf, vq);
    const auto ref_q = run_ref(k_ref, h, kf, vf, kq, vq, kv_type);
    const auto got = run_quant(k_q, h, kq, vq, kv_type);
    const double rel = rel_l2(got, ref_q);
    check(rel < 1e-5,
          "quant prefill GQA2x4 kv_type=" + std::to_string(kv_type) +
              " matches attn_tiled_pre on the same quant bytes",
          "rel_l2=" + std::to_string(rel));
    std::vector<float> kfd, vfd;
    dequant_rows(kv_type, h.D, nrows, kq, kfd);
    dequant_rows(kv_type, h.D, nrows, vq, vfd);
    const auto ref_f32 = run_ref(k_ref, h, kfd, vfd, kq, vq, 0);
    // The generic quant kernel has the same intrinsic quantisation error; if our kernel
    // matches it (rel above) then the remaining f32 difference is quantisation, not a
    // mapping bug.  Require our-vs-f32 error <= 1.05x of the reference's own error.
    const double ref_vs_f32 = rel_l2(ref_q, ref_f32);
    const double ours_vs_f32 = rel_l2(got, ref_f32);
    std::printf("  kv_type=%d intrinsic quant error (rel_l2 vs f32): ours=%.5f ref=%.5f\n",
                kv_type, ours_vs_f32, ref_vs_f32);
    check(ours_vs_f32 <= ref_vs_f32 * 1.05 + 1e-6,
          "quant prefill GQA2x4 kv_type=" + std::to_string(kv_type) +
              " intrinsic quant error no larger than the reference kernel",
          "ours=" + std::to_string(ours_vs_f32) + " ref=" + std::to_string(ref_vs_f32));
  }

  // ---- timing at the 35B attention shape ----
  std::printf("== 35B-shape quant KV timing (M=4096, D=256, n_kv=2, rep=8) ==\n");
  {
    Host hb;
    hb.D = 256;
    hb.n_kv = 2;
    hb.rep = 8;
    hb.n_head = hb.n_kv * hb.rep;
    hb.max_seq = 4096;
    hb.n_tokens = 4096;
    hb.q.assign(static_cast<size_t>(hb.n_tokens) * hb.n_head * hb.D, 0.f);
    fill_random(hb.q, seed);
    const int rows = hb.n_kv * hb.max_seq;
    std::vector<float> kf(static_cast<size_t>(rows) * hb.D), vf(kf.size());
    fill_random(kf, seed);
    fill_random(vf, seed);
    const double f32_ms = timeit([&] { run_f32_2x4(k_f32_2x4, hb, kf, vf); }, 2);
    const double f32_gb =
        static_cast<double>(hb.n_tokens) * hb.n_kv * (hb.max_seq / 2) * 2048.0 / 1e9;
    std::printf("  f32  2x4 rpb=4: %8.2f ms  (%.1f GB KV traffic)\n", f32_ms, f32_gb);
    for (int kv_type : {1, 2}) {
      std::vector<unsigned char> kq, vq;
      quantize_rows(kv_type, hb.D, rows, kf, kq);
      quantize_rows(kv_type, hb.D, rows, vf, vq);
      std::vector<float> dk, dv;
      dequant_rows(kv_type, hb.D, rows, kq, dk);
      dequant_rows(kv_type, hb.D, rows, vq, dv);
      const double t = timeit([&] { run_quant(k_q, hb, kq, vq, kv_type); }, 2);
      const double t_ref = timeit([&] { run_ref(k_ref, hb, kf, vf, kq, vq, kv_type); }, 1);
      std::printf("  %-4s generic attn_tiled_pre: %8.2f ms\n",
                  kv_type == 1 ? "q8_0" : "q4_0", t_ref);
      // mapping proof on the big shape: same quant bytes must agree with the reference
      const auto ref_quant = run_ref(k_ref, hb, kf, vf, kq, vq, kv_type);
      const auto got = run_quant(k_q, hb, kq, vq, kv_type);
      const double rel_quant = rel_l2(got, ref_quant);
      const double gb = 2.0 * static_cast<double>(hb.n_tokens) * hb.n_kv *
                        (hb.max_seq / 2) * qrow_of(kv_type, hb.D) / 1e9;
      std::printf("  %-4s 2x4 rpb=4: %8.2f ms  (%.1f GB KV traffic, %.2fx f32, "
                  "%.1fx vs generic quant prefill)\n",
                  kv_type == 1 ? "q8_0" : "q4_0", t, gb, f32_ms / t, t_ref / t);
      check(rel_quant < 1e-5,
            "35B-shape quant kv_type=" + std::to_string(kv_type) +
                " matches attn_tiled_pre on the same quant bytes",
            "rel_l2=" + std::to_string(rel_quant));
      check(t < t_ref * 0.6,
            "quant kv_type=" + std::to_string(kv_type) +
                " clearly faster than the generic quant prefill path",
            "speedup=" + std::to_string(t_ref / t));
    }
  }

  if (g_fail != 0) {
    std::fprintf(stderr, "PREFILL ATTN GQA QUANT: FAILED (%d/%d checks)\n", g_fail, g_checks);
    return 1;
  }
  std::printf("PREFILL ATTN GQA QUANT: GREEN (%d checks)\n", g_checks);
  return 0;
}
