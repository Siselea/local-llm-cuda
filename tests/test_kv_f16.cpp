// f16 KV P1: kv_write_f16 + f16 read branches of attn_tiled / attn_tiled_gqa /
// attn_tiled_pre.  Compares the f16-KV path against the f32-KV path on the same
// synthetic data (only the KV rounding differs), for D in {32,64,128,256} and
// GQA rep in {1,2,4,8}, decode (nsplit 1 and 4 + combine) and prefill.
//
// Acceptance: rel_l2(f16, f32) < 1e-3, finite outputs, and the per-(token,head)
// argmax over D (a unit-level "same token" proxy) is identical.
#include <algorithm>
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
  for (size_t i = 0; i < a.size(); ++i) {
    const double e = static_cast<double>(a[i]) - b[i];
    num += e * e;
    den += static_cast<double>(b[i]) * b[i];
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

bool same_argmax_per_row(const std::vector<float>& a, const std::vector<float>& b, int n_rows,
                         int D) {
  for (int r = 0; r < n_rows; ++r) {
    int ia = 0, ib = 0;
    for (int d = 1; d < D; ++d) {
      if (a[static_cast<size_t>(r) * D + d] > a[static_cast<size_t>(r) * D + ia]) ia = d;
      if (b[static_cast<size_t>(r) * D + d] > b[static_cast<size_t>(r) * D + ib]) ib = d;
    }
    if (ia != ib) return false;
  }
  return true;
}

void fill_random(std::vector<float>& v, uint32_t& s) {
  for (auto& x : v) {
    s = s * 1664525u + 1013904223u;
    x = (static_cast<float>((s >> 8) & 0xFFFFu) / 65535.f) * 2.f - 1.f;
  }
}

}  // namespace

int main() {
  try {
    cuda::init();
  } catch (const std::exception& e) {
    std::printf("test_kv_f16: SKIPPED (no CUDA: %s)\n", e.what());
    return 0;
  }
  const std::string src = kernels::kQuantCommon + kernels::kKvQuantCommon +
                          kernels::kKvWrite + kernels::kAttnTiled + kernels::kAttnCombine +
                          kernels::kAttnTiledGqa + kernels::kAttnTiledPre;
  cuda::Module mod(cuda::compile_ptx(src, "kv_f16.cu"));
  void* fn_write32 = mod.kernel("kv_write");
  void* fn_write16 = mod.kernel("kv_write_f16");
  void* fn_tiled = mod.kernel("attn_tiled");
  void* fn_tiled_gqa = mod.kernel("attn_tiled_gqa");
  void* fn_combine = mod.kernel("attn_combine");
  void* fn_pre = mod.kernel("attn_tiled_pre");

  const int n_kv = 2, max_seq = 16, n_tokens = 8;
  uint32_t seed = 0x51u;
  for (const int D : {32, 64, 128, 256}) {
    const int EL = D / 32;
    const int kv_elems = n_kv * max_seq * D;
    std::vector<float> kvsrc(static_cast<size_t>(n_tokens) * n_kv * D);
    fill_random(kvsrc, seed);
    // f32 cache via kv_write (projection layout [n_tokens][n_kv][D] -> cached rows)
    cuda::Buffer dkv(kvsrc.size() * 4);
    dkv.upload(kvsrc.data(), kvsrc.size() * 4);
    cuda::Buffer K32(static_cast<size_t>(kv_elems) * 4), V32(static_cast<size_t>(kv_elems) * 4);
    {
      const int start = 0;
      cuda::Buffer dpos(4);
      dpos.upload(&start, 4);
      int nkv = n_kv, d = D, ms = max_seq;
      void* pk = dkv.data();
      void* pK = K32.data();
      void* pV = V32.data();
      void* pp = dpos.data();
      void* args[] = {&pk, &pk, &pK, &pV, &pp, &nkv, &d, &ms};
      cuda::launch(fn_write32, n_tokens * n_kv, 1, 1, 32, 1, 1, 0, args);
    }
    // f16 cache via kv_write_f16 (same values, rounded)
    cuda::Buffer K16(static_cast<size_t>(kv_elems) * 2), V16(static_cast<size_t>(kv_elems) * 2);
    {
      const int start = 0;
      cuda::Buffer dpos(4);
      dpos.upload(&start, 4);
      int nkv = n_kv, d = D, ms = max_seq;
      void* pk = dkv.data();
      void* pK = K16.data();
      void* pV = V16.data();
      void* pp = dpos.data();
      void* args[] = {&pk, &pk, &pK, &pV, &pp, &nkv, &d, &ms};
      cuda::launch(fn_write16, n_tokens * n_kv, 1, 1, 128, 1, 1, 0, args);
    }
    // kv_write_f16 must match the host RN conversion of the f32 cache bit for bit
    {
      std::vector<float> k32(static_cast<size_t>(kv_elems)), v32(static_cast<size_t>(kv_elems));
      K32.download(k32.data(), K32.size());
      V32.download(v32.data(), V32.size());
      std::vector<unsigned short> kh16(static_cast<size_t>(kv_elems));
      std::vector<unsigned short> vh16(static_cast<size_t>(kv_elems));
      K16.download(kh16.data(), K16.size());
      V16.download(vh16.data(), V16.size());
      bool same = true;
      for (size_t i = 0; i < static_cast<size_t>(kv_elems); ++i) {
        if (kh16[i] != engine::fp16::float_to_half_bits(k32[i]) ||
            vh16[i] != engine::fp16::float_to_half_bits(v32[i])) {
          same = false;
          break;
        }
      }
      check(same, "kv_write_f16 bits equal host RN conversion (D=" + std::to_string(D) + ")");
    }
    (void)EL;
    for (const int rep : {1, 2, 4, 8}) {
      const int n_head = n_kv * rep;
      std::vector<float> q(static_cast<size_t>(n_tokens) * n_head * D);
      fill_random(q, seed);
      cuda::Buffer dq(q.size() * 4);
      dq.upload(q.data(), q.size() * 4);
      const int out_elems = n_tokens * n_head * D;
      // decode tiled, nsplit = 1
      for (const int nsplit : {1, 4}) {
        const int stride = D + 2;
        cuda::Buffer scratch(static_cast<size_t>(out_elems) * nsplit * stride * 4);
        std::vector<float> out32(out_elems), out16(out_elems);
        auto run = [&](void* fn, int kv_type, cuda::Buffer& Kc, cuda::Buffer& Vc,
                       std::vector<float>& out) {
          cuda::Buffer dout(out.size() * 4);
          cuda::Buffer dpos(4);
          const int start = 0;
          dpos.upload(&start, 4);
          int nh = n_head, nkv = n_kv, d = D, ms = max_seq, kt = kv_type, ns = nsplit,
              st = stride;
          void* pq = dq.data();
          void* pKf = K32.data();
          void* pVf = V32.data();
          void* pKq = Kc.data();
          void* pVq = Vc.data();
          void* po = dout.data();
          void* psc = scratch.data();
          void* pp = dpos.data();
          void* args[] = {&pq, &pKf, &pVf, &pKq, &pVq, &po, &psc, &pp, &nh, &nkv,
                          &d,  &ms, &kt,  &ns,  &st};
          cuda::launch(fn, n_tokens, n_head, nsplit, 32, 1, 1, 0, args);
          if (nsplit > 1) {
            void* args2[] = {&psc, &po, &nh, &d, &ns, &st};
            cuda::launch(fn_combine, n_tokens, n_head, 1, 64, 1, 1, 0, args2);
          }
          cuda::sync();
          dout.download(out.data(), out.size() * 4);
        };
        run(fn_tiled, 0, K32, V32, out32);
        run(fn_tiled, 3, K16, V16, out16);
        const double rel = rel_l2(out16, out32);
        const std::string tag = "tiled D=" + std::to_string(D) + " rep=" + std::to_string(rep) +
                                " nsplit=" + std::to_string(nsplit);
        check(rel < 1e-3, tag + " rel_l2 < 1e-3", "rel=" + std::to_string(rel));
        check(same_argmax_per_row(out16, out32, n_tokens * n_head, D), tag + " argmax equal");
        // GQA decode kernel covers rep >= 2
        if (rep >= 2) {
          const int block = 32 * rep;
          std::vector<float> g32(out_elems), g16(out_elems);
          auto run_gqa = [&](int kv_type, cuda::Buffer& Kc, cuda::Buffer& Vc,
                             std::vector<float>& out) {
            cuda::Buffer dout(out.size() * 4);
            cuda::Buffer dpos(4);
            const int start = 0;
            dpos.upload(&start, 4);
            int nh = n_head, nkv = n_kv, d = D, ms = max_seq, kt = kv_type, ns = nsplit,
                st = stride, rp = rep, wide = 0;
            void* pq = dq.data();
            void* pKf = K32.data();
            void* pVf = V32.data();
            void* pKq = Kc.data();
            void* pVq = Vc.data();
            void* po = dout.data();
            void* psc = scratch.data();
            void* pp = dpos.data();
            void* args[] = {&pq, &pKf, &pVf, &pKq, &pVq, &po, &psc, &pp, &nh, &nkv,
                            &d,  &ms, &kt,  &ns,  &st,  &rp, &wide};
            cuda::launch(fn_tiled_gqa, n_tokens, n_kv, nsplit, block, 1, 1, 0, args);
            if (nsplit > 1) {
              void* args2[] = {&psc, &po, &nh, &d, &ns, &st};
              cuda::launch(fn_combine, n_tokens, n_head, 1, 64, 1, 1, 0, args2);
            }
            cuda::sync();
            dout.download(out.data(), out.size() * 4);
          };
          run_gqa(0, K32, V32, g32);
          run_gqa(3, K16, V16, g16);
          const double relg = rel_l2(g16, g32);
          const std::string tagg = "gqa D=" + std::to_string(D) + " rep=" + std::to_string(rep) +
                                   " nsplit=" + std::to_string(nsplit);
          check(relg < 1e-3, tagg + " rel_l2 < 1e-3", "rel=" + std::to_string(relg));
          check(same_argmax_per_row(g16, g32, n_tokens * n_head, D), tagg + " argmax equal");
        }
      }
      // prefill kernel (rpb = min(8, n_tokens))
      {
        const int rpb = std::min(8, n_tokens);
        std::vector<float> p32(out_elems), p16(out_elems);
        auto run_pre = [&](int kv_type, cuda::Buffer& Kc, cuda::Buffer& Vc,
                           std::vector<float>& out) {
          cuda::Buffer dout(out.size() * 4);
          cuda::Buffer dpos(4);
          const int start = 0;
          dpos.upload(&start, 4);
          int nt = n_tokens, nh = n_head, nkv = n_kv, d = D, ms = max_seq, kt = kv_type;
          void* pq = dq.data();
          void* pKf = K32.data();
          void* pVf = V32.data();
          void* pKq = Kc.data();
          void* pVq = Vc.data();
          void* po = dout.data();
          void* pp = dpos.data();
          void* args[] = {&pq, &pKf, &pVf, &pKq, &pVq, &po, &pp, &nt, &nh, &nkv, &d, &ms,
                          &kt};
          cuda::launch(fn_pre, (n_tokens + rpb - 1) / rpb, n_head, 1, 32 * rpb, 1, 1, 0,
                       args);
          cuda::sync();
          dout.download(out.data(), out.size() * 4);
        };
        run_pre(0, K32, V32, p32);
        run_pre(3, K16, V16, p16);
        const double relp = rel_l2(p16, p32);
        const std::string tagp = "prefill D=" + std::to_string(D) + " rep=" + std::to_string(rep);
        check(relp < 1e-3, tagp + " rel_l2 < 1e-3", "rel=" + std::to_string(relp));
        check(same_argmax_per_row(p16, p32, n_tokens * n_head, D), tagp + " argmax equal");
      }
    }
  }
  if (g_fail != 0) {
    std::fprintf(stderr, "KV F16: FAILED (%d/%d checks)\n", g_fail, g_checks);
    return 1;
  }
  std::printf("KV F16: GREEN (%d checks)\n", g_checks);
  return 0;
}
