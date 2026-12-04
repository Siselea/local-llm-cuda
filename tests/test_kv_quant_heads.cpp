// Quantized-KV attention: lane -> quant-block mapping for every supported head_dim.
//
// External audit v0.1.9 #1: the tiled attention kernels decoded the quantized KV cache
// with
//     EL  = D / 32;  grp = 32 / EL;  qblk = lane / grp;  qoff = (lane % grp) * EL;
// which only works when 32 % EL == 0 (D in {32,64,128,256}).  For D = 96/160/192/224
// (EL = 3/5/6/7) the integer division truncates: the last lanes index a quant block
// that does not exist (out-of-bounds read) and the last dims of every block are never
// accumulated.  The fix keeps the original fast path for the divisible dimensions and
// decodes element-by-element with kv_get() (block = i>>5, elem = i&31) otherwise.
//
// This test exercises attn_tiled (decode, nsplit 1 and 2 + combine), attn_tiled_gqa
// (decode with a GQA group) and attn_tiled_pre (prefill) for both quantized KV types
// and every head_dim, comparing the quantized path against the same kernel fed with
// the dequantized float values (kv_type == 0).  A wrong block mapping shows up both as
// an OOB read and as a large relative error.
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

int nb_of(int D) { return D / 32; }
int cb_of(int kv_type) { return kv_type == 1 ? 34 : 18; }
int rowb_of(int kv_type, int D) { return nb_of(D) * cb_of(kv_type); }

// Quantize one KV row exactly the way kv_write_q does (per 32-value block).
void quantize_row(int kv_type, int D, const float* x, std::vector<unsigned char>& row) {
  row.assign(static_cast<size_t>(rowb_of(kv_type, D)), 0);
  for (int b = 0; b < nb_of(D); ++b) {
    const float* xb = x + b * 32;
    float amax = 0.f;
    for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(xb[i]));
    unsigned char* p = row.data() + b * cb_of(kv_type);
    if (kv_type == 1) {
      const float d = amax > 0.f ? amax / 127.f : 0.f;
      const float id = d > 0.f ? 1.f / d : 0.f;
      const unsigned short h = engine::fp16::float_to_half_bits(d);
      std::memcpy(p, &h, 2);
      for (int i = 0; i < 32; ++i) {
        int q = static_cast<int>(std::lround(xb[i] * id));
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        p[2 + i] = static_cast<unsigned char>(q & 0xFF);
      }
    } else {
      const float d = amax > 0.f ? amax / 7.f : 0.f;
      const float id = d > 0.f ? 1.f / d : 0.f;
      const unsigned short h = engine::fp16::float_to_half_bits(d);
      std::memcpy(p, &h, 2);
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

// Dequantize one KV row with the kernel's kv_get() convention (host mirror).
void dequant_row(int kv_type, int D, const unsigned char* row, float* out) {
  for (int i = 0; i < D; ++i) {
    const int b = i >> 5, e = i & 31;
    const unsigned char* p = row + b * cb_of(kv_type);
    unsigned short h;
    std::memcpy(&h, p, 2);
    const float d = engine::fp16::half_to_float(h);
    if (kv_type == 1) {
      out[i] = d * static_cast<float>(static_cast<signed char>(p[2 + e]));
    } else {
      const unsigned char byte = p[2 + (e & 15)];
      const int q = (e < 16) ? static_cast<int>(byte & 0xF) : static_cast<int>(byte >> 4);
      out[i] = d * static_cast<float>(q - 8);
    }
  }
}

double rel_l2(const std::vector<float>& got, const std::vector<float>& ref) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    num += static_cast<double>(got[i] - ref[i]) * (got[i] - ref[i]);
    den += static_cast<double>(ref[i]) * ref[i];
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

}  // namespace

int main() {
  try {
    cuda::init();
  } catch (const std::exception& e) {
    std::printf("test_kv_quant_heads: SKIPPED (no CUDA device: %s)\n", e.what());
    return 0;
  }
  const std::string src = kernels::kQuantCommon + kernels::kKvQuantCommon +
                          kernels::kAttnTiled + kernels::kAttnCombine + kernels::kAttnTiledPre +
                          kernels::kAttnTiledGqa;
  cuda::Module mod(cuda::compile_ptx(src, "kv_quant_heads"));
  void* k_tiled = mod.kernel("attn_tiled");
  void* k_combine = mod.kernel("attn_combine");
  void* k_pre = mod.kernel("attn_tiled_pre");
  void* k_gqa = mod.kernel("attn_tiled_gqa");

  const int dims[] = {32, 64, 96, 128, 160, 192, 224, 256};
  const int n_head = 4, n_kv = 2, n_tokens = 3, max_seq = 8, rep = 2;
  const int stride = 0;  // set per D below (D + 2)

  auto rnd = [](uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return (static_cast<float>((s >> 8) & 0xFFFFu) / 65535.f) * 2.f - 1.f;
  };

  for (int D : dims) {
    const int stride_d = D + 2;
    (void)stride;
    uint32_t seed = 12345u + static_cast<uint32_t>(D);
    std::vector<float> q(static_cast<size_t>(n_tokens) * n_head * D);
    for (auto& x : q) x = rnd(seed);
    const int nrows = n_kv * max_seq;
    std::vector<float> kf(static_cast<size_t>(nrows) * D), vf(static_cast<size_t>(nrows) * D);
    for (auto& x : kf) x = rnd(seed);
    for (auto& x : vf) x = rnd(seed);
    cuda::Buffer dq(q.size() * 4), dkf(kf.size() * 4), dvf(vf.size() * 4);
    dq.upload(q.data(), q.size() * 4);
    dkf.upload(kf.data(), kf.size() * 4);
    dvf.upload(vf.data(), vf.size() * 4);
    const size_t scratch_n = static_cast<size_t>(n_tokens) * n_head * 2 * stride_d;
    int pstart_host = 0;
    cuda::Buffer dpos(4);
    dpos.upload(&pstart_host, 4);

    for (int kv_type : {1, 2}) {
      std::vector<unsigned char> kqbuf(static_cast<size_t>(nrows) * rowb_of(kv_type, D));
      std::vector<unsigned char> vqbuf(kqbuf.size());
      std::vector<float> kf_deq(kf.size()), vf_deq(vf.size());
      for (int r = 0; r < nrows; ++r) {
        std::vector<unsigned char> row;
        quantize_row(kv_type, D, kf.data() + static_cast<size_t>(r) * D, row);
        std::memcpy(kqbuf.data() + static_cast<size_t>(r) * rowb_of(kv_type, D), row.data(),
                    row.size());
        dequant_row(kv_type, D, row.data(), kf_deq.data() + static_cast<size_t>(r) * D);
        quantize_row(kv_type, D, vf.data() + static_cast<size_t>(r) * D, row);
        std::memcpy(vqbuf.data() + static_cast<size_t>(r) * rowb_of(kv_type, D), row.data(),
                    row.size());
        dequant_row(kv_type, D, row.data(), vf_deq.data() + static_cast<size_t>(r) * D);
      }
      cuda::Buffer dkq(kqbuf.size()), dvq(vqbuf.size());
      dkq.upload(kqbuf.data(), kqbuf.size());
      dvq.upload(vqbuf.data(), vqbuf.size());
      cuda::Buffer dkf_deq(kf_deq.size() * 4), dvf_deq(vf_deq.size() * 4);
      dkf_deq.upload(kf_deq.data(), kf_deq.size() * 4);
      dvf_deq.upload(vf_deq.data(), vf_deq.size() * 4);

      // Run one kernel pair: reference (f32 inputs, kv_type=0) and quantized (bytes).
      auto run_pair = [&](void* kfn, bool gqa, int nsplit) -> double {
        cuda::Buffer out_ref(static_cast<size_t>(n_tokens) * n_head * D * 4);
        cuda::Buffer out_q(out_ref.size());
        cuda::Buffer scratch(scratch_n * 4);
        int nh = n_head, nkv = n_kv, dt = D, ms = max_seq, kt = 0, ns = nsplit,
            st = stride_d;
        void* args_ref[] = {&dq, &dkf_deq, &dvf_deq, &dkq, &dvq, &out_ref, &scratch,
                            &dpos, &nh, &nkv, &dt, &ms, &kt, &ns, &st};
        void* args_q[] = {&dq, &dkf_deq, &dvf_deq, &dkq, &dvq, &out_q, &scratch,
                          &dpos, &nh, &nkv, &dt, &ms, &kt, &ns, &st};
        if (gqa) {
          int rt = rep, wide = 0;
          void* gargs_ref[] = {&dq, &dkf_deq, &dvf_deq, &dkq, &dvq, &out_ref, &scratch,
                               &dpos, &nh, &nkv, &dt, &ms, &kt, &ns, &st, &rt, &wide};
          void* gargs_q[] = {&dq, &dkf_deq, &dvf_deq, &dkq, &dvq, &out_q, &scratch,
                             &dpos, &nh, &nkv, &dt, &ms, &kt, &ns, &st, &rt, &wide};
          cuda::launch(k_gqa, n_tokens, n_kv, nsplit, 32 * rep, 1, 1, 0, gargs_ref);
          cuda::launch(k_gqa, n_tokens, n_kv, nsplit, 32 * rep, 1, 1, 0, gargs_q);
        } else {
          cuda::launch(k_tiled, n_tokens, n_head, nsplit, 32, 1, 1, 0, args_ref);
          cuda::launch(k_tiled, n_tokens, n_head, nsplit, 32, 1, 1, 0, args_q);
        }
        if (nsplit > 1) {
          void* a_ref[] = {&scratch, &out_ref, &nh, &dt, &ns, &st};
          void* a_q[] = {&scratch, &out_q, &nh, &dt, &ns, &st};
          const int cb = D < 256 ? D : 256;
          cuda::launch(k_combine, n_tokens, n_head, 1, cb, 1, 1, 0, a_ref);
          cuda::launch(k_combine, n_tokens, n_head, 1, cb, 1, 1, 0, a_q);
        }
        cuda::sync();
        const size_t n = out_ref.size() / 4;
        std::vector<float> href(n), hq(n);
        out_ref.download(href.data(), n * 4);
        out_q.download(hq.data(), n * 4);
        return rel_l2(hq, href);
      };

      const std::string tag = "D=" + std::to_string(D) + " kv_type=" + std::to_string(kv_type);
      const double rd = run_pair(k_tiled, false, 1);
      check(rd < 1e-5, "attn_tiled decode " + tag, "rel_l2=" + std::to_string(rd));
      const double rs = run_pair(k_tiled, false, 2);
      check(rs < 1e-5, "attn_tiled split " + tag, "rel_l2=" + std::to_string(rs));
      const double rg = run_pair(k_gqa, true, 1);
      check(rg < 1e-5, "attn_tiled_gqa " + tag, "rel_l2=" + std::to_string(rg));

      // prefill kernel (independent block geometry: rpb warps per block)
      {
        const int rpb = 4;
        cuda::Buffer out_ref(static_cast<size_t>(n_tokens) * n_head * D * 4);
        cuda::Buffer out_q(out_ref.size());
        int nt = n_tokens, nh = n_head, nkv = n_kv, dt = D, ms = max_seq, kt = 0;
        void* pre_ref[] = {&dq, &dkf_deq, &dvf_deq, &dkq, &dvq, &out_ref, &dpos,
                           &nt, &nh, &nkv, &dt, &ms, &kt};
        void* pre_q[] = {&dq, &dkf_deq, &dvf_deq, &dkq, &dvq, &out_q, &dpos,
                         &nt, &nh, &nkv, &dt, &ms, &kt};
        cuda::launch(k_pre, (n_tokens + rpb - 1) / rpb, n_head, 1, 32 * rpb, 1, 1, 0,
                     pre_ref);
        cuda::launch(k_pre, (n_tokens + rpb - 1) / rpb, n_head, 1, 32 * rpb, 1, 1, 0,
                     pre_q);
        cuda::sync();
        const size_t n = out_ref.size() / 4;
        std::vector<float> href(n), hq(n);
        out_ref.download(href.data(), n * 4);
        out_q.download(hq.data(), n * 4);
        const double rp = rel_l2(hq, href);
        check(rp < 1e-5, "attn_tiled_pre " + tag, "rel_l2=" + std::to_string(rp));
      }
    }
  }

  if (g_fail != 0) {
    std::fprintf(stderr, "KV QUANT HEADS: FAILED (%d/%d checks)\n", g_fail, g_checks);
    return 1;
  }
  std::printf("KV QUANT HEADS: GREEN (%d checks: head_dim 32/64/96/128/160/192/224/256, "
              "Q8_0+Q4_0, decode/split/GQA/prefill)\n",
              g_checks);
  return 0;
}
