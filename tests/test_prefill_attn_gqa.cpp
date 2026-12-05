// Prefill GQA attention kernel: correctness for rep 1/2/4/8 and the 35B-shape speedup.
//
// 35B has n_head=16, n_kv=2 => rep=8, which the prefill GQA fast path did not cover
// (`rep <= 4`), so every full-attention layer fell back to attn_tiled_pre, which reads
// K/V once per (query row, query head).  attn_tiled_pre_gqa2x4 puts two 4-head warps of
// the same query row in one block: both walk the K/V stream in lockstep (each K/V row is
// fetched once per row) while the register pressure stays at the R=4 level.
//
// This test:
//  1. checks attn_tiled_pre_gqa (R=4 kernel, rep 1/2/4) against attn_tiled_pre on random
//     inputs: rel_l2 < 1e-6;
//  2. checks attn_tiled_pre_gqa2x4 (rep=8, head_dim 256) for several rows-per-block
//     values against attn_tiled_pre;
//  3. prints register usage and times the kernels at the 35B prefill shape
//     (M=4096, D=256, n_head=16, n_kv=2), requiring a clear speedup.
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

// attn_tiled_pre (non-GQA reference): blockDim = 32*rpb, grid = (rows/rpb, n_head).
std::vector<float> run_pre(void* fn, const std::vector<float>& q,
                           const std::vector<float>& k, const std::vector<float>& v,
                           int n_tokens, int n_head, int n_kv, int D, int max_seq,
                           int rep) {
  (void)rep;
  const size_t nq = q.size(), nk = k.size();
  cuda::Buffer dq(nq * 4), dk(nk * 4), dv(nk * 4),
      dout(static_cast<size_t>(n_tokens) * n_head * D * 4);
  dq.upload(q.data(), nq * 4);
  dk.upload(k.data(), nk * 4);
  dv.upload(v.data(), nk * 4);
  int pstart_host = 0;
  cuda::Buffer dpos(4);
  dpos.upload(&pstart_host, 4);
  void* pq = dq.data();
  void* pk = dk.data();
  void* pv = dv.data();
  void* pdummy = pk;
  void* po = dout.data();
  void* pp = dpos.data();
  int nt = n_tokens, nh = n_head, nkv = n_kv, d = D, ms = max_seq, kt = 0;
  void* args[] = {&pq, &pk, &pv, &pdummy, &pdummy, &po, &pp, &nt, &nh, &nkv, &d, &ms, &kt};
  const int rpb = 8;
  cuda::launch(fn, (n_tokens + rpb - 1) / rpb, n_head, 1, 32 * rpb, 1, 1, 0, args);
  cuda::sync();
  std::vector<float> out(static_cast<size_t>(n_tokens) * n_head * D);
  dout.download(out.data(), out.size() * 4);
  return out;
}

// attn_tiled_pre_gqa (R=4, rep 1..4): blockDim = 32*rpb, grid = (rows/rpb, n_kv).
std::vector<float> run_gqa(void* fn, const std::vector<float>& q,
                           const std::vector<float>& k, const std::vector<float>& v,
                           int n_tokens, int n_head, int n_kv, int D, int max_seq,
                           int rep) {
  const size_t nq = q.size(), nk = k.size();
  cuda::Buffer dq(nq * 4), dk(nk * 4), dv(nk * 4),
      dout(static_cast<size_t>(n_tokens) * n_head * D * 4);
  dq.upload(q.data(), nq * 4);
  dk.upload(k.data(), nk * 4);
  dv.upload(v.data(), nk * 4);
  int pstart_host = 0;
  cuda::Buffer dpos(4);
  dpos.upload(&pstart_host, 4);
  void* pq = dq.data();
  void* pk = dk.data();
  void* pv = dv.data();
  void* po = dout.data();
  void* pp = dpos.data();
  int nt = n_tokens, nh = n_head, nkv = n_kv, d = D, ms = max_seq, r = rep;
  void* args[] = {&pq, &pk, &pv, &po, &pp, &nt, &nh, &nkv, &d, &ms, &r};
  const int rpb = 8;
  cuda::launch(fn, (n_tokens + rpb - 1) / rpb, n_kv, 1, 32 * rpb, 1, 1, 0, args);
  cuda::sync();
  std::vector<float> out(static_cast<size_t>(n_tokens) * n_head * D);
  dout.download(out.data(), out.size() * 4);
  return out;
}

// attn_tiled_pre_gqa2x4 (rep=8): blockDim = 64*rpb (two 4-head warps per row).
std::vector<float> run_2x4(void* fn, const std::vector<float>& q,
                           const std::vector<float>& k, const std::vector<float>& v,
                           int n_tokens, int n_head, int n_kv, int D, int max_seq,
                           int rep, int rpb) {
  const size_t nq = q.size(), nk = k.size();
  cuda::Buffer dq(nq * 4), dk(nk * 4), dv(nk * 4),
      dout(static_cast<size_t>(n_tokens) * n_head * D * 4);
  dq.upload(q.data(), nq * 4);
  dk.upload(k.data(), nk * 4);
  dv.upload(v.data(), nk * 4);
  int pstart_host = 0;
  cuda::Buffer dpos(4);
  dpos.upload(&pstart_host, 4);
  void* pq = dq.data();
  void* pk = dk.data();
  void* pv = dv.data();
  void* po = dout.data();
  void* pp = dpos.data();
  int nt = n_tokens, nh = n_head, nkv = n_kv, d = D, ms = max_seq, r = rep;
  void* args[] = {&pq, &pk, &pv, &po, &pp, &nt, &nh, &nkv, &d, &ms, &r};
  cuda::launch(fn, (n_tokens + rpb - 1) / rpb, n_kv, 1, 64 * rpb, 1, 1, 0, args);
  cuda::sync();
  std::vector<float> out(static_cast<size_t>(n_tokens) * n_head * D);
  dout.download(out.data(), out.size() * 4);
  return out;
}

template <typename Fn>
double timeit(Fn&& fn, int iters) {
  fn();   // warm up (lazy module init + first-launch overhead)
  const auto t0 = std::chrono::steady_clock::now();
  for (int it = 0; it < iters; ++it) fn();
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
}

void print_kernel_attrs(cuda::Module& mod, const char* name) {
  HMODULE h = LoadLibraryA("nvcuda.dll");
  using AttrFn = int (*)(int*, int, void*);
  AttrFn attr = h ? reinterpret_cast<AttrFn>(GetProcAddress(h, "cuFuncGetAttribute"))
                  : nullptr;
  if (attr) {
    void* fn = mod.kernel(name);
    int regs = -1, local = -1;
    attr(&regs, 4 /*NUM_REGS*/, fn);
    attr(&local, 3 /*LOCAL_SIZE_BYTES*/, fn);
    std::printf("  kernel %-26s regs=%d local=%dB\n", name, regs, local);
  }
  if (h) FreeLibrary(h);
}

}  // namespace

int main() {
  try {
    cuda::init();
  } catch (const std::exception& e) {
    std::printf("test_prefill_attn_gqa: SKIPPED (no CUDA device: %s)\n", e.what());
    return 0;
  }
  const std::string src = kernels::kQuantCommon + kernels::kKvQuantCommon +
                          kernels::kAttnTiledPre + kernels::kAttnTiledPreGqa +
                          kernels::kAttnTiledPreGqa2x4;
  cuda::Module mod(cuda::compile_ptx(src, "prefill_attn_gqa"));
  void* k_pre = mod.kernel("attn_tiled_pre");
  void* k_gqa = mod.kernel("attn_tiled_pre_gqa");
  void* k_gqa2x4 = mod.kernel("attn_tiled_pre_gqa2x4");
  std::printf("== register usage ==\n");
  print_kernel_attrs(mod, "attn_tiled_pre");
  print_kernel_attrs(mod, "attn_tiled_pre_gqa");
  print_kernel_attrs(mod, "attn_tiled_pre_gqa2x4");

  const int D = 256, n_kv = 2, max_seq = 64, n_tokens = 19;
  uint32_t seed = 0xC0FFEEu;
  for (int rep : {1, 2, 4}) {
    const int n_head = n_kv * rep;
    std::vector<float> q(static_cast<size_t>(n_tokens) * n_head * D);
    std::vector<float> k(static_cast<size_t>(n_kv) * max_seq * D);
    std::vector<float> v(k.size());
    fill_random(q, seed);
    fill_random(k, seed);
    fill_random(v, seed);
    const std::vector<float> ref =
        run_pre(k_pre, q, k, v, n_tokens, n_head, n_kv, D, max_seq, rep);
    const std::vector<float> got =
        run_gqa(k_gqa, q, k, v, n_tokens, n_head, n_kv, D, max_seq, rep);
    const double rel = rel_l2(got, ref);
    const bool exact = std::memcmp(got.data(), ref.data(), got.size() * 4) == 0;
    check(rel < 1e-6, "prefill GQA rep=" + std::to_string(rep) + " matches attn_tiled_pre",
          "rel_l2=" + std::to_string(rel) + (exact ? " (bit-exact)" : ""));
  }
  // rep=8 (35B): two 4-head warps per row; all supported rows-per-block values.
  {
    const int rep = 8, n_head = n_kv * rep;
    std::vector<float> q(static_cast<size_t>(n_tokens) * n_head * D);
    std::vector<float> k(static_cast<size_t>(n_kv) * max_seq * D);
    std::vector<float> v(k.size());
    fill_random(q, seed);
    fill_random(k, seed);
    fill_random(v, seed);
    const std::vector<float> ref =
        run_pre(k_pre, q, k, v, n_tokens, n_head, n_kv, D, max_seq, rep);
    for (int rpb : {2, 4, 8}) {
      const std::vector<float> got =
          run_2x4(k_gqa2x4, q, k, v, n_tokens, n_head, n_kv, D, max_seq, rep, rpb);
      const double rel = rel_l2(got, ref);
      const bool exact = std::memcmp(got.data(), ref.data(), got.size() * 4) == 0;
      check(rel < 1e-6,
            "prefill GQA 2x4 rep=8 rpb=" + std::to_string(rpb) +
                " matches attn_tiled_pre",
            "rel_l2=" + std::to_string(rel) + (exact ? " (bit-exact)" : ""));
    }
  }

  // ---- 35B prefill shape: M=4096, n_head=16, n_kv=2 (rep=8), D=256, f32 KV ----
  std::printf("== 35B-shape kernel timing (M=4096, D=256, n_head=16, n_kv=2) ==\n");
  {
    const int M = 4096, nh = 16, nkv = 2, d = 256, ms = 4096, rep = 8, iters = 2;
    std::vector<float> q(static_cast<size_t>(M) * nh * d);
    std::vector<float> k(static_cast<size_t>(nkv) * ms * d);
    std::vector<float> v(k.size());
    fill_random(q, seed);
    fill_random(k, seed);
    fill_random(v, seed);
    const double old_ms = timeit(
        [&] { run_pre(k_pre, q, k, v, M, nh, nkv, d, ms, rep); }, iters);
    const double gqa4_ms = timeit(
        [&] { run_gqa(k_gqa, q, k, v, M, nkv * 4, nkv, d, ms, 4); }, iters);
    std::printf("  attn_tiled_pre (per head)   : %8.2f ms\n", old_ms);
    std::printf("  attn_tiled_pre_gqa (rep<=4) : %8.2f ms  (M=4096, 8 heads: 9B-shape)\n",
                gqa4_ms);
    for (int rpb : {2, 4, 8}) {
      const double t = timeit(
          [&] { run_2x4(k_gqa2x4, q, k, v, M, nh, nkv, d, ms, rep, rpb); }, iters);
      std::printf("  attn_tiled_pre_gqa2x4 rpb=%d: %8.2f ms  (%.2fx vs pre)\n", rpb, t,
                  old_ms / t);
    }
    const double best = timeit(
        [&] { run_2x4(k_gqa2x4, q, k, v, M, nh, nkv, d, ms, rep, 4); }, iters);
    check(best < 150.0, "rep=8 prefill attention kernel <= 150 ms at M=4096",
          std::to_string(best) + " ms");
    check(best < old_ms * 0.5,
          "rep=8 GQA kernel at least 2x faster than attn_tiled_pre",
          "speedup=" + std::to_string(old_ms / best));
  }

  if (g_fail != 0) {
    std::fprintf(stderr, "PREFILL ATTN GQA: FAILED (%d/%d checks)\n", g_fail, g_checks);
    return 1;
  }
  std::printf("PREFILL ATTN GQA: GREEN (%d checks)\n", g_checks);
  return 0;
}
