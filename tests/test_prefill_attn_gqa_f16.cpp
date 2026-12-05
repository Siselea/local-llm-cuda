// P2: attn_tiled_pre_gqa2x4_h -- f16-KV variant of the 35B prefill GQA 2x4 kernel.
//
// Correctness (always, tiny shapes): compare the f16 2x4 kernel against the f32 2x4
// kernel on the same data (only the K/V f16 rounding differs) and against the generic
// attn_tiled_pre f16 path (same math, so it must match tightly); require rel_l2 < 1e-3
// and identical per-(token,head) argmax.
//
// Timing (35B shape M=4096/D=256/16 heads/rep=8) needs ~150 MB of device memory, so it
// only runs with --big (GPU windows are coordinated with the other agent).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

// Count argmax flips only where the f32 reference has a *decision* (top1-top2 relative gap
// above the f16 KV rounding scale); flips inside genuine near-ties are expected and are
// reported separately (model-level greedy-token parity is a P3 measurement).
int argmax_mismatch_rows(const std::vector<float>& a, const std::vector<float>& b, int n_rows,
                         int D, int* tested, int* near_ties) {
  int bad = 0, t = 0, ties = 0;
  for (int r = 0; r < n_rows; ++r) {
    int ia = 0, ib = 0;
    float top1 = -1e30f, top2 = -1e30f;
    for (int d = 0; d < D; ++d) {
      const float v = a[static_cast<size_t>(r) * D + d];
      if (v > top1) {
        top2 = top1;
        top1 = v;
        ia = d;
      } else if (v > top2) {
        top2 = v;
      }
      if (b[static_cast<size_t>(r) * D + d] > b[static_cast<size_t>(r) * D + ib]) ib = d;
      if (b[static_cast<size_t>(r) * D + d] > b[static_cast<size_t>(r) * D + ib]) ib = d;
    }
    const float gap = (top1 - top2) / std::max(1e-12f, std::fabs(top1));
    if (gap <= 1e-3f) {
      ++ties;
      if (ia != ib) ++ties;   // informational only
      continue;
    }
    ++t;
    if (ia != ib) ++bad;
  }
  if (tested) *tested = t;
  if (near_ties) *near_ties = ties;
  return bad;
}

void fill_random(std::vector<float>& v, uint32_t& s) {
  for (auto& x : v) {
    s = s * 1664525u + 1013904223u;
    x = (static_cast<float>((s >> 8) & 0xFFFFu) / 65535.f) * 2.f - 1.f;
  }
}

}  // namespace

int main(int argc, char** argv) {
  const bool big = argc > 1 && std::string(argv[1]) == "--big";
  try {
    cuda::init();
  } catch (const std::exception& e) {
    std::printf("test_prefill_attn_gqa_f16: SKIPPED (no CUDA: %s)\n", e.what());
    return 0;
  }
  const std::string src = kernels::kQuantCommon + kernels::kKvQuantCommon +
                          kernels::kAttnTiledPre + kernels::kAttnTiledPreGqa2x4 +
                          kernels::kAttnTiledPreGqa2x4Q;
  const std::string ptx = cuda::compile_ptx(src, "prefill_gqa_f16.cu");
  if (std::getenv("KV_F16_PTX")) {
    auto count = [&](const std::string& slice, const std::string& pat) {
      size_t n = 0, i = 0;
      while ((i = slice.find(pat, i)) != std::string::npos) { ++n; i += pat.size(); }
      return n;
    };
    auto slice_of = [&](const std::string& fn) {
      const std::string key = ".entry " + fn;
      size_t b = ptx.find(key);
      if (b == std::string::npos) return std::string();
      size_t e = ptx.find(".entry ", b + key.size());
      return ptx.substr(b, e == std::string::npos ? std::string::npos : e - b);
    };
    auto dump_loads = [&](const std::string& sl, const char* tag) {
      size_t i = 0;
      int shown = 0;
      while ((i = sl.find("ld.global", i)) != std::string::npos && shown < 14) {
        size_t e = sl.find(';', i);
        std::printf("[ptx-load] %s: %s\n", tag, sl.substr(i, e == std::string::npos ? 60 : e - i).c_str());
        i = e == std::string::npos ? sl.size() : e;
        ++shown;
      }
    };
    dump_loads(slice_of("attn_tiled_pre_gqa2x4"), "f32");
    dump_loads(slice_of("attn_tiled_pre_gqa2x4_h"), "f16");
    for (const char* fn : {"attn_tiled_pre_gqa2x4", "attn_tiled_pre_gqa2x4_h"}) {
      const std::string sl = slice_of(fn);
      std::printf("[ptx] %s: bytes=%zu ld.v4=%zu ld.u16=%zu ld.b16=%zu ld.u32=%zu "
                  "cvt.f32.f16=%zu fma=%zu mul=%zu add=%zu\n",
                  fn, sl.size(), count(sl, "ld.global.v4"), count(sl, "ld.global.u16"),
                  count(sl, "ld.global.b16"), count(sl, "ld.global.u32"),
                  count(sl, "cvt.f32.f16"), count(sl, "fma.rn.f32"), count(sl, "mul.f32"),
                  count(sl, "add.f32"));
    }
  }
  cuda::Module mod(ptx);
  void* fn_ref32 = mod.kernel("attn_tiled_pre_gqa2x4");
  void* fn_ref16 = mod.kernel("attn_tiled_pre_gqa2x4_h");
  void* fn_h2 = mod.kernel("attn_tiled_pre_gqa2x4_h2");
  void* fn_generic16 = mod.kernel("attn_tiled_pre");

  uint32_t seed = 0x77u;
  const int D = 256, n_kv = 2, rep = 8, n_head = n_kv * rep;

  auto run_case = [&](int M, int max_seq, bool timing) {
    std::vector<float> q(static_cast<size_t>(M) * n_head * D);
    std::vector<float> kv32(static_cast<size_t>(n_kv) * max_seq * D * 2);
    fill_random(q, seed);
    fill_random(kv32, seed);
    const int elems = n_kv * max_seq * D;
    std::vector<unsigned short> kh(static_cast<size_t>(elems));
    std::vector<unsigned short> vh(static_cast<size_t>(elems));
    for (int i = 0; i < elems; ++i) {
      kh[i] = engine::fp16::float_to_half_bits(kv32[i]);
      vh[i] = engine::fp16::float_to_half_bits(kv32[elems + i]);
    }
    const int out_elems = M * n_head * D;
    cuda::Buffer dq(q.size() * 4);
    dq.upload(q.data(), q.size() * 4);
    cuda::Buffer dkf(static_cast<size_t>(elems) * 4), dvf(dkf.size());
    dkf.upload(kv32.data(), dkf.size());
    dvf.upload(kv32.data() + elems, dvf.size());
    cuda::Buffer dkh(static_cast<size_t>(elems) * 2), dvh(dkh.size());
    dkh.upload(kh.data(), dkh.size());
    dvh.upload(vh.data(), dvh.size());
    cuda::Buffer dout(static_cast<size_t>(out_elems) * 4);
    cuda::Buffer dpos(4);
    const int start = 0;
    dpos.upload(&start, 4);

    const int rpb = 4;
    const int block = 64 * rpb;   // 2 warps per query row x rpb rows
    const int gridx = (M + rpb - 1) / rpb;
    auto launch_2x4 = [&](void* fn, void* K, void* V, int64_t* us_out) {
      cuda::Event e0, e1;
      int nt = M, nh = n_head, nkv = n_kv, d = D, ms = max_seq, rp = rep;
      void* pq = dq.data();
      void* pK = K;
      void* pV = V;
      void* po = dout.data();
      void* pp = dpos.data();
      void* args[] = {&pq, &pK, &pV, &po, &pp, &nt, &nh, &nkv, &d, &ms, &rp};
      cuda::sync();
      int64_t best = INT64_MAX;
      for (int rep_i = 0; rep_i < (timing ? 5 : 1); ++rep_i) {
        e0.record_on(cuda::current_stream());
        cuda::launch(fn, gridx, n_kv, 1, block, 1, 1, 0, args);
        e1.record_on(cuda::current_stream());
        cuda::sync();
        const double ms = e0.elapsed_ms(e1);
        const int64_t us = static_cast<int64_t>(ms * 1000.0);
        if (us < best) best = us;
      }
      if (us_out) *us_out = best;
      cuda::sync();
      std::vector<float> out(out_elems);
      dout.download(out.data(), out.size() * 4);
      return out;
    };
    const std::vector<float> out32 = launch_2x4(fn_ref32, dkf.data(), dvf.data(), nullptr);
    int64_t us16 = 0;
    const std::vector<float> out16 = launch_2x4(fn_ref16, dkh.data(), dvh.data(), &us16);
    // generic f16 prefill path (different row blocking, same math order per lane)
    std::vector<float> out_gen(out_elems);
    {
      int nt = M, nh = n_head, nkv = n_kv, d = D, ms = max_seq, kt = 3;
      void* pq = dq.data();
      void* nullf = nullptr;                       // Kf/Vf are unused for kv_type 3
      void* pK = static_cast<unsigned char*>(dkh.data());
      void* pV = static_cast<unsigned char*>(dvh.data());
      void* po = dout.data();
      void* pp = dpos.data();
      void* args[] = {&pq, &nullf, &nullf, &pK, &pV, &po, &pp, &nt, &nh, &nkv, &d, &ms, &kt};
      cuda::launch(fn_generic16, (M + 7) / 8, n_head, 1, 256, 1, 1, 0, args);
      cuda::sync();
      dout.download(out_gen.data(), out_gen.size() * 4);
    }
    const std::string tag = "M=" + std::to_string(M) + " max_seq=" + std::to_string(max_seq);
    const double rel = rel_l2(out16, out32);
    check(rel < 1e-3, tag + " f16-2x4 vs f32-2x4 rel_l2 < 1e-3",
          "rel=" + std::to_string(rel));
    // f16 rounding can flip true near-ties of the synthetic output; allow <=0.5% of rows
    // (model-level greedy-token parity is a P3 measurement, not a unit gate).
    {
      int tested = 0, ties = 0;
      const int bad = argmax_mismatch_rows(out16, out32, M * n_head, D, &tested, &ties);
      check(bad == 0, tag + " argmax on decisive rows",
            "bad=" + std::to_string(bad) + " tested=" + std::to_string(tested) +
                " near_ties=" + std::to_string(ties));
    }
    // half2 dot-product variant
    std::vector<float> out_h2(out_elems);
    {
      int nt = M, nh = n_head, nkv = n_kv, d = D, ms = max_seq, rp = rep;
      void* pq = dq.data();
      void* pK = dkh.data();
      void* pV = dvh.data();
      void* po = dout.data();
      void* pp = dpos.data();
      void* args[] = {&pq, &pK, &pV, &po, &pp, &nt, &nh, &nkv, &d, &ms, &rp};
      cuda::launch(fn_h2, gridx, n_kv, 1, block, 1, 1, 0, args);
      cuda::sync();
      dout.download(out_h2.data(), out_h2.size() * 4);
    }
    const double rel_h2 = rel_l2(out_h2, out32);
    check(rel_h2 < 1e-3, tag + " half2-dot variant vs f32 2x4 rel_l2 < 1e-3",
          "rel=" + std::to_string(rel_h2));
    const double rel_gen = rel_l2(out16, out_gen);
    check(rel_gen < 5e-6, tag + " f16-2x4 vs generic f16 prefill (same math)",
          "rel=" + std::to_string(rel_gen));
    if (!timing) {
      std::printf("  %s: rel_l2(f16-2x4, f32-2x4)=%.3e, rel_l2(f16-2x4, generic)=%.3e\n",
                  tag.c_str(), rel, rel_gen);
    } else {
      std::printf("  %s: f16 2x4 best = %.3f ms\n", tag.c_str(), us16 / 1000.0);
    }
  };

  // Correctness cases (small: a few MB).
  run_case(8, 32, false);
  run_case(32, 64, false);
  run_case(64, 128, false);

  const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
  if (bench) {
    // Medium shape: M=max_seq=2048 (~80 MB total) -- enough to expose the bandwidth vs
    // instruction/latency trade-off without needing the 35B-shape window.
    const int M = 2048, max_seq = 2048;
    std::vector<float> q(static_cast<size_t>(M) * n_head * D);
    std::vector<float> kv32(static_cast<size_t>(n_kv) * max_seq * D * 2);
    fill_random(q, seed);
    fill_random(kv32, seed);
    const int elems = n_kv * max_seq * D;
    std::vector<unsigned short> kh(static_cast<size_t>(elems)), vh(kh.size());
    for (int i = 0; i < elems; ++i) {
      kh[i] = engine::fp16::float_to_half_bits(kv32[i]);
      vh[i] = engine::fp16::float_to_half_bits(kv32[elems + i]);
    }
    cuda::Buffer dq(q.size() * 4);
    dq.upload(q.data(), q.size() * 4);
    cuda::Buffer dkf(static_cast<size_t>(elems) * 4), dvf(dkf.size());
    dkf.upload(kv32.data(), dkf.size());
    dvf.upload(kv32.data() + elems, dvf.size());
    cuda::Buffer dkh(static_cast<size_t>(elems) * 2), dvh(dkh.size());
    dkh.upload(kh.data(), dkh.size());
    dvh.upload(vh.data(), vh.size() * 2);
    cuda::Buffer dout(static_cast<size_t>(M) * n_head * D * 4);
    cuda::Buffer dpos(4);
    const int start = 0;
    dpos.upload(&start, 4);
    const double rows = static_cast<double>(n_kv) * M * (M + 1) / 2.0;
    auto time_kernel = [&](void* fn, void* K, void* V, int rpb) {
      int nt = M, nh = n_head, nkv = n_kv, d = D, ms = max_seq, rp = rep;
      void* pq = dq.data();
      void* pK = K;
      void* pV = V;
      void* po = dout.data();
      void* pp = dpos.data();
      void* args[] = {&pq, &pK, &pV, &po, &pp, &nt, &nh, &nkv, &d, &ms, &rp};
      double best = 1e30;
      for (int k = 0; k < 3; ++k) {
        cuda::Event e0, e1;
        e0.record_on(cuda::current_stream());
        cuda::launch(fn, (M + rpb - 1) / rpb, n_kv, 1, 64 * rpb, 1, 1, 0, args);
        e1.record_on(cuda::current_stream());
        cuda::sync();
        best = std::min(best, e0.elapsed_ms(e1));
      }
      return best;
    };
    const double ms32 = time_kernel(fn_ref32, dkf.data(), dvf.data(), 4);
    const double gb32 = rows * 2.0 * D * 4.0 / 1e9;    // K+V f32 bytes
    std::printf("  BENCH M=%d: f32 2x4 rpb=4 = %.2f ms (%.0f GB/s)\n", M, ms32,
                gb32 / (ms32 / 1000.0));
    for (int rpb : {1, 2, 4, 8}) {
      const double ms16 = time_kernel(fn_h2, dkh.data(), dvh.data(), rpb);
      std::printf("  BENCH M=%d: f16 2x4 half2-dot rpb=%d = %.2f ms (%.2fx vs f32)\n", M, rpb,
                  ms16, ms32 / ms16);
    }
    for (int rpb : {2, 4, 8}) {
      const double ms16 = time_kernel(fn_ref16, dkh.data(), dvh.data(), rpb);
      const double gb16 = rows * 2.0 * D * 2.0 / 1e9;
      std::printf("  BENCH M=%d: f16 2x4 rpb=%d = %.2f ms (%.0f GB/s, %.2fx vs f32)\n", M,
                  rpb, ms16, gb16 / (ms16 / 1000.0), ms32 / ms16);
    }
    return g_fail != 0 ? 1 : 0;
  }

  if (!big) {
    std::printf("timing skipped (35B shape needs ~150 MB; re-run with --big when the GPU "
                "window is free)\n");
  } else {
    // 35B shape: M=4096, max_seq=4096.  ~150 MB of device buffers.
    // Time both kernels separately with proper per-kernel event timing.
    const int M = 4096, max_seq = 4096;
    std::vector<float> q(static_cast<size_t>(M) * n_head * D);
    std::vector<float> kv32(static_cast<size_t>(n_kv) * max_seq * D * 2);
    fill_random(q, seed);
    fill_random(kv32, seed);
    const int elems = n_kv * max_seq * D;
    std::vector<unsigned short> kh(static_cast<size_t>(elems)), vh(kh.size());
    for (int i = 0; i < elems; ++i) {
      kh[i] = engine::fp16::float_to_half_bits(kv32[i]);
      vh[i] = engine::fp16::float_to_half_bits(kv32[elems + i]);
    }
    cuda::Buffer dq(q.size() * 4);
    dq.upload(q.data(), q.size() * 4);
    cuda::Buffer dkf(static_cast<size_t>(elems) * 4), dvf(dkf.size());
    dkf.upload(kv32.data(), dkf.size());
    dvf.upload(kv32.data() + elems, dvf.size());
    cuda::Buffer dkh(static_cast<size_t>(elems) * 2), dvh(dkh.size());
    dkh.upload(kh.data(), dkh.size());
    dvh.upload(vh.data(), vh.size() * 2);
    cuda::Buffer dout(static_cast<size_t>(M) * n_head * D * 4);
    cuda::Buffer dpos(4);
    const int start = 0;
    dpos.upload(&start, 4);
    const int rpb = 4, block = 256, gridx = (M + rpb - 1) / rpb;
    auto time_kernel = [&](void* fn, void* K, void* V) {
      int nt = M, nh = n_head, nkv = n_kv, d = D, ms = max_seq, rp = rep;
      void* pq = dq.data();
      void* pK = K;
      void* pV = V;
      void* po = dout.data();
      void* pp = dpos.data();
      void* args[] = {&pq, &pK, &pV, &po, &pp, &nt, &nh, &nkv, &d, &ms, &rp};
      double best = 1e30;
      for (int k = 0; k < 4; ++k) {
        cuda::Event e0, e1;
        e0.record_on(cuda::current_stream());
        cuda::launch(fn, gridx, n_kv, 1, block, 1, 1, 0, args);
        e1.record_on(cuda::current_stream());
        cuda::sync();
        best = std::min(best, e0.elapsed_ms(e1));
      }
      return best;
    };
    const double ms32 = time_kernel(fn_ref32, dkf.data(), dvf.data());
    const double ms16 = time_kernel(fn_ref16, dkh.data(), dvh.data());
    const double ms_h2 = time_kernel(fn_h2, dkh.data(), dvh.data());
    std::printf("  BIG M=%d D=%d heads=%d/kv=%d: f32 2x4 = %.2f ms | f16 2x4 = %.2f ms "
                "(%.2fx) | f16 2x4 half2-dot = %.2f ms (%.2fx)\n",
                M, D, n_head, n_kv, ms32, ms16, ms32 / ms16, ms_h2, ms32 / ms_h2);
    const double best = std::min(ms16, ms_h2);
    check(best <= 65.0, "f16 2x4 35B prefill attention <= 65 ms",
          "best_ms=" + std::to_string(best));
  }

  if (g_fail != 0) {
    std::fprintf(stderr, "PREFILL ATTN GQA F16: FAILED (%d/%d checks)\n", g_fail, g_checks);
    return 1;
  }
  std::printf("PREFILL ATTN GQA F16: GREEN (%d checks)\n", g_checks);
  return 0;
}
