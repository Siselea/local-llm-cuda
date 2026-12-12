// engine/tests/test_q4km_kernels.cpp
// ============================================================================
// t4 unit tests + benchmarks for the optimized Q4_K_M kernels:
//   1. sync check  -- src/q4km_kernels.cu mirror == q4km_kernels.h NVRTC strings
//   2. GEMV parity -- q4km_gemv_decode vs CPU f64 reference (rel_l2 < 1e-5)
//                     and vs the engine baseline gemv_q4k on GPU (rel_l2 < 1e-5)
//   3. GEMM parity -- q4km_gemm_prefill vs CPU f64 reference over identically
//                     f16-rounded inputs (rel_l2 < 1e-4)
//   4. benchmarks  -- GEMV (2048,4096) vs baseline gemv_q4k; GEMM TFLOP/s
//
// Build (from engine/):  bash build.sh tests/test_q4km_kernels.cpp
// Run:  ./build/test_q4km_kernels.exe   (needs the RTX 3060 + NVRTC runtime)
// ============================================================================
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "engine/cuda.h"
#include "engine/fp16.h"
#include "engine/kernels.h"
#include "engine/q4km_kernels.h"

namespace {

int g_checks = 0, g_failures = 0;

void report(bool ok, const std::string& what, double metric, double thr) {
  ++g_checks;
  if (!ok) ++g_failures;
  std::printf("[%s] %-56s", ok ? "PASS" : "FAIL", what.c_str());
  if (metric >= 0) std::printf("  rel = %.3e (thr %.0e)", metric, thr);
  std::printf("\n");
  std::fflush(stdout);
}

struct Rng {
  uint64_t s = 0x9E3779B97F4A7C15ULL;
  uint32_t next() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return (uint32_t)(s >> 33); }
  float unif() { return (float)(next() >> 8) * (1.0f / 16777216.0f); }
};

// ---- Q4_K synthetic superblock generation (ggml scale packing) ----
// mode 0: realistic (small positive d, negative dmin, uniform 0..63 scales)
// mode 1: edge   (finite half bits with extreme exponents, scales in {0,1,62,63})
void make_block(unsigned char* p, Rng& rng, int mode) {
  uint16_t db, dminb;
  if (mode == 0) {
    db    = engine::fp16::float_to_half_bits(0.002f + rng.unif() * 0.05f);
    dminb = engine::fp16::float_to_half_bits(-0.05f * rng.unif());
  } else {
    // finite halves with SMALL exponents (0..3): arbitrary sign/mantissa, but
    // |d|*63*15 + |dmin|*63*15 stays inside f16 range -- the GEMM rounds
    // dequantized weights to f16 (like the engine's dequant_q4k_f16 path), and
    // real GGUF Q4_K data satisfies this bound by construction.
    auto rnd_half = [&]() {
      uint32_t s = rng.next() & 1u, e = rng.next() % 4u, m = rng.next() & 0x3FFu;
      return (uint16_t)((s << 15) | (e << 10) | m);
    };
    db = rnd_half(); dminb = rnd_half();
  }
  p[0] = (unsigned char)(db & 0xFF); p[1] = (unsigned char)(db >> 8);
  p[2] = (unsigned char)(dminb & 0xFF); p[3] = (unsigned char)(dminb >> 8);
  uint8_t sc[8], mn[8];
  static const int edge[4] = { 0, 1, 62, 63 };
  for (int j = 0; j < 8; ++j) {
    sc[j] = mode == 0 ? (uint8_t)(rng.next() % 64) : (uint8_t)edge[rng.next() & 3];
    mn[j] = mode == 0 ? (uint8_t)(rng.next() % 64) : (uint8_t)edge[rng.next() & 3];
  }
  // ggml 6-bit packing: q[0..3]=sc low6 | sc[4..7] high2<<6, q[4..7]=mn likewise,
  // q[8..11]=(sc high4)|(mn high4<<4) -- round-trips through q4k_scale_min.
  for (int j = 0; j < 4; ++j) {
    p[4 + j]     = (unsigned char)(sc[j] | ((sc[j + 4] >> 6) & 0x3) << 6);
    p[4 + 4 + j] = (unsigned char)(mn[j] | ((mn[j + 4] >> 6) & 0x3) << 6);
    p[4 + 8 + j] = (unsigned char)((sc[j + 4] & 0xF) | ((mn[j + 4] & 0xF) << 4));
  }
  for (int i = 0; i < 128; ++i) p[16 + i] = (unsigned char)rng.next();
}

std::vector<unsigned char> make_blocks(int n_out, int sb, Rng& rng, int mode) {
  std::vector<unsigned char> W((size_t)n_out * sb * 144);
  for (int n = 0; n < n_out; ++n)
    for (int b = 0; b < sb; ++b)
      make_block(W.data() + ((size_t)n * sb + b) * 144, rng, mode);
  return W;
}

// f32 dequant of element e (0..255) of a superblock, mirroring kernel arithmetic
float deq_f32(const unsigned char* p, int e) {
  float d    = engine::fp16::half_to_float((uint16_t)(p[0] | (p[1] << 8)));
  float dmin = engine::fp16::half_to_float((uint16_t)(p[2] | (p[3] << 8)));
  const int g = e >> 6, m = e & 31;
  const uint8_t byte = p[16 + g * 32 + m];
  const bool high = (e >> 5) & 1;
  const int nib = high ? (byte >> 4) : (byte & 0xF);
  const int j = g * 2 + (high ? 1 : 0);
  const unsigned char* q = p + 4;
  int s, b;
  if (j < 4) { s = q[j] & 63; b = q[j + 4] & 63; }
  else { s = (q[j + 4] & 0xF) | ((q[j - 4] >> 2) & 0x30); b = (q[j + 4] >> 4) | ((q[j] >> 2) & 0x30); }
  return d * (float)s * (float)nib - dmin * (float)b;
}

double rel_l2(const float* a, const float* b, size_t n) {
  double num = 0, den = 0;
  for (size_t i = 0; i < n; ++i) {
    double d = (double)a[i] - (double)b[i];
    num += d * d; den += (double)b[i] * (double)b[i];
  }
  return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

// ---- source sync check ----
std::string extract_body(const std::string& s, const char* name) {
  const std::string b = std::string("// === ") + name + " begin ===";
  const std::string e = std::string("// === ") + name + " end ===";
  size_t i = s.find(b); if (i == std::string::npos) return "";
  i += b.size();
  size_t j = s.find(e, i); if (j == std::string::npos) return "";
  return s.substr(i, j - i);
}
std::string normalize(const std::string& s) {
  std::string out; std::istringstream iss(s); std::string line;
  while (std::getline(iss, line)) {
    while (!line.empty() && (line.back() == ' ' || line.back() == '\t' || line.back() == '\r')) line.pop_back();
    out += line; out += '\n';
  }
  return out;
}
bool read_file(const char* path, std::string& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::ostringstream ss; ss << f.rdbuf(); out = ss.str();
  return true;
}

// ---- GPU case runners ----
struct GemvResult { std::vector<float> y; double us; };

GemvResult run_gemv(void* fn, const std::vector<unsigned char>& W, const std::vector<float>& x,
                    int n_in, int n_out, int iters, size_t shared) {
  const q4km::GemvCfg cfg = q4km::gemv_decode_cfg(n_in, n_out);
  cuda::Buffer wb(W.size());   wb.upload(W.data(), W.size());
  cuda::Buffer xb(x.size() * sizeof(float)); xb.upload(x.data(), x.size() * sizeof(float));
  cuda::Buffer yb((size_t)n_out * sizeof(float));
  const unsigned char* wp = (const unsigned char*)wb.data();
  const float* xp = (const float*)xb.data();
  float* yp = (float*)yb.data();
  void* args[] = { &wp, &xp, &yp, (void*)&n_in, (void*)&n_out };
  const int gx = cfg.grid_x, bx = cfg.block;
  for (int i = 0; i < 5; ++i) cuda::launch(fn, gx, 1, 1, bx, 1, 1, shared, args);
  cuda::sync();
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) cuda::launch(fn, gx, 1, 1, bx, 1, 1, shared, args);
  cuda::sync();
  const auto t1 = std::chrono::steady_clock::now();
  std::vector<float> y(n_out);
  yb.download(y.data(), y.size() * sizeof(float));
  return { y, std::chrono::duration<double, std::micro>(t1 - t0).count() / iters };
}

void run_gemv_case(void* fn_mine, void* fn_base, const std::vector<unsigned char>& W,
                   const std::vector<float>& x, int n_in, int n_out, const char* tag) {
  // CPU f64 reference (f32 dequant exactly like the kernel, f64 accumulation)
  std::vector<float> y_ref(n_out, 0.0f);
  const int sb = n_in >> 8;
  for (int n = 0; n < n_out; ++n) {
    const unsigned char* wr = W.data() + (size_t)n * sb * 144;
    double acc = 0;
    for (int b = 0; b < sb; ++b)
      for (int e = 0; e < 256; ++e) {
        const int k = b * 256 + e;
        acc += (double)deq_f32(wr + (size_t)b * 144, e) * (double)x[k];
      }
    y_ref[n] = (float)acc;
  }
  const q4km::GemvCfg cfg = q4km::gemv_decode_cfg(n_in, n_out);
  GemvResult mine = run_gemv(fn_mine, W, x, n_in, n_out, 20, cfg.shared);
  double r_cpu = rel_l2(mine.y.data(), y_ref.data(), n_out);
  report(r_cpu < 1e-5, std::string("gemv ") + tag + " vs CPU f64 ref", r_cpu, 1e-5);
  if (fn_base) {
    // baseline uses no dynamic smem -> pass 0
    GemvResult base = run_gemv(fn_base, W, x, n_in, n_out, 5, 0);
    double r_base = rel_l2(mine.y.data(), base.y.data(), n_out);
    report(r_base < 1e-5, std::string("gemv ") + tag + " vs baseline gemv_q4k", r_base, 1e-5);
  }
}

void run_gemm_case(void* fn, const std::vector<unsigned char>& W, const std::vector<float>& A,
                   int M, int N, int K, const char* tag) {
  // CPU reference: inputs rounded to f16 exactly like the kernel, f64 accumulation
  std::vector<double> C_ref((size_t)M * N, 0.0);
  const int sb = K >> 8;
  std::vector<float> Af((size_t)M * K), Wf((size_t)N * K);
  for (int m = 0; m < M; ++m)
    for (int k = 0; k < K; ++k)
      Af[(size_t)m * K + k] = engine::fp16::half_to_float(
          engine::fp16::float_to_half_bits(A[(size_t)m * K + k]));
  for (int n = 0; n < N; ++n) {
    const unsigned char* wr = W.data() + (size_t)n * sb * 144;
    for (int b = 0; b < sb; ++b)
      for (int e = 0; e < 256; ++e) {
        const int k = b * 256 + e;
        Wf[(size_t)n * K + k] = engine::fp16::half_to_float(
            engine::fp16::float_to_half_bits(deq_f32(wr + (size_t)b * 144, e)));
      }
  }
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      double acc = 0;
      for (int k = 0; k < K; ++k)
        acc += (double)Af[(size_t)m * K + k] * (double)Wf[(size_t)n * K + k];
      C_ref[(size_t)m * N + n] = acc;
    }
  const q4km::GemmCfg cfg = q4km::gemm_prefill_cfg(M, N);
  cuda::Buffer wb(W.size());   wb.upload(W.data(), W.size());
  cuda::Buffer ab(A.size() * sizeof(float)); ab.upload(A.data(), A.size() * sizeof(float));
  cuda::Buffer cb((size_t)M * N * sizeof(float));
  const unsigned char* wp = (const unsigned char*)wb.data();
  const float* ap = (const float*)ab.data();
  float* cp = (float*)cb.data();
  void* args[] = { &wp, &ap, &cp, (void*)&M, (void*)&N, (void*)&K };
  cuda::launch(fn, cfg.grid_x, cfg.grid_y, 1, cfg.block, 1, 1, cfg.shared, args);
  cuda::sync();
  std::vector<float> C((size_t)M * N);
  cb.download(C.data(), C.size() * sizeof(float));
  std::vector<float> C_ref32((size_t)M * N);
  for (size_t i = 0; i < C_ref32.size(); ++i) C_ref32[i] = (float)C_ref[i];
  double r = rel_l2(C.data(), C_ref32.data(), C.size());
  report(r < 1e-4, std::string("gemm ") + tag + " vs CPU f64 ref (f16 inputs)", r, 1e-4);
}

}  // namespace

int main() {
  try {
    // ---- 0. source sync check (.cu mirror vs .h NVRTC strings) ----
    std::string cu;
    bool found = false;
    for (const char* p : {"src/q4km_kernels.cu", "../src/q4km_kernels.cu", "engine/src/q4km_kernels.cu"})
      if (read_file(p, cu)) { found = true; break; }
    if (!found) {
      report(false, "sync: cannot find src/q4km_kernels.cu", -1, -1);
    } else {
      for (const char* name : {"q4km_gemv_helper", "q4km_gemv_decode", "q4km_gemm_prefill"}) {
        const std::string& hsrc = strcmp(name, "q4km_gemm_prefill") == 0 ? q4km::kGemmPrefill : q4km::kGemvDecode;
        const bool ok = !extract_body(hsrc, name).empty()
                        && normalize(extract_body(hsrc, name)) == normalize(extract_body(cu, name));
        report(ok, std::string("sync: .cu mirror == .h string (") + name + ")", -1, -1);
      }
    }

    // ---- GPU init ----
    cuda::init();
    const auto& dev = cuda::device_info();
    std::printf("device: %s  sm_%d%d  %d SMs  %.1f GiB\n", dev.name.c_str(),
                dev.cc_major, dev.cc_minor, dev.sm_count, dev.mem_total / 1073741824.0);

    // module: engine quant prelude + new kernels + baseline gemv_q4k for comparison
    std::string src = kernels::kQuantCommon + q4km::kGemvDecode + q4km::kGemmPrefill + kernels::kGemvQ4K;
    const auto tc0 = std::chrono::steady_clock::now();
    std::string ptx = cuda::compile_ptx(src, "q4km_test.cu");
    std::printf("nvrtc: %zu bytes PTX in %.1f ms\n", ptx.size(),
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count());
    cuda::Module mod(ptx);
    void* fn_gemv = mod.kernel("q4km_gemv_decode");
    void* fn_gemm = mod.kernel("q4km_gemm_prefill");
    void* fn_base = mod.kernel("gemv_q4k");
    if (!fn_gemv || !fn_gemm || !fn_base) {
      report(false, "kernel lookup (q4km_gemv_decode/q4km_gemm_prefill/gemv_q4k)", -1, -1);
      std::printf("\nFAILURES: %d/%d\n", g_failures, g_checks);
      return 1;
    }

    // ---- 1. GEMV parity cases ----
    struct GCase { int n_out, n_in, mode; const char* tag; };
    const GCase gemv_cases[] = {
      { 2048, 4096, 0, "N=2048 K=4096 (dense FFN-like)" },
      { 6144, 1536, 0, "N=6144 K=1536" },
      {  256,  256, 0, "N=256 K=256 (single superblock)" },
      { 2048,  256, 1, "N=2048 K=256 edge scales" },
      {    1, 4096, 0, "N=1 K=4096 (single output)" },
      { 4097,  512, 0, "N=4097 K=512 (odd N, ragged grid)" },
      {   32, 10240, 0, "N=32 K=10240 (staged-x boundary)" },
      {   32, 10496, 0, "N=32 K=10496 (direct-x path)" },
    };
    for (const auto& c : gemv_cases) {
      Rng rng; rng.s = 0x1234567u + (uint64_t)c.n_out * 131 + (uint64_t)c.n_in;
      auto W = make_blocks(c.n_out, c.n_in >> 8, rng, c.mode);
      std::vector<float> x(c.n_in);
      for (auto& v : x) v = (rng.unif() * 2.0f - 1.0f) * 0.5f;
      run_gemv_case(fn_gemv, fn_base, W, x, c.n_in, c.n_out, c.tag);
    }

    // ---- 2. GEMM parity cases ----
    struct MCase { int M, N, K, mode; const char* tag; };
    const MCase gemm_cases[] = {
      {  64, 6144, 4096, 0, "M=64 N=6144 K=4096 (prefill-like)" },
      {  64, 2048, 2048, 0, "M=64 N=2048 K=2048" },
      {  16, 2048, 4096, 0, "M=16 N=2048 K=4096" },
      {   8,  256,  256, 0, "M=8 N=256 K=256" },
      { 100,  512, 1024, 0, "M=100 N=512 K=1024 (M remainder)" },
      {   1,   64,  256, 1, "M=1 N=64 K=256 edge scales" },
    };
    for (const auto& c : gemm_cases) {
      Rng rng; rng.s = 0x789ABu + (uint64_t)c.M * 977 + (uint64_t)c.N * 31 + (uint64_t)c.K;
      auto W = make_blocks(c.N, c.K >> 8, rng, c.mode);
      std::vector<float> A((size_t)c.M * c.K);
      for (auto& v : A) v = (rng.unif() * 2.0f - 1.0f);
      run_gemm_case(fn_gemm, W, A, c.M, c.N, c.K, c.tag);
    }

    // ---- 3. Benchmarks ----
    {
      const int N = 2048, K = 4096;
      Rng rng; rng.s = 424242u;
      auto W = make_blocks(N, K >> 8, rng, 0);
      std::vector<float> x(K);
      for (auto& v : x) v = (rng.unif() * 2.0f - 1.0f) * 0.5f;
      const int iters = 200;
      const q4km::GemvCfg cfg = q4km::gemv_decode_cfg(K, N);
      GemvResult mine = run_gemv(fn_gemv, W, x, K, N, iters, cfg.shared);
      GemvResult base = run_gemv(fn_base, W, x, K, N, iters, 0);
      const double wbytes = (double)N * K * 0.5625 + (double)K * 4;
      std::printf("\nbench GEMV N=%d K=%d (%d iters):\n", N, K, iters);
      std::printf("  q4km_gemv_decode : %7.1f us  %6.1f GB/s  %6.1f GFLOP/s\n",
                  mine.us, wbytes / (mine.us * 1e3), 2.0 * N * K / (mine.us * 1e3));
      std::printf("  gemv_q4k (base)  : %7.1f us  %6.1f GB/s  %6.1f GFLOP/s\n",
                  base.us, wbytes / (base.us * 1e3), 2.0 * N * K / (base.us * 1e3));
      std::printf("  speedup vs baseline: %.2fx (t2 target: 2-3x)\n", base.us / mine.us);
    }
    {
      const int M = 64, N = 6144, K = 4096;
      Rng rng; rng.s = 848484u;
      auto W = make_blocks(N, K >> 8, rng, 0);
      std::vector<float> A((size_t)M * K);
      for (auto& v : A) v = (rng.unif() * 2.0f - 1.0f);
      const q4km::GemmCfg cfg = q4km::gemm_prefill_cfg(M, N);
      cuda::Buffer wb(W.size());   wb.upload(W.data(), W.size());
      cuda::Buffer ab(A.size() * sizeof(float)); ab.upload(A.data(), A.size() * sizeof(float));
      cuda::Buffer cb((size_t)M * N * sizeof(float));
      const unsigned char* wp = (const unsigned char*)wb.data();
      const float* ap = (const float*)ab.data();
      float* cp = (float*)cb.data();
      void* args[] = { &wp, &ap, &cp, (void*)&M, (void*)&N, (void*)&K };
      const int iters = 50;
      for (int i = 0; i < 5; ++i) cuda::launch(fn_gemm, cfg.grid_x, cfg.grid_y, 1, cfg.block, 1, 1, cfg.shared, args);
      cuda::sync();
      const auto tb0 = std::chrono::steady_clock::now();
      for (int i = 0; i < iters; ++i) cuda::launch(fn_gemm, cfg.grid_x, cfg.grid_y, 1, cfg.block, 1, 1, cfg.shared, args);
      cuda::sync();
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tb0).count() / iters;
      std::printf("\nbench GEMM M=%d N=%d K=%d (%d iters):\n", M, N, K, iters);
      std::printf("  q4km_gemm_prefill: %7.1f us  %6.2f TFLOP/s (f16 TC, in-kernel dequant)\n",
                  us, 2.0 * M * N * K / (us * 1e6));
      std::printf("  (engine baseline path = dequant-to-f16 + cuBLAS; see t2 design doc)\n");
    }

    std::printf("\n%s: %d/%d checks passed\n", g_failures == 0 ? "ALL PASS" : "FAILURES",
                g_checks - g_failures, g_checks);
    return g_failures == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 2;
  }
}
