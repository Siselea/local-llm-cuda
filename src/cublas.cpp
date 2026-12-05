#include "engine/cublas.h"
#include "engine/config.h"
#include "engine/cuda.h"
#include "engine/dll_search.h"

#include <windows.h>

#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace cublas {

namespace {

using cublasStatus_t = int;
using cublasHandle_t = void*;
using cublasOperation_t = int;
using cudaDataType_t = int;
using cublasComputeType_t = int;

constexpr int CUBLAS_STATUS_SUCCESS = 0;
constexpr cublasOperation_t CUBLAS_OP_N = 0;
constexpr cublasOperation_t CUBLAS_OP_T = 1;  // used by gemm_f32_nt
constexpr cudaDataType_t CUDA_R_32F = 0;
constexpr cudaDataType_t CUDA_R_16BF = 14;
constexpr cudaDataType_t CUDA_R_16F = 2;
constexpr cublasComputeType_t CUBLAS_COMPUTE_32F = 68;
constexpr cublasComputeType_t CUBLAS_COMPUTE_16F = 64;
constexpr int CUBLAS_GEMM_DEFAULT = -1;

struct Api {
  HMODULE lib = nullptr;
  cublasStatus_t(__stdcall* Create)(cublasHandle_t*) = nullptr;
  cublasStatus_t(__stdcall* Destroy)(cublasHandle_t) = nullptr;
  cublasStatus_t(__stdcall* Sgemm)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int,
                                   int, int, const float*, const float*, int, const float*,
                                   int, const float*, float*, int) = nullptr;
  cublasStatus_t(__stdcall* SetStream)(cublasHandle_t, void*) = nullptr;
  cublasStatus_t(__stdcall* GemmEx)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int,
                                    int, int, const void*, const void*, cudaDataType_t, int,
                                    const void*, cudaDataType_t, int, const void*, void*,
                                    cudaDataType_t, int, cublasComputeType_t, int) = nullptr;
  // cublasGemmGroupedBatchedEx: per-group arrays for op/m/n/k/alpha/lds, device arrays
  // of pointers for A/B/C, total problems = sum(group_size).
  cublasStatus_t(__stdcall* GemmGrouped)(
      cublasHandle_t, const cublasOperation_t*, const cublasOperation_t*, const int*,
      const int*, const int*, const void*, const void* const*, cudaDataType_t, const int*,
      const void* const*, cudaDataType_t, const int*, const void*, void* const*,
      cudaDataType_t, const int*, int, const int*, cublasComputeType_t) = nullptr;
};

Api g;
cublasHandle_t g_handle = nullptr;

void check(cublasStatus_t s, const char* what) {
  if (s != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string("cuBLAS ") + what + " failed (status=" +
                             std::to_string(s) + ")");
}

// Ordered directories that may contain cublas64_12.dll.  Kept as a list so the
// error message can show every path that was tried.
std::vector<std::string> cublas_candidate_dirs() {
  namespace ds = engine::dll_search;
  std::vector<std::string> out;
  auto add_dir = [&](const std::string& dir) {
    if (dir.empty()) return;
    if (std::find(out.begin(), out.end(), dir) == out.end()) out.push_back(dir);
  };
  auto add_value = [&](const std::string& value) {
    if (value.empty()) return;
    if (ds::is_dir(value)) {
      add_dir(value);
    } else if (value.size() >= 4 && value.compare(value.size() - 4, 4, ".dll") == 0) {
      add_dir(ds::parent_dir(value));
    } else {
      add_dir(value);
    }
  };
  // 1) explicit config key / env (config maps DSH_CUBLAS_DIR to cublas_dir).
  add_value(engine::config::get_string("cublas_dir"));
  if (const char* env = std::getenv("DSH_CUBLAS_DIR"))
    if (*env) add_value(env);
  // 2) next to engine.exe / launcher.exe (portable drop-in install).
  add_dir(ds::exe_dir());
  // 3) a CUDA Toolkit install (CUDA_PATH / CUDA_HOME bin).
  for (const std::string& dir : ds::cuda_bin_dirs()) add_dir(dir);
  // 4) pip nvidia-cublas-cu12 wheel under %LOCALAPPDATA%/%USERPROFILE%.
  for (const std::string& dir : ds::pip_nvidia_bin_dirs("cublas", "bin")) add_dir(dir);
  return out;
}

}  // namespace

void init() {
  if (g_handle) return;
  const std::vector<std::string> candidates = cublas_candidate_dirs();
  for (const std::string& dir : candidates) {
    SetDllDirectoryA(dir.c_str());
    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_USER_DIRS);
    {
      std::wstring wdir(dir.begin(), dir.end());
      AddDllDirectory(wdir.c_str());
    }
    g.lib = LoadLibraryExA((dir + "\\cublas64_12.dll").c_str(), nullptr,
                           LOAD_WITH_ALTERED_SEARCH_PATH);
    if (g.lib) break;
  }
  // 5) Last resort: let Windows search PATH (normal CUDA Toolkit install).
  if (!g.lib) g.lib = LoadLibraryA("cublas64_12.dll");
  if (!g.lib) {
    std::string msg =
        "cublas64_12.dll not found.\n"
        "Install the pip wheel (nvidia-cublas-cu12) or a CUDA Toolkit, or point the "
        "engine at the DLL directory explicitly:\n"
        "  engine.exe ... --cublas-dir <directory containing cublas64_12.dll>\n"
        "  set DSH_CUBLAS_DIR=<directory containing cublas64_12.dll>\n"
        "Tried:";
    msg += engine::dll_search::join_lines(candidates);
    msg += "\n  - cublas64_12.dll from PATH";
    throw std::runtime_error(msg);
  }

  auto bind = [](auto& fn, const char* name) {
    fn = reinterpret_cast<std::decay_t<decltype(fn)>>(GetProcAddress(g.lib, name));
    if (!fn) throw std::runtime_error(std::string("cublas: missing symbol ") + name);
  };
  bind(g.Create, "cublasCreate_v2");
  // Optional grouped batched GEMM for the MoE prefill (CUDA >= 12.2); callers check
  // cublas::grouped_supported() and fall back to per-expert GEMMs when absent.
  g.GemmGrouped = reinterpret_cast<decltype(g.GemmGrouped)>(
      GetProcAddress(g.lib, "cublasGemmGroupedBatchedEx"));
  bind(g.Destroy, "cublasDestroy_v2");
  bind(g.Sgemm, "cublasSgemm_v2");
  bind(g.GemmEx, "cublasGemmEx");
  bind(g.SetStream, "cublasSetStream_v2");

  check(g.Create(&g_handle), "cublasCreate");
}

void shutdown() {
  if (g_handle) {
    g.Destroy(g_handle);
    g_handle = nullptr;
  }
}

void set_stream(void* stream) {
  if (!g_handle) throw std::runtime_error("cublas::init() not called");
  check(g.SetStream(g_handle, stream), "cublasSetStream");
}

void gemm_f32(int m, int n, int k, const float* A, const float* B, float* C) {
  if (!g_handle) throw std::runtime_error("cublas::init() not called");
  const float alpha = 1.0f, beta = 0.0f;
  // row-major C = A*B  ==  col-major C^T = B^T * A^T
  check(g.Sgemm(g_handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, B, n, A, k, &beta, C, n),
        "Sgemm");
}

void gemm_f32_nt(int m, int n, int k, const float* A, const float* B, float* C) {
  if (!g_handle) throw std::runtime_error("cublas::init() not called");
  const float alpha = 1.0f, beta = 0.0f;
  // C_rm[m,n] = A[m,k] * B[n,k]^T  ==  col-major C^T(n,m) = B * A^T
  const cublasStatus_t st =
      g.Sgemm(g_handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, B, k, A, k, &beta, C, n);
  if (st != 0) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "Sgemm(NT) failed (status=%d, m=%d n=%d k=%d)", int(st), m, n,
                  k);
    throw std::runtime_error(buf);
  }
}

void gemm_f32_nt_ld(int m, int n, int k, const float* A, const float* B, float* C, int ldc) {
  if (!g_handle) throw std::runtime_error("cublas::init() not called");
  const float alpha = 1.0f, beta = 0.0f;
  check(g.Sgemm(g_handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, B, k, A, k, &beta, C, ldc),
        "Sgemm(NT,ld)");
}

void gemm_f16_nt_ld(int m, int n, int k, const void* A, const void* B, float* C, int ldc) {
  if (!g_handle) throw std::runtime_error("cublas::init() not called");
  const float alpha = 1.0f, beta = 0.0f;
  check(g.GemmEx(g_handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, B, CUDA_R_16F, k, A,
                 CUDA_R_16F, k, &beta, C, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F,
                 CUBLAS_GEMM_DEFAULT),
        "GemmEx(f16)");
}

void gemm_f16_nt_ld_c16(int m, int n, int k, const void* A, const void* B, void* C16,
                         int ldc) {
  if (!g_handle) throw std::runtime_error("cublas::init() not called");
  // alpha/beta are fp16 for CUBLAS_COMPUTE_16F.
  const unsigned short one = 0x3C00u, zero = 0x0000u;
  check(g.GemmEx(g_handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &one, B, CUDA_R_16F, k, A,
                 CUDA_R_16F, k, &zero, C16, CUDA_R_16F, ldc, CUBLAS_COMPUTE_16F,
                 CUBLAS_GEMM_DEFAULT),
        "GemmEx(f16 acc16)");
}

void gemm_f16_tn(int m, int n, int k, const void* A, const void* W, float* C) {
  if (!g_handle) throw std::runtime_error("cublas::init() not called");
  const float alpha = 1.0f, beta = 0.0f;
  // column-major view: C^T[n,m] = W(n×k) * A^T(k×m) with both operands non-transposed
  check(g.GemmEx(g_handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, W, CUDA_R_16F, n, A,
                 CUDA_R_16F, k, &beta, C, CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                 CUBLAS_GEMM_DEFAULT),
        "GemmEx(f16 TN)");
}

void gemm_bf16(int m, int n, int k, const void* A, const void* B, void* C) {
  if (!g_handle) throw std::runtime_error("cublas::init() not called");
  const float alpha = 1.0f, beta = 0.0f;
  check(g.GemmEx(g_handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, B, CUDA_R_16BF, n, A,
                 CUDA_R_16BF, k, &beta, C, CUDA_R_16BF, n, CUBLAS_COMPUTE_32F,
                 CUBLAS_GEMM_DEFAULT),
        "GemmEx(bf16)");
}

void* handle() { return g_handle; }

bool grouped_supported() { return g.GemmGrouped != nullptr; }

namespace {

// Fallback for machines/DLLs where cublasGemmGroupedBatchedEx returns
// CUBLAS_STATUS_NOT_SUPPORTED (the pip cuBLAS 12.9.2 build does for our f16 config,
// even with one problem): issue the per-problem GEMMs round-robin over a few worker
// streams.  The caller's stream is ordered via events, so the result is identical.
void gemm_f16_nt_streamed(const GroupedGemm* problems, int count, int n, int k,
                          void* stream) {
  constexpr int kWorkers = 4;
  if (count <= 0) return;
  if (count == 1) {
    if (g.SetStream) check(g.SetStream(g_handle, stream), "cublasSetStream");
    gemm_f16_nt_ld(problems[0].m, n, k, problems[0].A, problems[0].B, problems[0].C, n);
    return;
  }
  static void* workers[kWorkers] = {nullptr, nullptr, nullptr, nullptr};
  static std::unique_ptr<cuda::Event> start_ev;
  static std::unique_ptr<cuda::Event> done_ev[kWorkers];
  if (!start_ev) {
    start_ev = std::make_unique<cuda::Event>();
    for (int i = 0; i < kWorkers; ++i) {
      workers[i] = cuda::create_stream();
      done_ev[i] = std::make_unique<cuda::Event>();
    }
  }
  start_ev->record_on(stream);
  for (int i = 0; i < kWorkers; ++i) start_ev->stream_wait(workers[i]);
  for (int i = 0; i < count; ++i) {
    const int wi = i % kWorkers;
    if (g.SetStream) check(g.SetStream(g_handle, workers[wi]), "cublasSetStream(worker)");
    gemm_f16_nt_ld(problems[i].m, n, k, problems[i].A, problems[i].B, problems[i].C, n);
  }
  for (int i = 0; i < kWorkers; ++i) done_ev[i]->record_on(workers[i]);
  for (int i = 0; i < kWorkers; ++i) done_ev[i]->stream_wait(stream);
  if (g.SetStream) check(g.SetStream(g_handle, stream), "cublasSetStream(restore)");
}

}  // namespace

void gemm_f16_nt_grouped(const GroupedGemm* problems, int count, int n, int k,
                         void* stream) {
  if (!g_handle) throw std::runtime_error("cublas::init() not called");
  if (count <= 0) return;
  // No grouped entry point, or count small: per-problem streamed path.
  if (!g.GemmGrouped) {
    gemm_f16_nt_streamed(problems, count, n, k, stream);
    return;
  }
  if (g.SetStream) check(g.SetStream(g_handle, stream), "cublasSetStream(grouped)");
  // Column-major view of C_row[m_i, n] = A_i[m_i, k] * B_i[n, k]^T:
  //   C_col(n, m_i) = op(W_cm^T)(n x k) * op(X_cm)(k x m_i)
  // so cublas sees A = the expert weights (op=T), B = the activation rows (op=N),
  // m_group = n (output features, constant), n_group = m_i (per-expert rows, varies).
  std::vector<cublasOperation_t> ta(count, CUBLAS_OP_T), tb(count, CUBLAS_OP_N);
  std::vector<int> ms(count, n), ns(count), ks(count, k), lda(count, k), ldb(count, k),
      ldc(count, n), gsz(count, 1);
  std::vector<float> alpha(count, 1.f), beta(count, 0.f);
  std::vector<const void*> A(count), B(count);
  std::vector<void*> C(count);
  for (int i = 0; i < count; ++i) {
    ms[i] = n;                        // cublas m = output features
    ns[i] = problems[i].m;            // cublas n = expert token rows
    A[i] = problems[i].B;             // weights  [n, k] row-major
    B[i] = problems[i].A;             // activations [m_i, k] row-major
    C[i] = problems[i].C;
  }
  // Aarray/Barray/Carray are device arrays of pointers; alpha/beta are device arrays.
  // They must stay valid until the (asynchronous) GEMM completes -> keep persistent
  // buffers sized to the largest batch seen so far instead of per-call allocations.
  static cuda::Buffer dA, dB, dC, dAlpha, dBeta;
  const size_t ptr_bytes = static_cast<size_t>(count) * sizeof(void*);
  const size_t scalar_bytes = static_cast<size_t>(count) * sizeof(float);
  if (dA.size() < ptr_bytes) {
    dA = cuda::Buffer(ptr_bytes);
    dB = cuda::Buffer(ptr_bytes);
    dC = cuda::Buffer(ptr_bytes);
  }
  if (dAlpha.size() < scalar_bytes) {
    dAlpha = cuda::Buffer(scalar_bytes);
    dBeta = cuda::Buffer(scalar_bytes);
  }
  // cublasGemmGroupedBatchedEx: every per-group array (including op/m/n/k/lda... and
  // alpha/beta) is a DEVICE array; A/B/C arrays hold device pointers.
  static cuda::Buffer dTa, dTb, dMs, dNs, dKs, dLda, dLdb, dLdc, dGsz;
  const size_t op_bytes = static_cast<size_t>(count) * sizeof(int);
  if (dTa.size() < ptr_bytes) {
    dTa = cuda::Buffer(op_bytes);
    dTb = cuda::Buffer(op_bytes);
    dMs = cuda::Buffer(op_bytes);
    dNs = cuda::Buffer(op_bytes);
    dKs = cuda::Buffer(op_bytes);
    dLda = cuda::Buffer(op_bytes);
    dLdb = cuda::Buffer(op_bytes);
    dLdc = cuda::Buffer(op_bytes);
    dGsz = cuda::Buffer(op_bytes);
  }
  dA.upload(A.data(), ptr_bytes);
  dB.upload(B.data(), ptr_bytes);
  dC.upload(C.data(), ptr_bytes);
  dTa.upload(ta.data(), op_bytes);
  dTb.upload(tb.data(), op_bytes);
  dMs.upload(ms.data(), op_bytes);
  dNs.upload(ns.data(), op_bytes);
  dKs.upload(ks.data(), op_bytes);
  dLda.upload(lda.data(), op_bytes);
  dLdb.upload(ldb.data(), op_bytes);
  dLdc.upload(ldc.data(), op_bytes);
  dGsz.upload(gsz.data(), op_bytes);
  dAlpha.upload(alpha.data(), scalar_bytes);
  dBeta.upload(beta.data(), scalar_bytes);
  const auto st = g.GemmGrouped(
      g_handle, static_cast<const cublasOperation_t*>(dTa.data()),
      static_cast<const cublasOperation_t*>(dTb.data()), static_cast<const int*>(dMs.data()),
      static_cast<const int*>(dNs.data()), static_cast<const int*>(dKs.data()),
      dAlpha.data(), static_cast<const void* const*>(dA.data()), CUDA_R_16F,
      static_cast<const int*>(dLda.data()), static_cast<const void* const*>(dB.data()),
      CUDA_R_16F, static_cast<const int*>(dLdb.data()), dBeta.data(),
      static_cast<void* const*>(dC.data()), CUDA_R_32F,
      static_cast<const int*>(dLdc.data()), count, static_cast<const int*>(dGsz.data()),
      CUBLAS_COMPUTE_32F);
  if (st == 15) {   // CUBLAS_STATUS_NOT_SUPPORTED: transparent streamed fallback
    gemm_f16_nt_streamed(problems, count, n, k, stream);
    return;
  }
  if (st != 0) throw std::runtime_error("cublasGemmGroupedBatchedEx failed (status=" +
                                       std::to_string(int(st)) + ", count=" +
                                       std::to_string(count) + ")");
}

}  // namespace cublas
