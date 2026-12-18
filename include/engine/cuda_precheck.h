// Windows CUDA dependency pre-check for the dynamic CUDA loader.
//
// v0.1.14 loads the NVIDIA driver (nvcuda.dll), NVRTC, cuBLAS and its
// cublasLt dependency dynamically.  A user with a partial / mixed CUDA
// installation used to see only "cublas64_12.dll not found" (or, worse, a
// wrong-version DLL was loaded and failed on a missing symbol later).  This
// module inspects the DLL files BEFORE they are loaded:
//
//   - the PE architecture must be AMD64 (a 32-bit DLL is rejected, never loaded)
//   - the CUDA version read from the DLL version resource must be the CUDA 12
//     ABI the engine binds (nvrtc64_120_0.dll, cublas64_12.dll, cudart64_12.dll)
//   - every symbol the engine resolves with GetProcAddress must be exported
//   - the NVIDIA driver must be new enough for CUDA 12 (driver release >=
//     527.41, CUDA driver API >= 12.0)
//   - NVRTC's runtime companion nvrtc-builtins64_<major><minor>.dll must exist
//     in the same directory (and match the nvrtc version)
//   - cublas64_12.dll depends on cublasLt64_12.dll: it must be resolvable
//
// A missing DLL carries the Win32 error code that applies (126
// ERROR_MOD_NOT_FOUND, 193 ERROR_BAD_EXE_FORMAT for a non-x64 image, 127
// ERROR_PROC_NOT_FOUND for missing exports) and an install hint.
//
// The check never calls cuInit, never allocates GPU memory and does not copy
// or redistribute any NVIDIA binary.  `engine cuda-check` prints the report;
// cuda::init()/cublas::init() call the same check and throw a readable message
// instead of loading an incompatible file.

#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace engine::cuda_precheck {

enum class Status {
  Ok,             // usable
  Missing,        // no candidate file found (required)
  Incompatible,   // a candidate exists but is rejected (arch / version / symbols)
  OptionalMissing // optional component absent; does not fail the check
};

const char* status_name(Status status);  // "ok" | "missing" | "incompatible" | "optional-missing"

struct Component {
  std::string id;          // driver | nvrtc | nvrtc_builtins | cublas | cublas_lt | cudart
  std::string category;    // driver | nvrtc | cublas | cuda_runtime
  std::string dll;         // expected DLL file name
  bool required = true;
  Status status = Status::Missing;
  unsigned long error = 0; // Win32 error code; 0 when not applicable
  std::string path;        // selected file (empty when missing)
  std::string version;     // e.g. "12.9.86" / "621.47"
  std::string detail;      // what was found / why the candidate was rejected
  std::string suggestion;  // install advice
};

struct Report {
  std::vector<Component> components;
  bool ok = false;  // true when every required component is Ok

  const Component* find(const std::string& id) const;
  std::string selected_path(const std::string& id) const;
};

// Facts parsed from a PE file.  Parsing is pure (no code is executed) and is
// exposed for unit tests with synthetic images.
struct PeFacts {
  unsigned short machine = 0;  // IMAGE_FILE_HEADER.Machine (0x8664 = AMD64)
  bool pe64 = false;           // OptionalHeader magic == 0x20b
  std::vector<std::string> exports;
  std::vector<std::string> imports;  // imported DLL names, lower case
};

bool parse_pe_bytes(const unsigned char* data, size_t size, PeFacts* out, std::string* error);
bool read_pe_file(const std::string& path, PeFacts* out, std::string* error);

// Extracts "Version <major>.<minor>[.<patch>]" from a version-resource text such
// as "NVIDIA NVRTC Library, Version 12.9.86".
bool parse_version_text(const std::string& text, int* major, int* minor, int* patch);

// Candidate paths in the same order the loaders try them.  Shared with
// cuda.cpp / cublas.cpp so the check and the loader cannot drift apart.
std::vector<std::string> nvrtc_candidates();
std::vector<std::string> cublas_candidate_dirs();
std::vector<std::string> cudart_candidates();

Report check();

std::string to_text(const Report& report);
std::string to_json(const Report& report);

// Message used by cuda::init()/cublas::init() when check() reports a failure:
// lists every required component that is not usable, with error code + hint.
std::string fatal_message(const Report& report);

}  // namespace engine::cuda_precheck
