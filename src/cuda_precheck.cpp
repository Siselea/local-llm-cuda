// cuda_precheck.cpp - Windows CUDA dependency pre-check (see the header).
//
// Everything here is read-only with respect to the system:
//   * DLL metadata is read from the file's PE headers / version resource
//     (the file is mapped read-only; no DllMain is executed by the parser),
//   * the NVIDIA driver is the only DLL actually loaded, and only after its
//     architecture / version / exports passed, to ask cuDriverGetVersion for
//     the CUDA API level (cuInit is NOT called),
//   * nothing is copied, renamed or installed.

#include "engine/cuda_precheck.h"

#include "engine/config.h"
#include "engine/dll_search.h"

#include <windows.h>
#include <winver.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <unordered_set>
#include <vector>

namespace engine::cuda_precheck {
namespace {

namespace ds = engine::dll_search;

// ------------------------------------------------------------------ strings ----

std::string lower_ascii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::string join_with(const std::vector<std::string>& values, const char* sep) {
  std::string out;
  for (size_t i = 0; i < values.size(); ++i) {
    if (i != 0) out += sep;
    out += values[i];
  }
  return out;
}

std::wstring to_wide(const std::string& s) {
  if (s.empty()) return {};
  int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()),
                              nullptr, 0);
  UINT cp = CP_UTF8;
  DWORD flags = MB_ERR_INVALID_CHARS;
  if (n <= 0) {
    cp = CP_ACP;
    flags = 0;
    n = MultiByteToWideChar(cp, flags, s.data(), static_cast<int>(s.size()), nullptr, 0);
  }
  if (n <= 0) return {};
  std::wstring out(static_cast<size_t>(n), L'\0');
  MultiByteToWideChar(cp, flags, s.data(), static_cast<int>(s.size()), &out[0], n);
  return out;
}

std::string from_wide(const wchar_t* p, size_t n) {
  if (!p || n == 0) return {};
  const int need = WideCharToMultiByte(CP_UTF8, 0, p, static_cast<int>(n), nullptr, 0, nullptr,
                                       nullptr);
  if (need <= 0) return {};
  std::string out(static_cast<size_t>(need), '\0');
  WideCharToMultiByte(CP_UTF8, 0, p, static_cast<int>(n), &out[0], need, nullptr, nullptr);
  return out;
}

std::string win32_error_text(unsigned long code) {
  if (code == 0) return {};
  LPWSTR buf = nullptr;
  const DWORD n = FormatMessageW(
      FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
      nullptr, static_cast<DWORD>(code), 0, reinterpret_cast<LPWSTR>(&buf), 0, nullptr);
  if (n == 0 || !buf) return {};
  std::string s = from_wide(buf, n);
  LocalFree(buf);
  while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t'))
    s.pop_back();
  size_t start = 0;
  while (start < s.size() && (s[start] == ' ' || s[start] == '\t')) ++start;
  return s.substr(start);
}

const char* error_name(unsigned long code) {
  switch (code) {
    case 2: return "ERROR_FILE_NOT_FOUND";
    case 126: return "ERROR_MOD_NOT_FOUND";
    case 127: return "ERROR_PROC_NOT_FOUND";
    case 193: return "ERROR_BAD_EXE_FORMAT";
    default: return "";
  }
}

std::string error_label(unsigned long code) {
  if (code == 0) return "none";
  const char* name = error_name(code);
  std::string out = std::to_string(code);
  if (*name) {
    out += " (";
    out += name;
    out += ")";
  }
  const std::string msg = win32_error_text(code);
  if (!msg.empty()) {
    out += ": ";
    out += msg;
  }
  return out;
}

// ------------------------------------------------------------ version info ----

// FileDescription from the version resource, e.g.
//   "NVIDIA NVRTC Library, Version 12.9.86"
//   "NVIDIA CUDA Driver, Version 621.47"
// The VS_FIXEDFILEINFO numeric version is NOT usable: NVIDIA fills it with an
// internal version (6.14.11.x for every CUDA 12 library), so the CUDA version is
// only present in this text.
std::string file_description(const std::string& path) {
  const std::wstring wp = to_wide(path);
  if (wp.empty()) return {};
  DWORD dummy = 0;
  const DWORD size = GetFileVersionInfoSizeW(wp.c_str(), &dummy);
  if (size == 0) return {};
  std::vector<unsigned char> data(size);
  if (!GetFileVersionInfoW(wp.c_str(), 0, size, data.data())) return {};
  struct Translation {
    WORD language;
    WORD code_page;
  };
  void* raw = nullptr;
  UINT raw_len = 0;
  if (!VerQueryValueW(data.data(), L"\\VarFileInfo\\Translation", &raw, &raw_len) ||
      raw_len < sizeof(Translation) || !raw)
    return {};
  const Translation* tr = static_cast<const Translation*>(raw);
  const UINT count = raw_len / sizeof(Translation);
  for (UINT i = 0; i < count; ++i) {
    wchar_t key[128];
    swprintf(key, 128, L"\\StringFileInfo\\%04x%04x\\FileDescription",
             static_cast<unsigned>(tr[i].language), static_cast<unsigned>(tr[i].code_page));
    void* value = nullptr;
    UINT value_len = 0;
    if (!VerQueryValueW(data.data(), key, &value, &value_len) || !value || value_len == 0)
      continue;
    const wchar_t* text = static_cast<const wchar_t*>(value);
    // For a string value VerQueryValue reports the length in characters
    // (including the terminating NUL), not in bytes.
    size_t chars = value_len;
    while (chars > 0 && text[chars - 1] == L'\0') --chars;
    std::string out = from_wide(text, chars);
    while (!out.empty() && (out.back() == ' ' || out.back() == '\t')) out.pop_back();
    size_t begin = 0;
    while (begin < out.size() && (out[begin] == ' ' || out[begin] == '\t')) ++begin;
    out = out.substr(begin);
    if (!out.empty()) return out;
  }
  return {};
}

// --------------------------------------------------------------- PE parser ----

bool parse_pe_bytes_impl(const unsigned char* d, size_t n, PeFacts* out, std::string* error) {
  auto fail = [&](const std::string& message) {
    if (error) *error = message;
    return false;
  };
  *out = PeFacts{};
  if (!d || n < 0x40) return fail("truncated DOS header");
  if (d[0] != 'M' || d[1] != 'Z') return fail("missing MZ signature");
  uint32_t pe_off = 0;
  std::memcpy(&pe_off, d + 0x3c, 4);
  if (pe_off > n || n - pe_off < 24) return fail("bad PE header offset");
  if (std::memcmp(d + pe_off, "PE\0\0", 4) != 0) return fail("missing PE signature");
  const size_t coff = static_cast<size_t>(pe_off) + 4;
  uint16_t machine = 0, nsec = 0, opt_size = 0;
  std::memcpy(&machine, d + coff, 2);
  std::memcpy(&nsec, d + coff + 2, 2);
  std::memcpy(&opt_size, d + coff + 16, 2);
  const size_t opt = coff + 20;
  if (opt > n || n - opt < 2) return fail("truncated optional header");
  uint16_t magic = 0;
  std::memcpy(&magic, d + opt, 2);
  if (magic != 0x10b && magic != 0x20b) return fail("unknown optional header magic");
  const bool pe64 = magic == 0x20b;
  const size_t dd_off = opt + (pe64 ? 112 : 96);
  if (dd_off > n || n - dd_off < 4 || opt_size < (dd_off - opt) + 4)
    return fail("optional header is too small for the data directories");
  uint32_t ndirs = 0;
  std::memcpy(&ndirs, d + dd_off - 4, 4);
  if (ndirs > (n - dd_off) / 8) ndirs = static_cast<uint32_t>((n - dd_off) / 8);
  if (ndirs > 16) ndirs = 16;
  const size_t sec_off = opt + opt_size;
  if (nsec > 1024 || sec_off > n || static_cast<size_t>(nsec) * 40 > n - sec_off)
    return fail("truncated section table");
  struct Section {
    uint32_t va, vsize, raw, rsize;
  };
  std::vector<Section> secs;
  secs.reserve(nsec);
  for (uint16_t i = 0; i < nsec; ++i) {
    const size_t s = sec_off + static_cast<size_t>(i) * 40;
    Section sec{};
    std::memcpy(&sec.vsize, d + s + 8, 4);
    std::memcpy(&sec.va, d + s + 12, 4);
    std::memcpy(&sec.rsize, d + s + 16, 4);
    std::memcpy(&sec.raw, d + s + 20, 4);
    secs.push_back(sec);
  }
  auto rva_to_off = [&](uint32_t rva, size_t* off) -> bool {
    for (const Section& sec : secs) {
      const uint64_t end =
          static_cast<uint64_t>(sec.va) + static_cast<uint64_t>((std::max)(sec.vsize, sec.rsize));
      if (rva < sec.va || static_cast<uint64_t>(rva) >= end) continue;
      const uint64_t delta = static_cast<uint64_t>(rva) - sec.va;
      const uint64_t at = static_cast<uint64_t>(sec.raw) + delta;
      if (delta >= sec.rsize || at >= n) return false;
      *off = static_cast<size_t>(at);
      return true;
    }
    return false;
  };
  // Export directory: every name the engine binds with GetProcAddress must be
  // listed here.  Parsing the names is read-only and does not run any code.
  if (ndirs >= 1) {
    uint32_t rva = 0;
    std::memcpy(&rva, d + dd_off, 4);
    if (rva != 0) {
      size_t e = 0;
      if (!rva_to_off(rva, &e) || n - e < 40) return fail("bad export directory");
      uint32_t nnames = 0, names_rva = 0;
      std::memcpy(&nnames, d + e + 24, 4);
      std::memcpy(&names_rva, d + e + 32, 4);
      if (nnames > 200000) return fail("export name table too large");
      size_t names_off = 0;
      if (nnames != 0 && (!rva_to_off(names_rva, &names_off) ||
                          static_cast<uint64_t>(nnames) * 4 > n - names_off))
        return fail("bad export name table");
      for (uint32_t i = 0; i < nnames; ++i) {
        uint32_t name_rva = 0;
        std::memcpy(&name_rva, d + names_off + static_cast<size_t>(i) * 4, 4);
        size_t s = 0;
        if (!rva_to_off(name_rva, &s)) continue;
        const size_t limit = (std::min)(n - s, static_cast<size_t>(512));
        const void* z = std::memchr(d + s, 0, limit);
        if (!z) continue;
        out->exports.emplace_back(reinterpret_cast<const char*>(d + s),
                                  static_cast<const unsigned char*>(z) - (d + s));
      }
    }
  }
  // Import directory: only the DLL names (used to know that cublas64_12.dll
  // depends on cublasLt64_12.dll).
  if (ndirs >= 2) {
    uint32_t rva = 0;
    std::memcpy(&rva, d + dd_off + 8, 4);
    if (rva != 0) {
      size_t ioff = 0;
      if (!rva_to_off(rva, &ioff)) return fail("bad import directory");
      for (int i = 0; i < 512; ++i) {
        if (ioff > n || n - ioff < 20) break;
        uint32_t name_rva = 0;
        std::memcpy(&name_rva, d + ioff + 12, 4);
        if (name_rva == 0) break;
        size_t s = 0;
        if (rva_to_off(name_rva, &s)) {
          const size_t limit = (std::min)(n - s, static_cast<size_t>(512));
          const void* z = std::memchr(d + s, 0, limit);
          if (z) {
            std::string name(reinterpret_cast<const char*>(d + s),
                             static_cast<const unsigned char*>(z) - (d + s));
            out->imports.push_back(lower_ascii(name));
          }
        }
        ioff += 20;
      }
    }
  }
  out->machine = machine;
  out->pe64 = pe64;
  return true;
}

// ------------------------------------------------------------ the specs ----

std::vector<const char*> driver_exports() {
  static const std::vector<const char*> kExports = {
      "cuInit", "cuDriverGetVersion", "cuDeviceGet", "cuDeviceGetName",
      "cuDeviceGetAttribute", "cuDeviceTotalMem_v2", "cuCtxCreate_v2", "cuCtxDestroy_v2",
      "cuCtxSynchronize", "cuModuleLoadDataEx", "cuModuleUnload", "cuModuleGetFunction",
      "cuMemAlloc_v2", "cuMemAllocHost_v2", "cuMemFreeHost", "cuMemHostAlloc",
      "cuMemHostGetDevicePointer_v2", "cuMemFree_v2", "cuMemcpyHtoD_v2", "cuMemcpyHtoDAsync_v2",
      "cuMemcpyDtoHAsync_v2", "cuMemcpyDtoH_v2", "cuMemcpyDtoDAsync_v2", "cuLaunchKernel",
      "cuMemGetInfo_v2", "cuEventCreate", "cuEventDestroy", "cuEventRecord", "cuStreamWaitEvent",
      "cuEventSynchronize", "cuEventElapsedTime", "cuStreamCreate", "cuStreamDestroy",
      "cuStreamSynchronize", "cuStreamIsCapturing", "cuStreamBeginCapture", "cuStreamEndCapture",
      "cuGraphInstantiateWithFlags", "cuGraphLaunch", "cuGraphDestroy", "cuGraphExecDestroy",
      "cuFuncSetAttribute"};
  return kExports;
}

std::vector<const char*> nvrtc_exports() {
  static const std::vector<const char*> kExports = {
      "nvrtcCreateProgram", "nvrtcCompileProgram", "nvrtcGetPTXSize", "nvrtcGetPTX",
      "nvrtcGetProgramLogSize", "nvrtcGetProgramLog", "nvrtcDestroyProgram"};
  return kExports;
}

std::vector<const char*> cublas_exports() {
  static const std::vector<const char*> kExports = {"cublasCreate_v2", "cublasDestroy_v2",
                                                    "cublasSgemm_v2", "cublasGemmEx",
                                                    "cublasSetStream_v2"};
  return kExports;
}

std::vector<const char*> cublas_optional_exports() {
  static const std::vector<const char*> kExports = {"cublasGemmGroupedBatchedEx"};
  return kExports;
}

struct Version3 {
  int major = 0;
  int minor = 0;
  int patch = 0;
};

std::string version_string(const Version3& v) {
  std::string s = std::to_string(v.major) + "." + std::to_string(v.minor);
  if (v.patch > 0) s += "." + std::to_string(v.patch);
  return s;
}

std::string driver_api_string(int api) {
  if (api <= 0) return "unknown";
  return std::to_string(api / 1000) + "." + std::to_string((api % 1000) / 10);
}

struct ProbeFailure {
  unsigned long error = 0;
  std::string text;
};

std::vector<std::string> dedupe(std::vector<std::string> values) {
  std::vector<std::string> out;
  for (std::string& v : values) {
    if (v.empty()) continue;
    if (std::find(out.begin(), out.end(), v) == out.end()) out.push_back(std::move(v));
  }
  return out;
}

std::string arch_check_text(const PeFacts& facts) {
  char buf[128];
  std::snprintf(buf, sizeof(buf), "PE machine 0x%04x%s; an x64 (AMD64) DLL is required",
                static_cast<unsigned>(facts.machine), facts.pe64 ? "" : " (PE32 image)");
  return buf;
}

// Validates the candidate files in order and returns the FIRST usable one.
// A candidate that is not an x64 image, has the wrong CUDA major version or
// misses required exports is never selected (and is never loaded).
Component probe_dll(const std::vector<std::string>& candidates, const std::string& id,
                    const std::string& category, const std::string& dll, bool required,
                    int expected_major, const std::vector<const char*>& required_exports,
                    const std::vector<const char*>& optional_exports,
                    const std::string& missing_suggestion,
                    const std::string& incompatible_suggestion) {
  Component c;
  c.id = id;
  c.category = category;
  c.dll = dll;
  c.required = required;
  c.status = required ? Status::Missing : Status::OptionalMissing;
  c.error = 126;  // ERROR_MOD_NOT_FOUND
  c.suggestion = missing_suggestion;
  std::vector<ProbeFailure> failures;

  for (const std::string& path : candidates) {
    if (!ds::is_file(path)) continue;
    PeFacts facts;
    std::string perr;
    if (!read_pe_file(path, &facts, &perr)) {
      failures.push_back({193, path + ": unreadable PE image (" + perr + ")"});
      continue;
    }
    if (!facts.pe64 || facts.machine != 0x8664) {
      failures.push_back({193, path + ": " + arch_check_text(facts)});
      continue;
    }
    Version3 v;
    const std::string desc = file_description(path);
    if (expected_major > 0) {
      if (!parse_version_text(desc, &v.major, &v.minor, &v.patch)) {
        std::string d = "no CUDA version in its version resource";
        if (!desc.empty()) d += " (FileDescription=\"" + desc + "\")";
        failures.push_back({0, path + ": " + d});
        continue;
      }
      if (v.major != expected_major) {
        failures.push_back({0, path + ": reports CUDA " + version_string(v) + ", but " +
                                   dll + " requires the CUDA " +
                                   std::to_string(expected_major) + ".x ABI"});
        continue;
      }
    }
    const std::unordered_set<std::string> have(facts.exports.begin(), facts.exports.end());
    std::vector<std::string> missing;
    for (const char* name : required_exports)
      if (have.find(name) == have.end()) missing.push_back(name);
    if (!missing.empty()) {
      failures.push_back({127, path + ": missing export(s): " + join_with(missing, ", ")});
      continue;
    }
    // Accepted: first usable candidate wins.
    c.status = Status::Ok;
    c.path = path;
    c.error = 0;
    c.suggestion.clear();
    if (expected_major > 0) c.version = version_string(v);
    std::string detail = desc;
    if (!failures.empty()) {
      if (!detail.empty()) detail += "; ";
      detail += "skipped " + std::to_string(failures.size()) +
                " incompatible candidate(s), first: " + failures.front().text;
    }
    std::vector<std::string> optional_missing;
    for (const char* name : optional_exports)
      if (have.find(name) == have.end()) optional_missing.push_back(name);
    if (!optional_missing.empty()) {
      if (!detail.empty()) detail += "; ";
      detail += "optional export(s) absent: " + join_with(optional_missing, ", ") +
                " (grouped GEMM falls back to per-expert GEMMs)";
    }
    c.detail = detail;
    return c;
  }

  if (!failures.empty()) {
    c.status = Status::Incompatible;
    c.error = failures.front().error;
    c.suggestion = incompatible_suggestion;
    c.detail = failures.front().text;
    if (failures.size() > 1) c.detail += " | " + failures[1].text;
    return c;
  }
  // No candidate file exists anywhere.
  c.detail = "not found in any searched location";
  return c;
}

const std::vector<std::string>& driver_candidates() {
  static const std::vector<std::string> kCandidates = [] {
    std::vector<std::string> out;
    out.push_back(ds::join(ds::exe_dir(), "nvcuda.dll"));
    char buf[MAX_PATH];
    UINT n = GetSystemDirectoryA(buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) out.push_back(ds::join(std::string(buf), "nvcuda.dll"));
    n = GetWindowsDirectoryA(buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) out.push_back(ds::join(std::string(buf), "nvcuda.dll"));
    for (const std::string& dir : ds::path_dirs()) out.push_back(ds::join(dir, "nvcuda.dll"));
    return dedupe(std::move(out));
  }();
  return kCandidates;
}

// NVIDIA driver: nvcuda.dll plus a CUDA driver API level old enough to run the
// PTX the engine compiles with NVRTC 12.  The DLL is loaded only after the PE
// architecture / version resource / exports passed; cuInit is never called.
Component probe_driver() {
  Component c;
  c.id = "driver";
  c.category = "driver";
  c.dll = "nvcuda.dll";
  c.required = true;
  c.status = Status::Missing;
  c.error = 126;
  c.suggestion =
      "Install or update the NVIDIA display driver for CUDA 12 (>= 527.41) from "
      "https://www.nvidia.com/Download/index.aspx and reboot; nvcuda.dll ships with the "
      "driver in C:\\Windows\\System32.";
  const std::string incompatible =
      "Update the NVIDIA driver to >= 527.41 for CUDA 12.0 "
      "(https://www.nvidia.com/Download/index.aspx).";
  std::vector<ProbeFailure> failures;

  for (const std::string& path : driver_candidates()) {
    if (!ds::is_file(path)) continue;
    PeFacts facts;
    std::string perr;
    if (!read_pe_file(path, &facts, &perr)) {
      failures.push_back({193, path + ": unreadable PE image (" + perr + ")"});
      continue;
    }
    if (!facts.pe64 || facts.machine != 0x8664) {
      failures.push_back({193, path + ": " + arch_check_text(facts)});
      continue;
    }
    const std::string desc = file_description(path);
    Version3 v;
    if (!parse_version_text(desc, &v.major, &v.minor, &v.patch)) {
      std::string d = "no driver version in its version resource";
      if (!desc.empty()) d += " (FileDescription=\"" + desc + "\")";
      failures.push_back({0, path + ": " + d});
      continue;
    }
    if (v.major < 527 || (v.major == 527 && v.minor < 41)) {
      failures.push_back({0, path + ": driver release " + std::to_string(v.major) + "." +
                                 std::to_string(v.minor) +
                                 " is older than 527.41 (CUDA 12.0 minimum)"});
      continue;
    }
    const std::unordered_set<std::string> have(facts.exports.begin(), facts.exports.end());
    std::vector<std::string> missing;
    for (const char* name : driver_exports())
      if (have.find(name) == have.end()) missing.push_back(name);
    if (!missing.empty()) {
      failures.push_back({127, path + ": missing export(s): " + join_with(missing, ", ")});
      continue;
    }
    const std::wstring wp = to_wide(path);
    HMODULE lib = LoadLibraryExW(wp.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!lib) {
      const unsigned long e = GetLastError();
      failures.push_back({e, path + ": LoadLibrary failed: " + error_label(e)});
      continue;
    }
    using DriverGetVersionFn = int(__stdcall*)(int*);
    DriverGetVersionFn get_version = nullptr;
    {
      FARPROC fn = GetProcAddress(lib, "cuDriverGetVersion");
      std::memcpy(&get_version, &fn, sizeof(get_version));
    }
    if (!get_version) {
      FreeLibrary(lib);
      failures.push_back({127, path + ": missing export cuDriverGetVersion"});
      continue;
    }
    int api = 0;
    const int rc = get_version(&api);
    FreeLibrary(lib);
    if (rc != 0) {
      failures.push_back({0, path + ": cuDriverGetVersion failed (CUresult=" +
                                 std::to_string(rc) + ")"});
      continue;
    }
    if (api < 12000) {
      failures.push_back({0, path + ": driver CUDA API " + driver_api_string(api) +
                                 " is older than 12.0 (driver >= 527.41 required)"});
      continue;
    }
    c.status = Status::Ok;
    c.path = path;
    c.error = 0;
    c.suggestion.clear();
    c.version = std::to_string(v.major) + "." + std::to_string(v.minor);
    c.detail = desc + "; driver API " + driver_api_string(api);
    if (!failures.empty()) {
      c.detail += "; skipped " + std::to_string(failures.size()) +
                  " incompatible candidate(s), first: " + failures.front().text;
    }
    return c;
  }

  if (!failures.empty()) {
    c.status = Status::Incompatible;
    c.error = failures.front().error;
    c.suggestion = incompatible;
    c.detail = failures.front().text;
    if (failures.size() > 1) c.detail += " | " + failures[1].text;
    return c;
  }
  c.detail = "not found in any searched location";
  return c;
}

// nvrtc64_120_0.dll loads nvrtc-builtins64_<major><minor>.dll from its own
// directory at compile time.  A missing or different-version builtins DLL makes
// every NVRTC compile fail, so it is part of the NVRTC component.
Component probe_nvrtc_builtins(const Component& nvrtc) {
  Component c;
  c.id = "nvrtc_builtins";
  c.category = "nvrtc";
  c.dll = "nvrtc-builtins64_*.dll";
  c.required = true;
  c.status = Status::Missing;
  c.error = 126;
  c.suggestion =
      "The nvrtc-builtins64_<major><minor>.dll matching nvrtc64_120_0.dll must be in the same "
      "directory; reinstall the complete wheel: pip install --force-reinstall "
      "nvidia-cuda-nvrtc-cu12==12.<minor>.*";
  if (nvrtc.status != Status::Ok) {
    c.detail = "nvrtc64_120_0.dll is not usable; nvrtc-builtins64_*.dll cannot be located";
    return c;
  }
  Version3 v;
  if (!parse_version_text("Version " + nvrtc.version, &v.major, &v.minor, &v.patch)) {
    c.status = Status::Incompatible;
    c.detail = "cannot derive the nvrtc-builtins file name from nvrtc version '" +
               nvrtc.version + "'";
    return c;
  }
  const std::string expected =
      "nvrtc-builtins64_" + std::to_string(v.major) + std::to_string(v.minor) + ".dll";
  c.dll = expected;
  const std::string dir = ds::parent_dir(nvrtc.path);
  const std::string same_dir = ds::join(dir, expected);
  if (ds::is_file(same_dir)) {
    PeFacts facts;
    std::string perr;
    if (!read_pe_file(same_dir, &facts, &perr)) {
      c.status = Status::Incompatible;
      c.error = 193;
      c.detail = same_dir + ": unreadable PE image (" + perr + ")";
      return c;
    }
    if (!facts.pe64 || facts.machine != 0x8664) {
      c.status = Status::Incompatible;
      c.error = 193;
      c.detail = same_dir + ": " + arch_check_text(facts);
      return c;
    }
    c.status = Status::Ok;
    c.path = same_dir;
    c.error = 0;
    c.suggestion.clear();
    c.version = nvrtc.version;
    c.detail = "matches nvrtc " + nvrtc.version + " and sits in the same directory";
    return c;
  }
  // A different-version builtins DLL in the same directory is worse than none:
  // NVRTC would load a mismatched compiler support library.
  std::vector<std::string> others;
  std::error_code ec;
  const std::filesystem::path dir_path = std::filesystem::u8path(dir);
  std::filesystem::directory_iterator it(dir_path, ec);
  if (!ec) {
    int count = 0;
    for (const auto& entry : it) {
      if (++count > 4096) break;
      std::error_code e2;
      if (!entry.is_regular_file(e2)) continue;
      const std::string fn = entry.path().filename().string();
      const std::string low = lower_ascii(fn);
      if (low.rfind("nvrtc-builtins64_", 0) == 0 && low.size() > 4 &&
          low.compare(low.size() - 4, 4, ".dll") == 0)
        others.push_back(fn);
    }
  }
  if (!others.empty()) {
    c.status = Status::Incompatible;
    c.detail = "found " + join_with(others, ", ") + " but nvrtc " + nvrtc.version + " needs " +
               expected + " in the same directory";
    return c;
  }
  c.detail = "expected " + expected + " next to " + nvrtc.path + " (nvrtc " + nvrtc.version +
             ")";
  return c;
}

std::string title_for(const std::string& id) {
  if (id == "driver") return "NVIDIA driver";
  if (id == "nvrtc") return "NVRTC";
  if (id == "nvrtc_builtins") return "NVRTC builtins";
  if (id == "cublas") return "cuBLAS";
  if (id == "cublas_lt") return "cuBLAS Lt";
  if (id == "cudart") return "CUDA Runtime";
  return id;
}

std::string json_escape(const std::string& s) {
  std::string out = "\"";
  for (const unsigned char ch : s) {
    switch (ch) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (ch < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", ch);
          out += buf;
        } else {
          out.push_back(static_cast<char>(ch));
        }
    }
  }
  out += "\"";
  return out;
}

}  // namespace

// ------------------------------------------------------------ public API ----

const char* status_name(Status status) {
  switch (status) {
    case Status::Ok: return "ok";
    case Status::Missing: return "missing";
    case Status::Incompatible: return "incompatible";
    case Status::OptionalMissing: return "optional-missing";
  }
  return "unknown";
}

const Component* Report::find(const std::string& id) const {
  for (const Component& c : components)
    if (c.id == id) return &c;
  return nullptr;
}

std::string Report::selected_path(const std::string& id) const {
  const Component* c = find(id);
  return c ? c->path : std::string();
}

bool parse_pe_bytes(const unsigned char* data, size_t size, PeFacts* out, std::string* error) {
  if (!out) return false;
  return parse_pe_bytes_impl(data, size, out, error);
}

bool read_pe_file(const std::string& path, PeFacts* out, std::string* error) {
  if (!out) return false;
  *out = PeFacts{};
  const std::wstring wp = to_wide(path);
  if (wp.empty()) {
    if (error) *error = "empty path";
    return false;
  }
  HANDLE file = CreateFileW(wp.c_str(), GENERIC_READ,
                            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file == INVALID_HANDLE_VALUE) {
    if (error) *error = "cannot open file: " + error_label(GetLastError());
    return false;
  }
  LARGE_INTEGER size{};
  if (!GetFileSizeEx(file, &size)) {
    const unsigned long e = GetLastError();
    CloseHandle(file);
    if (error) *error = "cannot read file size: " + error_label(e);
    return false;
  }
  if (size.QuadPart <= 0) {
    CloseHandle(file);
    if (error) *error = "empty file";
    return false;
  }
  HANDLE map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!map) {
    const unsigned long e = GetLastError();
    CloseHandle(file);
    if (error) *error = "CreateFileMapping failed: " + error_label(e);
    return false;
  }
  const void* view = MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0);
  if (!view) {
    const unsigned long e = GetLastError();
    CloseHandle(map);
    CloseHandle(file);
    if (error) *error = "MapViewOfFile failed: " + error_label(e);
    return false;
  }
  const bool ok = parse_pe_bytes_impl(static_cast<const unsigned char*>(view),
                                      static_cast<size_t>(size.QuadPart), out, error);
  UnmapViewOfFile(view);
  CloseHandle(map);
  CloseHandle(file);
  return ok;
}

bool parse_version_text(const std::string& text, int* major, int* minor, int* patch) {
  const std::string low = lower_ascii(text);
  const size_t at = low.find("version");
  if (at == std::string::npos) return false;
  size_t i = at + 7;
  while (i < text.size() && (text[i] == ' ' || text[i] == ':' || text[i] == '\t')) ++i;
  auto read_number = [&](int* out) -> bool {
    if (i >= text.size() || !std::isdigit(static_cast<unsigned char>(text[i]))) return false;
    int value = 0;
    while (i < text.size() && std::isdigit(static_cast<unsigned char>(text[i]))) {
      value = value * 10 + (text[i] - '0');
      ++i;
    }
    *out = value;
    return true;
  };
  int a = 0, b = 0, c = 0;
  if (!read_number(&a)) return false;
  if (i < text.size() && text[i] == '.') {
    ++i;
    if (!read_number(&b)) return false;
  }
  if (i < text.size() && text[i] == '.') {
    ++i;
    if (!read_number(&c)) return false;
  }
  if (major) *major = a;
  if (minor) *minor = b;
  if (patch) *patch = c;
  return true;
}

// Candidate lists shared with the loaders.  Kept in the same order as the
// original loader loops: explicit config/env -> exe dir -> CUDA Toolkit bin ->
// pip nvidia wheel -> PATH.
std::vector<std::string> nvrtc_candidates() {
  const std::string dll = "nvrtc64_120_0.dll";
  std::vector<std::string> out;
  auto add = [&](const std::string& path) {
    if (path.empty()) return;
    if (std::find(out.begin(), out.end(), path) == out.end()) out.push_back(path);
  };
  add(ds::dll_path(engine::config::get_string("nvrtc_path"), dll));
  if (const char* env = std::getenv("DSH_NVRTC_PATH"))
    if (*env) add(ds::dll_path(env, dll));
  add(ds::dll_path(ds::exe_dir(), dll));
  for (const std::string& dir : ds::cuda_bin_dirs()) add(ds::dll_path(dir, dll));
  for (const std::string& dir : ds::pip_nvidia_bin_dirs("cuda_nvrtc", "bin"))
    add(ds::dll_path(dir, dll));
  for (const std::string& dir : ds::path_dirs()) add(ds::dll_path(dir, dll));
  return out;
}

std::vector<std::string> cublas_candidate_dirs() {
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
  add_value(engine::config::get_string("cublas_dir"));
  if (const char* env = std::getenv("DSH_CUBLAS_DIR"))
    if (*env) add_value(env);
  add_dir(ds::exe_dir());
  for (const std::string& dir : ds::cuda_bin_dirs()) add_dir(dir);
  for (const std::string& dir : ds::pip_nvidia_bin_dirs("cublas", "bin")) add_dir(dir);
  return out;
}

std::vector<std::string> cudart_candidates() {
  const std::string dll = "cudart64_12.dll";
  std::vector<std::string> out;
  auto add = [&](const std::string& path) {
    if (path.empty()) return;
    if (std::find(out.begin(), out.end(), path) == out.end()) out.push_back(path);
  };
  if (const char* env = std::getenv("DSH_CUDART_DIR"))
    if (*env) add(ds::dll_path(env, dll));
  add(ds::dll_path(ds::exe_dir(), dll));
  for (const std::string& dir : ds::cuda_bin_dirs()) add(ds::dll_path(dir, dll));
  for (const std::string& dir : ds::pip_nvidia_bin_dirs("cuda_runtime", "bin"))
    add(ds::dll_path(dir, dll));
  for (const std::string& dir : ds::path_dirs()) add(ds::dll_path(dir, dll));
  char buf[MAX_PATH];
  const UINT n = GetSystemDirectoryA(buf, MAX_PATH);
  if (n > 0 && n < MAX_PATH) add(ds::join(std::string(buf), dll));
  return out;
}

Report check() {
  Report r;
  Component driver = probe_driver();
  r.components.push_back(driver);

  Component nvrtc =
      probe_dll(nvrtc_candidates(), "nvrtc", "nvrtc", "nvrtc64_120_0.dll", true, 12,
                nvrtc_exports(), {},
                "Install the CUDA 12 NVRTC wheel (pip install nvidia-cuda-nvrtc-cu12==12.*) or a "
                "CUDA 12 Toolkit; --nvrtc-path / DSH_NVRTC_PATH can point at "
                "nvrtc64_120_0.dll.",
                "nvrtc64_120_0.dll must be the CUDA 12 ABI (x64) and export the NVRTC symbols "
                "the engine binds. Install nvidia-cuda-nvrtc-cu12==12.* (or point --nvrtc-path "
                "/ DSH_NVRTC_PATH at a CUDA 12 copy).");
  r.components.push_back(nvrtc);
  r.components.push_back(probe_nvrtc_builtins(nvrtc));

  Component cublas =
      probe_dll([&] {
                  std::vector<std::string> paths;
                  for (const std::string& dir : cublas_candidate_dirs())
                    paths.push_back(ds::join(dir, "cublas64_12.dll"));
                  for (const std::string& dir : ds::path_dirs())
                    paths.push_back(ds::join(dir, "cublas64_12.dll"));
                  return dedupe(std::move(paths));
                }(),
                "cublas", "cublas", "cublas64_12.dll", true, 12, cublas_exports(),
                cublas_optional_exports(),
                "Install the CUDA 12 cuBLAS wheel (pip install nvidia-cublas-cu12==12.*) or a "
                "CUDA 12 Toolkit; --cublas-dir / DSH_CUBLAS_DIR can point at the directory "
                "containing cublas64_12.dll.",
                "cublas64_12.dll must be the CUDA 12 ABI (x64) and export the cuBLAS symbols "
                "the engine binds. Install nvidia-cublas-cu12==12.* (or point --cublas-dir / "
                "DSH_CUBLAS_DIR at a CUDA 12 copy).");
  r.components.push_back(cublas);

  std::vector<std::string> lt_candidates;
  if (cublas.status == Status::Ok) {
    lt_candidates.push_back(ds::join(ds::parent_dir(cublas.path), "cublasLt64_12.dll"));
  }
  for (const std::string& dir : cublas_candidate_dirs())
    lt_candidates.push_back(ds::join(dir, "cublasLt64_12.dll"));
  for (const std::string& dir : ds::path_dirs())
    lt_candidates.push_back(ds::join(dir, "cublasLt64_12.dll"));
  r.components.push_back(probe_dll(dedupe(std::move(lt_candidates)), "cublas_lt", "cublas",
                                   "cublasLt64_12.dll", true, 12, {}, {},
                                   "cublas64_12.dll imports cublasLt64_12.dll from the same "
                                   "wheel; install nvidia-cublas-cu12==12.* (both files in "
                                   "the same directory).",
                                   "cublasLt64_12.dll must be the CUDA 12 ABI (x64) and match "
                                   "cublas64_12.dll; reinstall nvidia-cublas-cu12==12.*."));

  r.components.push_back(probe_dll(
      cudart_candidates(), "cudart", "cuda_runtime", "cudart64_12.dll", false, 12, {}, {},
      "Optional: this engine loads the driver API + NVRTC directly and does not use "
      "cudart64_12.dll; install nvidia-cuda-runtime-cu12==12.* only if another tool needs it.",
      "cudart64_12.dll found is not a CUDA 12 x64 build (optional - the engine does not load "
      "it); install nvidia-cuda-runtime-cu12==12.* if needed."));

  r.ok = true;
  for (const Component& c : r.components)
    if (c.required && c.status != Status::Ok) r.ok = false;
  return r;
}

std::string to_text(const Report& report) {
  std::string out;
  out += "CUDA dependency pre-check (Windows x64, CUDA 12 ABI)\n";
  out += "  read-only: no cuInit / no GPU allocation / no DLL is copied or installed\n";
  out +=
      "  required: NVIDIA driver, NVRTC (+ builtins), cuBLAS (+ cublasLt) | optional: CUDA "
      "Runtime\n\n";
  for (const Component& c : report.components) {
    char line[512];
    std::snprintf(line, sizeof(line), "  [%-16s] %-15s %s%s\n", status_name(c.status),
                  title_for(c.id).c_str(), c.dll.c_str(),
                  c.required ? "" : "  (optional)");
    out += line;
    if (!c.path.empty()) out += "      path     : " + c.path + "\n";
    if (!c.version.empty()) out += "      version  : " + c.version + "\n";
    if (c.error != 0) out += "      error    : " + error_label(c.error) + "\n";
    if (!c.detail.empty()) out += "      detail   : " + c.detail + "\n";
    if (!c.suggestion.empty()) out += "      install  : " + c.suggestion + "\n";
  }
  if (report.ok) {
    out += "\nRESULT: OK - every required CUDA 12 component is usable.\n";
  } else {
    std::vector<std::string> bad;
    for (const Component& c : report.components)
      if (c.required && c.status != Status::Ok) bad.push_back(c.id);
    out += "\nRESULT: FAILED - unusable required component(s): " + join_with(bad, ", ") + "\n";
    out += "Fix the items above, then rerun `engine cuda-check`.\n";
  }
  out +=
      "note: this engine has no CUDA-free CPU inference mode; CPU expert offload still needs "
      "the NVIDIA driver.\n";
  return out;
}

std::string to_json(const Report& report) {
  std::string out = "{\n  \"ok\": ";
  out += report.ok ? "true" : "false";
  out += ",\n  \"platform\": \"windows-x64\",\n  \"cuda_abi\": 12,\n  \"components\": [\n";
  for (size_t i = 0; i < report.components.size(); ++i) {
    const Component& c = report.components[i];
    out += "    {\"id\": " + json_escape(c.id) + ", \"category\": " + json_escape(c.category) +
           ", \"dll\": " + json_escape(c.dll) +
           ", \"required\": " + (c.required ? "true" : "false") +
           ", \"status\": " + json_escape(status_name(c.status)) +
           ", \"error\": " + std::to_string(c.error) +
           ", \"error_name\": " + json_escape(c.error ? error_name(c.error) : "") +
           ", \"error_text\": " + json_escape(c.error ? win32_error_text(c.error) : "") +
           ", \"path\": " + json_escape(c.path) + ", \"version\": " + json_escape(c.version) +
           ", \"detail\": " + json_escape(c.detail) +
           ", \"suggestion\": " + json_escape(c.suggestion) + "}";
    if (i + 1 < report.components.size()) out += ",";
    out += "\n";
  }
  out += "  ]\n}\n";
  return out;
}

std::string fatal_message(const Report& report) {
  std::string out = "CUDA dependency pre-check failed:";
  int failures = 0;
  for (const Component& c : report.components) {
    if (!c.required || c.status == Status::Ok) continue;
    ++failures;
    out += "\n  - " + title_for(c.id) + " (" + c.dll + "): " + status_name(c.status);
    if (c.error != 0) out += " [Win32 error " + std::to_string(c.error) + "]";
    if (!c.path.empty()) out += " at " + c.path;
    if (!c.detail.empty()) out += "\n      " + c.detail;
    if (!c.suggestion.empty()) out += "\n      fix: " + c.suggestion;
  }
  if (failures == 0) out += "\n  (no failing required component reported; run engine cuda-check)";
  out += "\n\nRun `engine cuda-check` for the full report (add --json for machine-readable output).";
  out += "\nNote: this engine has no CUDA-free CPU inference mode; CPU expert offload still "
         "requires the CUDA driver.";
  return out;
}

}  // namespace engine::cuda_precheck
