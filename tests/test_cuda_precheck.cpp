// test_cuda_precheck.cpp - unit tests for engine::cuda_precheck (Windows x64)
//
// Task 2 (Windows CUDA dependency pre-check):
//   * CUDA version parsing from the version-resource FileDescription text
//     (VS_FIXEDFILEINFO is an internal 6.14.11.x number and cannot be used)
//   * read-only PE parsing: x64 machine, exports and import DLL names
//   * truncated / corrupt / non-PE buffers are rejected, never crash
//   * missing file reported with error text; report text / JSON / fatal message
//   * candidate lists honour the explicit env overrides; check() returns the
//     documented component list and a consistent ok flag
#include <windows.h>

#include "engine/cuda_precheck.h"
#include "engine/dll_search.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

static int g_fail = 0;
static int g_checks = 0;

#define CHECK(cond)                                                            \
  do {                                                                         \
    ++g_checks;                                                                \
    if (!(cond)) {                                                             \
      ++g_fail;                                                                \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
    }                                                                          \
  } while (0)

static bool has(const std::string& s, const std::string& needle) {
  return s.find(needle) != std::string::npos;
}

static void put16(std::vector<unsigned char>& b, size_t off, uint16_t v) {
  std::memcpy(&b[off], &v, 2);
}
static void put32(std::vector<unsigned char>& b, size_t off, uint32_t v) {
  std::memcpy(&b[off], &v, 4);
}

// Minimal PE32+ image with one .text section (RVA 0x1000 -> file 0x200) that
// holds an export directory (Foo, Bar) and one import descriptor (KERNEL32.dll).
static std::vector<unsigned char> make_pe() {
  std::vector<unsigned char> b(0x400, 0);
  b[0] = 'M';
  b[1] = 'Z';
  put32(b, 0x3c, 0x80);  // e_lfanew
  std::memcpy(&b[0x80], "PE\0\0", 4);
  put16(b, 0x84, 0x8664);  // machine AMD64
  put16(b, 0x86, 1);       // NumberOfSections
  put16(b, 0x94, 240);     // SizeOfOptionalHeader
  put16(b, 0x98, 0x20b);   // magic PE32+
  put32(b, 0x104, 16);     // NumberOfRvaAndSizes (opt + 108)
  put32(b, 0x108, 0x1000); // DataDirectory[0] export RVA
  put32(b, 0x10c, 0x40);
  put32(b, 0x110, 0x1080); // DataDirectory[1] import RVA
  put32(b, 0x114, 0x30);
  std::memcpy(&b[0x188], ".text", 5);  // section table = opt + 240
  put32(b, 0x190, 0x200);              // VirtualSize
  put32(b, 0x194, 0x1000);             // VirtualAddress
  put32(b, 0x198, 0x200);              // SizeOfRawData
  put32(b, 0x19c, 0x200);              // PointerToRawData
  // export directory at file 0x200 (RVA 0x1000)
  put32(b, 0x218, 2);      // NumberOfNames = 2
  put32(b, 0x220, 0x1040); // AddressOfNames
  put32(b, 0x240, 0x1060); // name 0 -> file 0x260 "Foo"
  put32(b, 0x244, 0x1064); // name 1 -> file 0x264 "Bar"
  std::memcpy(&b[0x260], "Foo", 4);
  std::memcpy(&b[0x264], "Bar", 4);
  // import descriptor at file 0x280 (RVA 0x1080), Name RVA 0x10C0 -> file 0x2C0
  put32(b, 0x28c, 0x10c0);
  std::memcpy(&b[0x2c0], "KERNEL32.dll", 13);
  return b;
}

int main() {
  using namespace engine::cuda_precheck;

  // ---- CUDA version text parsing -----------------------------------------
  {
    int a = -1, b = -1, c = -1;
    CHECK(parse_version_text("NVIDIA NVRTC Library, Version 12.9.86", &a, &b, &c));
    CHECK(a == 12 && b == 9 && c == 86);
    CHECK(parse_version_text("NVIDIA CUDA Driver, Version 621.47", &a, &b, &c));
    CHECK(a == 621 && b == 47 && c == 0);
    CHECK(parse_version_text("NVIDIA CUDA BLAS Library, Version 12.9.2", &a, &b, &c));
    CHECK(a == 12 && b == 9 && c == 2);
    CHECK(parse_version_text("NVIDIA CUDA Runtime, Version 12.9.79", &a, &b, &c));
    CHECK(a == 12 && b == 9 && c == 79);
    CHECK(!parse_version_text("NVIDIA CUDA Driver", &a, &b, &c));
    CHECK(!parse_version_text("", &a, &b, &c));
    CHECK(!parse_version_text("Version ", &a, &b, &c));
    CHECK(!parse_version_text("Version x.y", &a, &b, &c));
    CHECK(parse_version_text("version: 12", &a, &b, &c));
    CHECK(a == 12 && b == 0 && c == 0);
    CHECK(parse_version_text("Version 12.3.4.5", &a, &b, &c));
    CHECK(a == 12 && b == 3 && c == 4);
  }

  // ---- synthetic PE parsing ----------------------------------------------
  {
    const std::vector<unsigned char> pe = make_pe();
    PeFacts f;
    std::string err;
    CHECK(parse_pe_bytes(pe.data(), pe.size(), &f, &err));
    CHECK(f.machine == 0x8664);
    CHECK(f.pe64);
    CHECK(f.exports.size() == 2);
    if (f.exports.size() == 2) {
      CHECK(f.exports[0] == "Foo");
      CHECK(f.exports[1] == "Bar");
    }
    CHECK(f.imports.size() == 1);
    if (!f.imports.empty()) CHECK(f.imports[0] == "kernel32.dll");

    // truncated / empty buffers
    CHECK(!parse_pe_bytes(pe.data(), 16, &f, &err));
    CHECK(!err.empty());
    CHECK(!parse_pe_bytes(nullptr, 0, &f, &err));
    // bad DOS / PE signatures
    std::vector<unsigned char> bad = pe;
    bad[0] = 'X';
    CHECK(!parse_pe_bytes(bad.data(), bad.size(), &f, &err));
    bad = pe;
    bad[0x80] = 'Q';
    CHECK(!parse_pe_bytes(bad.data(), bad.size(), &f, &err));
    // unknown optional header magic
    bad = pe;
    put16(bad, 0x98, 0x1234);
    CHECK(!parse_pe_bytes(bad.data(), bad.size(), &f, &err));
    // export directory RVA outside the single section
    bad = pe;
    put32(bad, 0x108, 0x9000);
    CHECK(!parse_pe_bytes(bad.data(), bad.size(), &f, &err));
    // e_lfanew pointing outside the buffer
    bad = pe;
    put32(bad, 0x3c, 0xffffff00u);
    CHECK(!parse_pe_bytes(bad.data(), bad.size(), &f, &err));
    // section table claiming more sections than the buffer holds
    bad = pe;
    put16(bad, 0x86, 100);
    CHECK(!parse_pe_bytes(bad.data(), bad.size(), &f, &err));
  }

  // ---- read_pe_file round-trip + missing file -----------------------------
  {
    namespace fs = std::filesystem;
    const fs::path dir = fs::current_path() / "build" / "test_cuda_precheck_tmp";
    std::error_code ec;
    fs::create_directories(dir, ec);
    const fs::path p = dir / "synthetic.dll";
    {
      std::vector<unsigned char> pe = make_pe();
      std::ofstream out(p, std::ios::binary);
      out.write(reinterpret_cast<const char*>(pe.data()), static_cast<std::streamsize>(pe.size()));
    }
    PeFacts f;
    std::string err;
    CHECK(read_pe_file(p.string(), &f, &err));
    CHECK(f.pe64);
    CHECK(f.machine == 0x8664);
    CHECK(f.exports.size() == 2);
    CHECK(!read_pe_file((dir / "nope.dll").string(), &f, &err));
    CHECK(has(err, "cannot open file"));
    fs::remove_all(dir, ec);
  }

  // ---- explicit env overrides are the first candidate ----------------------
  {
    const std::string old_nv = engine::dll_search::env_value("DSH_NVRTC_PATH");
    const std::string old_cu = engine::dll_search::env_value("DSH_CUBLAS_DIR");
    const std::string old_rt = engine::dll_search::env_value("DSH_CUDART_DIR");
    _putenv_s("DSH_NVRTC_PATH", "Z:\\fake nvrtc dir\\nvrtc64_120_0.dll");
    _putenv_s("DSH_CUBLAS_DIR", "Z:\\fake cublas dir");
    _putenv_s("DSH_CUDART_DIR", "Z:\\fake cudart dir");
    const std::vector<std::string> nv = nvrtc_candidates();
    CHECK(!nv.empty());
    if (!nv.empty()) CHECK(nv.front() == "Z:\\fake nvrtc dir\\nvrtc64_120_0.dll");
    const std::vector<std::string> cu = cublas_candidate_dirs();
    CHECK(!cu.empty());
    if (!cu.empty()) CHECK(cu.front() == "Z:\\fake cublas dir");
    const std::vector<std::string> rt = cudart_candidates();
    CHECK(!rt.empty());
    if (!rt.empty()) CHECK(rt.front() == "Z:\\fake cudart dir\\cudart64_12.dll");
    _putenv_s("DSH_NVRTC_PATH", old_nv.c_str());
    _putenv_s("DSH_CUBLAS_DIR", old_cu.c_str());
    _putenv_s("DSH_CUDART_DIR", old_rt.c_str());
  }

  // ---- report rendering ----------------------------------------------------
  {
    Report r;
    Component drv;
    drv.id = "driver";
    drv.category = "driver";
    drv.dll = "nvcuda.dll";
    drv.required = true;
    drv.status = Status::Ok;
    drv.path = "C:\\Windows\\System32\\nvcuda.dll";
    drv.version = "621.47";
    drv.detail = "NVIDIA CUDA Driver, Version 621.47";
    r.components.push_back(drv);
    Component nv;
    nv.id = "nvrtc";
    nv.category = "nvrtc";
    nv.dll = "nvrtc64_120_0.dll";
    nv.required = true;
    nv.status = Status::Missing;
    nv.error = 126;
    nv.detail = "not found in any searched location";
    nv.suggestion = "Install the CUDA 12 NVRTC wheel (pip install nvidia-cuda-nvrtc-cu12==12.*)";
    r.components.push_back(nv);
    r.ok = false;

    const std::string text = to_text(r);
    CHECK(has(text, "nvcuda.dll"));
    CHECK(has(text, "nvrtc64_120_0.dll"));
    CHECK(has(text, "621.47"));
    CHECK(has(text, "missing"));
    CHECK(has(text, "126 (ERROR_MOD_NOT_FOUND)"));
    CHECK(has(text, "install  : Install the CUDA 12 NVRTC wheel"));
    CHECK(has(text, "RESULT: FAILED - unusable required component(s): nvrtc"));
    const std::string json = to_json(r);
    CHECK(has(json, "\"ok\": false"));
    CHECK(has(json, "\"status\": \"missing\""));
    CHECK(has(json, "\"error\": 126"));
    CHECK(has(json, "\"error_text\": "));
    CHECK(has(json, "\"path\": \"C:\\\\Windows\\\\System32\\\\nvcuda.dll\""));
    CHECK(has(json, "\"cuda_abi\": 12"));
    CHECK(has(json, "ERROR_MOD_NOT_FOUND"));
    const std::string fatal = fatal_message(r);
    CHECK(has(fatal, "NVRTC (nvrtc64_120_0.dll): missing [Win32 error 126]"));
    CHECK(has(fatal, "fix: Install the CUDA 12 NVRTC wheel"));
    CHECK(has(fatal, "engine cuda-check"));

    // escaping of quotes / newlines / backslashes in JSON
    r.components[1].detail = "line1\nline \"quoted\" \\ path";
    CHECK(has(to_json(r), "line1\\nline \\\"quoted\\\" \\\\ path"));

    // all-ok report
    r.components[1] = drv;
    r.components[1].id = "nvrtc";
    r.ok = true;
    CHECK(has(to_text(r), "RESULT: OK - every required CUDA 12 component is usable"));
    CHECK(has(to_json(r), "\"ok\": true"));
  }

  // ---- the real driver DLL, when present (parser needs no CUDA) -----------
  {
    char buf[MAX_PATH];
    const UINT n = GetSystemDirectoryA(buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
      const std::string nvcuda = std::string(buf) + "\\nvcuda.dll";
      if (engine::dll_search::is_file(nvcuda)) {
        PeFacts f;
        std::string err;
        CHECK(read_pe_file(nvcuda, &f, &err));
        CHECK(f.pe64);
        CHECK(f.machine == 0x8664);
        bool has_init = false;
        for (const std::string& e : f.exports)
          if (e == "cuInit") has_init = true;
        CHECK(has_init);
      }
    }
  }

  // ---- full pre-check on this machine (read-only) --------------------------
  {
    const Report r = check();
    const std::vector<std::string> ids = {"driver",        "nvrtc",  "nvrtc_builtins",
                                          "cublas",        "cublas_lt", "cudart"};
    CHECK(r.components.size() == ids.size());
    for (size_t i = 0; i < ids.size() && i < r.components.size(); ++i)
      CHECK(r.components[i].id == ids[i]);
    const Component* cudart = r.find("cudart");
    CHECK(cudart != nullptr && !cudart->required);
    bool consistent = true;
    for (const Component& c : r.components) {
      if (!c.required) continue;
      if (c.status == Status::Ok && c.path.empty()) consistent = false;
      if (c.status != Status::Ok && r.ok) consistent = false;
    }
    CHECK(consistent);
    if (r.ok)
      CHECK(has(to_text(r), "RESULT: OK"));
    else
      CHECK(has(to_text(r), "RESULT: FAILED"));
    CHECK(has(to_json(r), "\"components\": ["));
    CHECK(fatal_message(r).find("CUDA dependency pre-check failed:") == 0);
  }

  std::printf("test_cuda_precheck: %d checks, %d failures\n", g_checks, g_fail);
  return g_fail == 0 ? 0 : 1;
}
