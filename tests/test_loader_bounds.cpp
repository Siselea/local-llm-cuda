// Malformed-input bounds tests for the model loaders (GGUF header/metadata/tensor table
// and safetensors header).  A downloaded model file is untrusted input: every count,
// dimension, offset and alignment read from it must be validated before it is used for
// an allocation, a division or a read.
//
// These tests WRITE synthetic malformed files (no real model needed) and require
// gguf::read() / st::read_file() to throw std::runtime_error -- never crash, never
// allocate gigabytes, never accept a tensor that cannot exist in the file.
//
// Covered review items: #8 (alignment -> division by zero), #9 (dimension/size
// multiplication overflow), #14 (negative/fractional safetensors dimensions and
// offsets), #15 (safetensors size/offset overflow), #18 (untrusted metadata counts),
// #19 (nested metadata arrays recursion depth).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif

#include "engine/gguf.h"
#include "engine/ir.h"
#include "engine/st.h"

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool ok, const char* what) {
  ++g_checks;
  if (ok) return;
  ++g_failures;
  std::fprintf(stderr, "FAIL: %s\n", what);
}

// ---------------------------------------------------------------- GGUF writer
struct GgufWriter {
  std::string buf;
  uint64_t n_tensors = 0;
  uint64_t n_kv = 0;

  void bytes(const void* p, size_t n) { buf.append(static_cast<const char*>(p), n); }
  void u8(uint8_t v) { bytes(&v, 1); }
  void u32(uint32_t v) { bytes(&v, 4); }
  void u64(uint64_t v) { bytes(&v, 8); }
  void str(const std::string& s) {
    u64(s.size());
    bytes(s.data(), s.size());
  }
  void kv_key(const std::string& k) { str(k); }
  void kv_u32(const std::string& k, uint32_t v) {
    kv_key(k);
    u32(4);  // gguf ValueType::UINT32
    u32(v);
    ++n_kv;
  }
  void kv_u64(const std::string& k, uint64_t v) {
    kv_key(k);
    u32(10);  // UINT64
    u64(v);
    ++n_kv;
  }
  void kv_str(const std::string& k, const std::string& v) {
    kv_key(k);
    u32(8);  // STRING
    str(v);
    ++n_kv;
  }
  // Nested ARRAY-of-ARRAY metadata: depth levels of [ [ [ ... 1 ] ] ].
  // depth nested arrays: the kv value type is ARRAY; each array element is an ARRAY of
  // the next level; the innermost is an ARRAY of one UINT32.
  void kv_nested_arrays(const std::string& k, int depth) {
    kv_key(k);
    u32(9);  // kv value type ARRAY
    for (int d = 1; d < depth; ++d) {
      u32(9);  // array of ARRAY
      u64(1);  // one element
    }
    u32(4);  // innermost array of UINT32
    u64(1);
    u32(1);
    ++n_kv;
  }
  void kv_array_u32(const std::string& k, const std::vector<uint32_t>& vals) {
    kv_key(k);
    u32(9);  // ARRAY
    u32(7);  // UINT32 elements
    u64(vals.size());
    for (uint32_t v : vals) u32(v);
    ++n_kv;
  }
  void tensor(const std::string& name, const std::vector<uint64_t>& dims, uint32_t type_id,
              uint64_t offset) {
    str(name);
    u32(static_cast<uint32_t>(dims.size()));
    for (uint64_t d : dims) u64(d);
    u32(type_id);
    u64(offset);
    ++n_tensors;
  }
  // Finish: header + payload of `data` bytes, aligned to `align`.
  std::string finish(uint32_t align, size_t data_bytes = 0) {
    std::string out;
    out.append("GGUF", 4);
    auto put = [&](const void* p, size_t n) { out.append(static_cast<const char*>(p), n); };
    const uint32_t version = 3;
    put(&version, 4);
    put(&n_tensors, 8);
    put(&n_kv, 8);
    out += buf;
    // pad to alignment like a genuine file
    const uint64_t a = align ? align : 1;
    const uint64_t pos = out.size();
    const uint64_t padded = (pos + a - 1) / a * a;
    out.append(static_cast<size_t>(padded - pos), '\0');
    out.append(data_bytes, '\0');
    return out;
  }
};

std::string write_file(const std::string& dir, const std::string& name,
                       const std::string& bytes) {
  const std::string path = dir + "/" + name;
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  f.close();
  return path;
}

bool rejects(const std::string& path, const char* what) {
  try {
    gguf::read(path);
  } catch (const std::exception&) {
    return true;
  }
  std::fprintf(stderr, "FAIL: accepted malformed GGUF: %s\n", what);
  return false;
}

void test_gguf_alignment(const std::string& dir) {
  // #8: an alignment whose value does not fit uint32 truncates to 0 and the data
  // offset computation divides by zero (SIGFPE / 0xC0000094) instead of erroring.
  {
    GgufWriter w;
    w.kv_u64("general.alignment", 1ull << 32);
    check(rejects(write_file(dir, "align_2_32.gguf", w.finish(32)), "alignment 2^32"), "align 2^32 rejected");
  }
  {
    GgufWriter w;
    w.kv_u64("general.alignment", 1ull << 40);
    check(rejects(write_file(dir, "align_2_40.gguf", w.finish(32)), "alignment 2^40"),
          "align 2^40 rejected");
  }
  {
    GgufWriter w;
    w.kv_u64("general.alignment", 0);
    check(rejects(write_file(dir, "align_0.gguf", w.finish(32)), "alignment 0"),
          "align 0 rejected");
  }
  {
    GgufWriter w;
    w.kv_u32("general.alignment", 3);  // not a power of two
    check(rejects(write_file(dir, "align_3.gguf", w.finish(32)), "alignment 3"),
          "non-power-of-two alignment rejected");
  }
  // A legal alignment must still be accepted (no over-rejection).
  {
    GgufWriter w;
    w.kv_u32("general.alignment", 64);
    w.tensor("t", {32, 1}, 0 /* F32 */, 0);
    try {
      const auto m = gguf::read(write_file(dir, "align_ok.gguf", w.finish(64, 32 * 4)));
      check(m.alignment == 64, "valid alignment 64 accepted");
      check(m.tensors.size() == 1, "valid tensor table accepted");
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL: valid GGUF rejected: %s\n", e.what());
      ++g_failures;
    }
  }
}

void test_gguf_dimension_overflow(const std::string& dir) {
  // #9: ne[0]*ne[1]*...*type_size must not wrap around.
  {
    GgufWriter w;
    w.tensor("huge", {1ull << 32, 1ull << 32}, 0 /* F32 */, 0);
    check(rejects(write_file(dir, "dims_overflow.gguf", w.finish(32)), "dims overflow"),
          "dimension product overflow rejected");
  }
  {
    GgufWriter w;
    w.tensor("bytes_overflow", {1ull << 40, 1ull << 24}, 0 /* F32 */, 0);
    check(rejects(write_file(dir, "nbytes_overflow.gguf", w.finish(32)), "nbytes overflow"),
          "nbytes overflow rejected");
  }
  {
    // A tensor whose element count does not divide by the block size.
    GgufWriter w;
    w.tensor("bad_block", {100}, 12 /* Q4_K, block 256 */, 0);
    check(rejects(write_file(dir, "bad_block.gguf", w.finish(32)), "block divisibility"),
          "non-divisible block count rejected");
  }
  {
    // A tensor that points past the end of the file (offset/nbytes vs file size).
    GgufWriter w;
    w.tensor("oob", {1024}, 0 /* F32, 4096 bytes */, 1ull << 20);
    check(rejects(write_file(dir, "offset_oob.gguf", w.finish(32, 16)), "offset out of file"),
          "tensor past end of file rejected");
  }
  {
    // Offset+nbytes arithmetic overflow.
    GgufWriter w;
    w.tensor("wrap", {1024}, 0, ~0ull - 128);
    check(rejects(write_file(dir, "offset_wrap.gguf", w.finish(32, 16)), "offset wrap"),
          "offset+nbytes overflow rejected");
  }
}

void test_gguf_counts(const std::string& dir) {
  // #18: counts from the header must be bounded by what the file can possibly hold
  // before they are used for reserve()/loops.
  for (uint64_t n : {1ull << 20, 1ull << 40, ~0ull}) {
    std::string out = "GGUF";
    const uint32_t version = 3;
    out.append(reinterpret_cast<const char*>(&version), 4);
    out.append(reinterpret_cast<const char*>(&n), 8);  // n_tensors
    const uint64_t zero = 0;
    out.append(reinterpret_cast<const char*>(&zero), 8);  // n_kv
    char name[64];
    std::snprintf(name, sizeof(name), "n_tensors_%llu.gguf",
                  static_cast<unsigned long long>(n));
    check(rejects(write_file(dir, name, out), "absurd n_tensors"),
          "absurd n_tensors rejected");
  }
}

void test_gguf_nested_arrays(const std::string& dir) {
  // #19: nested metadata arrays must not recurse without a depth limit (stack
  // overflow).  Depth 16 is fine; 4096 must be rejected.
  {
    GgufWriter w;
    w.kv_nested_arrays("deep", 8);
    try {
      gguf::read(write_file(dir, "arrays_depth8.gguf", w.finish(32)));
      check(true, "moderately nested array accepted");
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL: depth-8 array rejected: %s\n", e.what());
      ++g_failures;
    }
  }
  {
    GgufWriter w;
    w.kv_nested_arrays("deep", 4096);
    check(rejects(write_file(dir, "arrays_depth4096.gguf", w.finish(32)),
                  "4096-deep arrays"),
          "4096-deep nested array rejected");
  }
}

// ------------------------------------------------------------ safetensors
std::string st_file(const std::string& dir, const std::string& name,
                    const std::string& header, size_t data_bytes) {
  std::string out;
  const uint64_t hlen = header.size();
  out.append(reinterpret_cast<const char*>(&hlen), 8);
  out += header;
  out.append(data_bytes, '\0');
  return write_file(dir, name, out);
}

bool st_rejects(const std::string& path) {
  try {
    st::read_file(path);
  } catch (const std::exception&) {
    return true;
  }
  std::fprintf(stderr, "FAIL: accepted malformed safetensors: %s\n", path.c_str());
  return false;
}

void test_safetensors(const std::string& dir) {
  // #14: negative and fractional dimensions / offsets must be rejected, not cast to
  // uint64 (a negative -1 becomes 0xFFFF... and a fractional 1.5 silently truncates).
  check(st_rejects(st_file(dir, "st_neg_dim.st",
                            R"({"a":{"dtype":"F32","shape":[2,-1],"data_offsets":[0,8]}})", 8)),
        "negative shape dimension rejected");
  check(st_rejects(st_file(dir, "st_frac_dim.st",
                            R"({"a":{"dtype":"F32","shape":[2.5],"data_offsets":[0,8]}})", 8)),
        "fractional shape dimension rejected");
  check(st_rejects(st_file(dir, "st_neg_off.st",
                            R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[-8,0]}})", 8)),
        "negative data offset rejected");
  check(st_rejects(st_file(dir, "st_frac_off.st",
                            R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4.5]}})", 8)),
        "fractional data offset rejected");
  // #15: size arithmetic overflow and end < begin.
  check(st_rejects(st_file(dir, "st_overflow.st",
                            R"({"a":{"dtype":"F32","shape":[4294967296,4294967296],
                            "data_offsets":[0,8]}})", 8)),
        "shape product overflow rejected");
  check(st_rejects(st_file(dir, "st_end_lt_begin.st",
                            R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[8,0]}})", 8)),
        "end < begin rejected");
  check(st_rejects(st_file(dir, "st_oob.st",
                            R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,18446744073709551000]}})", 8)),
        "offset past end of file rejected");
  // A valid safetensors header must still be accepted.
  {
    const std::string ok = R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})";
    const auto path = st_file(dir, "st_ok.st", ok, 8);
    try {
      const auto ts = st::read_file(path);
      check(ts.count("a") == 1 && ts.at("a").n_elements() == 2, "valid safetensors accepted");
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL: valid safetensors rejected: %s\n", e.what());
      ++g_failures;
    }
  }
}

// -------------------------------------------------- #13 IR geometry validation
gguf::Value kv_str(const std::string& v) {
  gguf::Value x;
  x.kind = gguf::Value::Kind::STRING;
  x.s = v;
  return x;
}
gguf::Value kv_int(int64_t v) {
  gguf::Value x;
  x.kind = gguf::Value::Kind::INT;
  x.i = v;
  return x;
}

// A minimal llama-style metadata set: n_layer=1, hidden=64, one attention layer.
gguf::Model base_llama_model() {
  gguf::Model m;
  m.path = "synthetic";
  m.kv["general.architecture"] = kv_str("llama");
  m.kv["llama.block_count"] = kv_int(1);
  m.kv["llama.embedding_length"] = kv_int(64);
  m.kv["llama.feed_forward_length"] = kv_int(128);
  m.kv["llama.context_length"] = kv_int(128);
  m.kv["llama.attention.head_count"] = kv_int(4);
  m.kv["llama.attention.head_count_kv"] = kv_int(2);
  m.kv["llama.attention.key_length"] = kv_int(16);
  m.kv["llama.attention.value_length"] = kv_int(16);
  return m;
}

bool ir_throws(const gguf::Model& m, const char* want) {
  try {
    ir::build_from_gguf(m);
  } catch (const std::exception& e) {
    if (std::strstr(e.what(), want) != nullptr) return true;
    std::fprintf(stderr, "FAIL: IR rejected with unexpected message (%s): %s\n", want,
                 e.what());
    return false;
  }
  std::fprintf(stderr, "FAIL: IR accepted bad geometry (%s)\n", want);
  return false;
}

void test_ir_geometry() {
  // #13: GQA head geometry must be integral (n_head % n_head_kv == 0).
  {
    auto m = base_llama_model();
    m.kv["llama.attention.head_count_kv"] = kv_int(3);  // 4 % 3 != 0
    check(ir_throws(m, "not divisible by attention.head_count_kv"), "GQA head divisibility");
  }
  {
    auto m = base_llama_model();
    m.kv["llama.attention.head_count_kv"] = kv_int(8);  // more kv heads than q heads
    check(ir_throws(m, "exceeds attention.head_count"), "GQA kv heads > q heads");
  }
  // #13: gated-delta-net geometry (inner_size divisible by time_step_rank, tsr > 0).
  {
    gguf::Model m;
    m.path = "synthetic";
    m.kv["general.architecture"] = kv_str("qwen35");
    m.kv["qwen35.block_count"] = kv_int(1);
    m.kv["qwen35.embedding_length"] = kv_int(64);
    m.kv["qwen35.feed_forward_length"] = kv_int(128);
    m.kv["qwen35.context_length"] = kv_int(128);
    m.kv["qwen35.attention.head_count"] = kv_int(4);
    m.kv["qwen35.attention.head_count_kv"] = kv_int(2);
    m.kv["qwen35.ssm.conv_kernel"] = kv_int(4);
    m.kv["qwen35.ssm.inner_size"] = kv_int(10);
    m.kv["qwen35.ssm.state_size"] = kv_int(5);
    m.kv["qwen35.ssm.group_count"] = kv_int(2);
    m.kv["qwen35.ssm.time_step_rank"] = kv_int(3);  // 10 % 3 != 0
    check(ir_throws(m, "not divisible by ssm.time_step_rank"), "GDN inner % tsr divisibility");
    m.kv["qwen35.ssm.time_step_rank"] = kv_int(0);
    check(ir_throws(m, "ssm.time_step_rank must be positive"), "GDN tsr > 0");
  }
}

// ============================ v0.1.9 external audit (loader group) ==========
// Windows peak working set without linking psapi (dynamic lookup, Win7+ K32 export).
uint64_t peak_working_set() {
#ifdef _WIN32
  using Fn = BOOL(WINAPI*)(HANDLE, PROCESS_MEMORY_COUNTERS*, DWORD);
  static Fn fn = []() -> Fn {
    HMODULE k = GetModuleHandleW(L"kernel32.dll");
    if (!k) return nullptr;
    return reinterpret_cast<Fn>(GetProcAddress(k, "K32GetProcessMemoryInfo"));
  }();
  PROCESS_MEMORY_COUNTERS pmc{};
  if (!fn || !fn(GetCurrentProcess(), &pmc, static_cast<DWORD>(sizeof(pmc)))) return 0;
  return static_cast<uint64_t>(pmc.PeakWorkingSetSize);
#else
  return 0;
#endif
}

// Write a GGUF kv entry that declares an ARRAY of `n` elements of `elem_type` and then
// (deliberately) provides no payload -- the reader must reject it before allocating.
void kv_array_declared(GgufWriter& w, const std::string& key, uint32_t elem_type,
                       uint64_t n) {
  w.kv_key(key);
  w.u32(9);  // ARRAY
  w.u32(elem_type);
  w.u64(n);
  ++w.n_kv;
}

// #3: a tiny file that declares a huge captured tokenizer string array.  Pre-fix the
// reader called reserve(1e8) (multi-GB) before noticing the file had no such payload.
void test_gguf_string_array_dos(const std::string& dir) {
  const uint64_t huge = 100000000ull;  // old constant cap
  {
    GgufWriter w;
    kv_array_declared(w, "tokenizer.ggml.tokens", 8 /*STRING*/, huge);
    const auto path = write_file(dir, "v019_strarray_tokens.gguf", w.finish(32));
    const uint64_t peak_before = peak_working_set();
    bool threw = false;
    std::string msg;
    try {
      gguf::read(path, {"tokenizer.ggml.tokens"});
    } catch (const std::exception& e) {
      threw = true;
      msg = e.what();
    }
    const uint64_t peak_after = peak_working_set();
    check(threw, "huge captured string array rejected");
    check(msg.find("allowed limit") != std::string::npos,
          "huge captured string array rejected by the allocation bound");
    if (peak_before != 0 && peak_after > peak_before) {
      const uint64_t grown = peak_after - peak_before;
      check(grown < (256ull << 20), "huge string array rejected without GBs of allocation");
    }
  }
  {
    // tokens are capped at 4 MiB entries even if the file could hold more.
    GgufWriter w;
    kv_array_declared(w, "tokenizer.ggml.tokens", 8, (4ull << 20) + 1);
    const auto path = write_file(dir, "v019_strarray_tokens_cap.gguf", w.finish(32));
    std::string msg;
    try {
      gguf::read(path, {"tokenizer.ggml.tokens"});
    } catch (const std::exception& e) {
      msg = e.what();
    }
    check(msg.find("allowed limit") != std::string::npos,
          "tokenizer array cap (4 MiB entries) enforced");
  }
  {
    // Numeric arrays are bounded by the remaining file bytes as well.
    GgufWriter w;
    kv_array_declared(w, "some.numeric.array", 10 /*UINT64*/, 100000000ull);
    const auto path = write_file(dir, "v019_numeric_array.gguf", w.finish(32));
    check(rejects(path, "huge numeric array"), "huge numeric array payload rejected");
  }
}

// #2: a legal split safetensors model (two shards, each tensor at offset 0 of its own
// shard) must not be reported as overlapping.  st::read_file still rejects a real
// within-file overlap.
void test_multishard_overlap(const std::string& dir) {
  namespace fs = std::filesystem;
  const std::string d = (fs::path(dir) / "v019_multishard").string();
  std::error_code ec;
  fs::create_directories(d, ec);
  write_file(d, "config.json",
             R"({"model_type":"llama","num_hidden_layers":1,"hidden_size":8,)"
             R"("intermediate_size":16,"vocab_size":8,"num_attention_heads":2,)"
             R"("num_key_value_heads":2,"max_position_embeddings":128})");
  // Each shard: one BF16 [8, 8] tensor at data_offsets [0, 128] (offset is per-shard).
  st_file(d, "shard-00001.safetensors",
          R"({"model.embed_tokens.weight":{"dtype":"BF16","shape":[8,8],)"
          R"("data_offsets":[0,128]}})",
          128);
  st_file(d, "shard-00002.safetensors",
          R"({"lm_head.weight":{"dtype":"BF16","shape":[8,8],"data_offsets":[0,128]}})",
          128);
  write_file(d, "model.safetensors.index.json",
             R"({"weight_map":{"model.embed_tokens.weight":"shard-00001.safetensors",)"
             R"("lm_head.weight":"shard-00002.safetensors"}})");
  try {
    st::Shards shards = st::load_dir(d);
    check(shards.tensors.size() == 2, "dual-shard model loads both tensors");
    ir::Model m = ir::build_ir_from_hf(d);
    const auto errs = ir::validate(m);
    bool overlap = false;
    for (const auto& e : errs)
      if (e.find("tensor overlap") != std::string::npos) overlap = true;
    check(!overlap, "cross-shard offsets are not reported as tensor overlap");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: legal dual-shard model rejected: %s\n", e.what());
    ++g_failures;
  }
  // A genuine overlap inside one file is still rejected (and now caught in st::read_file).
  check(st_rejects(st_file(dir, "v019_overlap.st",
                            R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},)"
                            R"("b":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}})", 8)),
        "within-file overlapping tensors rejected");
}

// #4: shard paths from model.safetensors.index.json must stay inside the model directory.
void test_shard_path_escape(const std::string& dir) {
  namespace fs = std::filesystem;
  const std::string d = (fs::path(dir) / "v019_escape").string();
  const std::string outside = (fs::path(dir) / "v019_outside").string();
  const std::string sub = (fs::path(d) / "sub").string();
  std::error_code ec;
  fs::create_directories(sub, ec);
  fs::create_directories(outside, ec);
  write_file(d, "config.json", R"({"model_type":"llama","num_hidden_layers":1,"hidden_size":8,)"
                               R"("intermediate_size":16,"vocab_size":8,"num_attention_heads":2,)"
                               R"("num_key_value_heads":2})");
  const std::string hdr = R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})";
  st_file(outside, "outside.safetensors", hdr, 8);
  st_file(sub, "ok.safetensors", hdr, 8);

  auto write_index = [&](const std::string& shard) {
    write_file(d, "model.safetensors.index.json",
               R"({"weight_map":{"a":")" + shard + R"("}})");
  };
  auto load_msg = [&]() {
    try {
      st::load_dir(d);
      return std::string("NO-ERROR");
    } catch (const std::exception& e) {
      return std::string(e.what());
    }
  };
  write_index("../v019_outside/outside.safetensors");
  check(load_msg().find("escapes") != std::string::npos,
        "shard path ../outside rejected");
#ifdef _WIN32
  write_index("C:/Windows/win.ini");
#else
  write_index("/etc/passwd");
#endif
  check(load_msg().find("must be relative") != std::string::npos,
        "absolute shard path rejected");
  write_index("sub/../../v019_outside/outside.safetensors");
  check(load_msg().find("escapes") != std::string::npos,
        "shard path sub/../../outside rejected");
  write_index("sub/ok.safetensors");
  check(load_msg() == "NO-ERROR", "legal sub/dir shard accepted");
}

// #6: shape products in Tensor::n_elements() must not wrap around.
void test_n_elements_overflow() {
  st::Tensor t;
  t.shape = {1ull << 32, 1ull << 32};
  bool threw = false;
  try {
    (void)t.n_elements();
  } catch (const std::exception&) {
    threw = true;
  }
  check(threw, "n_elements overflow rejected");
  st::Tensor ok;
  ok.shape = {2, 3};
  check(ok.n_elements() == 6, "n_elements normal product");
}

// #8: FP8 is not implemented -- say so explicitly, and do not advertise it for AWQ/GPTQ.
void test_fp8_message(const std::string& dir) {
  namespace fs = std::filesystem;
  auto hf_dir = [&](const std::string& name) {
    const std::string d = (fs::path(dir) / name).string();
    std::error_code ec;
    fs::create_directories(d, ec);
    write_file(d, "config.json", R"({"model_type":"llama","num_hidden_layers":1,"hidden_size":8,)"
                                 R"("intermediate_size":16,"vocab_size":8,"num_attention_heads":2,)"
                                 R"("num_key_value_heads":2})");
    return d;
  };
  {
    const std::string d = hf_dir("v019_fp8");
    st_file(d, "model.safetensors",
            R"({"model.embed_tokens.weight":{"dtype":"F8_E4M3","shape":[8,8],)"
            R"("data_offsets":[0,64]}})",
            64);
    std::string msg;
    try {
      ir::build_ir_from_hf(d);
    } catch (const std::exception& e) {
      msg = e.what();
    }
    check(msg.find("FP8") != std::string::npos && msg.find("not implemented") != std::string::npos,
          "FP8 safetensors rejected with an explicit not-implemented error");
  }
  {
    const std::string d = hf_dir("v019_awq");
    st_file(d, "model.safetensors",
            R"({"model.layers.0.self_attn.qweight":{"dtype":"F32","shape":[2],)"
            R"("data_offsets":[0,8]}})",
            8);
    std::string msg;
    try {
      ir::build_ir_from_hf(d);
    } catch (const std::exception& e) {
      msg = e.what();
    }
    check(msg.find("AWQ/GPTQ") != std::string::npos && msg.find("FP8") == std::string::npos,
          "AWQ/GPTQ message no longer advertises FP8");
  }
}

}  // namespace

int main() {
  // Write the malformed files under build/ (the temp dir can be restricted in the
  // sandbox): a fixed relative location keeps the test self-contained.
  std::error_code ec;
  const auto dir = std::filesystem::path("build") / "loader_bounds_tmp";
  std::filesystem::create_directories(dir, ec);
  if (ec) {
    std::fprintf(stderr, "cannot create %s: %s\n", dir.string().c_str(),
                 ec.message().c_str());
    return 2;
  }
  test_gguf_alignment(dir.string());
  test_gguf_dimension_overflow(dir.string());
  test_gguf_counts(dir.string());
  test_gguf_nested_arrays(dir.string());
  test_safetensors(dir.string());
  test_ir_geometry();
  // v0.1.9 external audit (loader group)
  test_gguf_string_array_dos(dir.string());
  test_multishard_overlap(dir.string());
  test_shard_path_escape(dir.string());
  test_n_elements_overflow();
  test_fp8_message(dir.string());
  if (g_failures != 0) {
    std::fprintf(stderr, "test_loader_bounds: %d/%d checks FAILED\n", g_failures, g_checks);
    return 1;
  }
  std::printf("test_loader_bounds: %d checks PASS (malformed GGUF/safetensors rejected, "
              "split-shard models accepted)\n", g_checks);
  return 0;
}
