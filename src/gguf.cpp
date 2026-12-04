#include "engine/gguf.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace gguf {

namespace {

struct TypeEntry { uint32_t id; TypeInfo info; };

const TypeEntry kTypes[] = {
    {0, {"F32", 1, 4}},        {1, {"F16", 1, 2}},        {2, {"Q4_0", 32, 18}},
    {3, {"Q4_1", 32, 20}},     {6, {"Q5_0", 32, 22}},     {7, {"Q5_1", 32, 24}},
    {8, {"Q8_0", 32, 34}},     {9, {"Q8_1", 32, 36}},     {10, {"Q2_K", 256, 84}},
    {11, {"Q3_K", 256, 110}},  {12, {"Q4_K", 256, 144}},  {13, {"Q5_K", 256, 176}},
    {14, {"Q6_K", 256, 210}},  {15, {"Q8_K", 256, 292}},  {16, {"IQ2_XXS", 256, 66}},
    {17, {"IQ2_XS", 256, 74}}, {18, {"IQ3_XXS", 256, 98}},
    {19, {"IQ1_S", 256, 50}},  {20, {"IQ4_NL", 32, 18}},  {21, {"IQ3_S", 256, 110}},
    {22, {"IQ2_S", 256, 82}},  {23, {"IQ4_XS", 256, 136}},
    {24, {"I8", 1, 1}},        {25, {"I16", 1, 2}},       {26, {"I32", 1, 4}},
    {27, {"I64", 1, 8}},       {28, {"F64", 1, 8}},       {29, {"IQ1_M", 256, 56}},
    {30, {"BF16", 1, 2}},      {34, {"TQ1_0", 256, 54}},  {35, {"TQ2_0", 256, 66}},
};

class Reader {
 public:
  explicit Reader(const std::string& path) : in_(path, std::ios::binary) {
    if (!in_) throw std::runtime_error("cannot open " + path);
    in_.seekg(0, std::ios::end);
    size_ = static_cast<uint64_t>(in_.tellg());
    in_.seekg(0, std::ios::beg);
  }

  uint64_t size() const { return size_; }
  uint64_t tell() { return static_cast<uint64_t>(in_.tellg()); }
  void seek(uint64_t pos) { in_.seekg(static_cast<std::streamoff>(pos)); }

  void read_raw(void* dst, size_t n) {
    in_.read(static_cast<char*>(dst), static_cast<std::streamsize>(n));
    if (!in_ || static_cast<size_t>(in_.gcount()) != n)
      throw std::runtime_error("unexpected end of file at offset " + std::to_string(tell()));
  }

  template <typename T>
  T get() {
    T v{};
    read_raw(&v, sizeof(T));
    return v;
  }

  std::string str() {
    uint64_t n = get<uint64_t>();
    if (n > size_) throw std::runtime_error("string length exceeds file size");
    std::string s(n, '\0');
    if (n) read_raw(&s[0], n);
    return s;
  }

  void skip(uint64_t n) { seek(tell() + n); }

 private:
  std::ifstream in_;
  uint64_t size_ = 0;
};

Value read_value(Reader& r, uint32_t vtype, bool capture, int depth, uint64_t max_strings);

// Nested metadata arrays are attacker-controlled recursion: bound the depth the same
// way the JSON parser bounds nesting (v0.1.6).  Real GGUFs nest at most a couple of
// levels (per-layer arrays of arrays).
constexpr int kMaxArrayDepth = 16;

// #3: captured string arrays (tokenizer tokens/merges) are bounded before any allocation:
// every entry costs a std::string header plus payload, so a tiny file declaring a huge
// array used to make reserve() allocate GBs before the first EOF.  Real tokenizers stay
// far below these caps (tokens are bounded by the vocabulary, merges by the BPE table).
constexpr uint64_t kMaxCapturedTokens = 4ull << 20;   // tokenizer.ggml.tokens
constexpr uint64_t kMaxCapturedStrings = 8ull << 20;  // tokenizer.ggml.merges / others

Value read_array(Reader& r, bool capture, int depth, uint64_t max_strings) {
  Value v;
  v.kind = Value::Kind::ARRAY;
  if (depth > kMaxArrayDepth)
    throw std::runtime_error("metadata arrays nested deeper than " +
                             std::to_string(kMaxArrayDepth) + " levels");
  v.array_elem_type = r.get<uint32_t>();
  v.array_len = r.get<uint64_t>();
  if (v.array_len > 100000000ull) throw std::runtime_error("implausible array length");
  // Small numeric arrays are kept: model geometry metadata (per-layer head
  // counts, sliding-window patterns, per-layer rope dims...) lives there and the
  // IR derives per-layer behaviour from it.  String/array payloads of weights are
  // still skipped unless the tokenizer asked for them, so parsing stays cheap.
  const int et = static_cast<int>(v.array_elem_type);
  const bool numeric = (et <= 7) || (et >= 10 && et <= 12);
  const bool auto_capture = numeric && v.array_len <= 4096;
  auto take_bytes = [&](uint64_t bytes) {
    // #18/#3: an array length is only bounded by a constant so far; also require the
    // payload to fit in the *remaining* file bytes before materialising it (1e8 u64 =
    // 800 MB otherwise).
    const uint64_t remaining = r.size() > r.tell() ? r.size() - r.tell() : 0;
    if (bytes > remaining) throw std::runtime_error("array payload larger than file");
    if (capture || auto_capture) {
      v.raw.resize(static_cast<size_t>(bytes));
      if (bytes) r.read_raw(v.raw.data(), static_cast<size_t>(bytes));
    } else {
      r.skip(bytes);
    }
  };
  switch (static_cast<ValueType>(v.array_elem_type)) {
    case ValueType::UINT8:
    case ValueType::INT8:
    case ValueType::BOOL:
      take_bytes(v.array_len);
      break;
    case ValueType::UINT16:
    case ValueType::INT16:
      take_bytes(v.array_len * 2);
      break;
    case ValueType::UINT32:
    case ValueType::INT32:
    case ValueType::FLOAT32:
      take_bytes(v.array_len * 4);
      break;
    case ValueType::UINT64:
    case ValueType::INT64:
    case ValueType::FLOAT64:
      take_bytes(v.array_len * 8);
      break;
    case ValueType::STRING:
      if (capture) {
        // #3: every string needs at least its 8-byte length prefix, so the file size is a
        // hard upper bound on the entry count; the tokenizer caps bound it further.  Only
        // after both checks is it safe to reserve().
        const uint64_t remaining = r.size() > r.tell() ? r.size() - r.tell() : 0;
        const uint64_t by_file = remaining / 8;
        const uint64_t limit = by_file < max_strings ? by_file : max_strings;
        if (v.array_len > limit)
          throw std::runtime_error(
              "string array length " + std::to_string(v.array_len) +
              " exceeds the allowed limit (" + std::to_string(limit) +
              ": remaining file bytes / tokenizer cap)");
        v.strs.reserve(static_cast<size_t>(v.array_len));
        for (uint64_t i = 0; i < v.array_len; ++i) v.strs.push_back(r.str());
      } else {
        for (uint64_t i = 0; i < v.array_len; ++i) r.str();
      }
      break;
    case ValueType::ARRAY:
      for (uint64_t i = 0; i < v.array_len; ++i)
        read_array(r, /*capture=*/false, depth + 1, max_strings);
      break;
    default:
      throw std::runtime_error("bad array element type");
  }
  return v;
}

Value read_value(Reader& r, uint32_t vtype, bool capture, int depth,
                 uint64_t max_strings) {
  Value v;
  switch (static_cast<ValueType>(vtype)) {
    case ValueType::UINT8: v.kind = Value::Kind::INT; v.i = r.get<uint8_t>(); break;
    case ValueType::INT8: v.kind = Value::Kind::INT; v.i = r.get<int8_t>(); break;
    case ValueType::UINT16: v.kind = Value::Kind::INT; v.i = r.get<uint16_t>(); break;
    case ValueType::INT16: v.kind = Value::Kind::INT; v.i = r.get<int16_t>(); break;
    case ValueType::UINT32: v.kind = Value::Kind::INT; v.i = r.get<uint32_t>(); break;
    case ValueType::INT32: v.kind = Value::Kind::INT; v.i = r.get<int32_t>(); break;
    case ValueType::FLOAT32: v.kind = Value::Kind::FLOAT; v.f = r.get<float>(); break;
    case ValueType::BOOL: v.kind = Value::Kind::BOOL; v.b = r.get<uint8_t>() != 0; break;
    case ValueType::STRING: v.kind = Value::Kind::STRING; v.s = r.str(); break;
    case ValueType::ARRAY: return read_array(r, capture, depth + 1, max_strings);
    case ValueType::UINT64: v.kind = Value::Kind::INT; v.i = static_cast<int64_t>(r.get<uint64_t>()); break;
    case ValueType::INT64: v.kind = Value::Kind::INT; v.i = r.get<int64_t>(); break;
    case ValueType::FLOAT64: v.kind = Value::Kind::FLOAT; v.f = r.get<double>(); break;
    default: throw std::runtime_error("unknown gguf value type " + std::to_string(vtype));
  }
  return v;
}

}  // namespace

const TypeInfo* type_info(uint32_t type_id) {
  for (const auto& e : kTypes)
    if (e.id == type_id) return &e.info;
  return nullptr;
}

int64_t Model::get_int(const std::string& key, int64_t fallback) const {
  auto it = kv.find(key);
  if (it == kv.end()) return fallback;
  if (it->second.kind == Value::Kind::INT) return it->second.i;
  if (it->second.kind == Value::Kind::BOOL) return it->second.b ? 1 : 0;
  return fallback;
}

double Model::get_float(const std::string& key, double fallback) const {
  auto it = kv.find(key);
  if (it == kv.end()) return fallback;
  if (it->second.kind == Value::Kind::FLOAT) return it->second.f;
  if (it->second.kind == Value::Kind::INT) return static_cast<double>(it->second.i);
  return fallback;
}

std::string Model::get_string(const std::string& key, const std::string& fallback) const {
  auto it = kv.find(key);
  if (it == kv.end() || it->second.kind != Value::Kind::STRING) return fallback;
  return it->second.s;
}

bool Model::get_bool(const std::string& key, bool fallback) const {
  auto it = kv.find(key);
  if (it == kv.end()) return fallback;
  if (it->second.kind == Value::Kind::BOOL) return it->second.b;
  return fallback;
}

uint64_t Model::array_len(const std::string& key) const {
  auto it = kv.find(key);
  if (it == kv.end() || it->second.kind != Value::Kind::ARRAY) return 0;
  return it->second.array_len;
}

int64_t Value::num_at(size_t idx) const {
  if (idx >= static_cast<size_t>(array_len) || raw.empty()) return 0;
  const unsigned char* p = raw.data();
  switch (static_cast<ValueType>(array_elem_type)) {
    case ValueType::UINT8: return p[idx];
    case ValueType::INT8: return static_cast<int8_t>(p[idx]);
    case ValueType::BOOL: return p[idx] != 0 ? 1 : 0;
    case ValueType::UINT16: { uint16_t v; std::memcpy(&v, p + idx * 2, 2); return v; }
    case ValueType::INT16: { int16_t v; std::memcpy(&v, p + idx * 2, 2); return v; }
    case ValueType::UINT32: { uint32_t v; std::memcpy(&v, p + idx * 4, 4); return v; }
    case ValueType::INT32: { int32_t v; std::memcpy(&v, p + idx * 4, 4); return v; }
    case ValueType::UINT64: {
      uint64_t v; std::memcpy(&v, p + idx * 8, 8);
      return static_cast<int64_t>(v);
    }
    case ValueType::INT64: { int64_t v; std::memcpy(&v, p + idx * 8, 8); return v; }
    case ValueType::FLOAT32: {
      float v; std::memcpy(&v, p + idx * 4, 4);
      return static_cast<int64_t>(v);
    }
    case ValueType::FLOAT64: {
      double v; std::memcpy(&v, p + idx * 8, 8);
      return static_cast<int64_t>(v);
    }
    default: return 0;
  }
}

std::vector<int64_t> Model::get_int_array(const std::string& key) const {
  std::vector<int64_t> out;
  auto it = kv.find(key);
  if (it == kv.end() || it->second.kind != Value::Kind::ARRAY) return out;
  const Value& v = it->second;
  const int et = static_cast<int>(v.array_elem_type);
  if ((et > 7 && (et < 10 || et > 12))) return out;   // STRING/ARRAY: not numeric
  if (v.raw.empty()) return out;
  out.reserve(static_cast<size_t>(v.array_len));
  for (uint64_t i = 0; i < v.array_len; ++i) out.push_back(v.num_at(static_cast<size_t>(i)));
  return out;
}

bool Model::is_array(const std::string& key) const {
  auto it = kv.find(key);
  return it != kv.end() && it->second.kind == Value::Kind::ARRAY;
}

Model read(const std::string& path) {
  static const std::vector<std::string> kNoCapture;
  return read(path, kNoCapture);
}

Model read(const std::string& path, const std::vector<std::string>& capture_keys) {
  Reader r(path);
  Model m;
  m.path = path;
  m.file_size = r.size();

  uint32_t magic = r.get<uint32_t>();
  if (magic != MAGIC) throw std::runtime_error("bad GGUF magic");
  m.version = r.get<uint32_t>();
  if (m.version != 2 && m.version != 3)
    throw std::runtime_error("unsupported GGUF version " + std::to_string(m.version));
  m.n_tensors = r.get<uint64_t>();
  m.n_kv = r.get<uint64_t>();
  // #18: both counts come straight from the file.  Every metadata entry / tensor record
  // occupies at least a few bytes, so a count larger than the file could possibly hold is
  // corrupt.  Reject before reserve() (a bogus n_tensors = 2^60 used to attempt a
  // multi-exabyte allocation).  The constants are deliberately loose (>= the smallest
  // legal encoding) so real models are never rejected.
  constexpr uint64_t kMinTensorRecordBytes = 24;  // name len/name + dims + type + offset
  constexpr uint64_t kMinKvRecordBytes = 16;      // key len/key + type + smallest value
  if (m.n_tensors > m.file_size / kMinTensorRecordBytes + 1)
    throw std::runtime_error("implausible n_tensors " + std::to_string(m.n_tensors) +
                             " for a " + std::to_string(m.file_size) + " byte file");
  if (m.n_kv > m.file_size / kMinKvRecordBytes + 1)
    throw std::runtime_error("implausible n_kv " + std::to_string(m.n_kv) + " for a " +
                             std::to_string(m.file_size) + " byte file");

  // Sorted capture list -> binary search, no allocation per metadata key.
  std::vector<std::string> capture = capture_keys;
  std::sort(capture.begin(), capture.end());
  for (uint64_t i = 0; i < m.n_kv; ++i) {
    std::string key = r.str();
    uint32_t vtype = r.get<uint32_t>();
    const bool want_capture =
        !capture.empty() && std::binary_search(capture.begin(), capture.end(), key);
    // #3: realistic per-key caps so a hostile header cannot ask for billions of strings.
    const uint64_t max_strings =
        key == "tokenizer.ggml.tokens" ? kMaxCapturedTokens : kMaxCapturedStrings;
    m.kv.emplace(std::move(key), read_value(r, vtype, want_capture, /*depth=*/0,
                                             want_capture ? max_strings : 0));
  }

  m.tensors.reserve(static_cast<size_t>(m.n_tensors));
  for (uint64_t i = 0; i < m.n_tensors; ++i) {
    TensorInfo t;
    t.name = r.str();
    uint32_t n_dims = r.get<uint32_t>();
    if (n_dims > 8) throw std::runtime_error("implausible n_dims for " + t.name);
    std::vector<uint64_t> dims(n_dims);
    for (auto& d : dims) d = r.get<uint64_t>();
    t.type_id = r.get<uint32_t>();
    t.offset = r.get<uint64_t>();

    const TypeInfo* ti = type_info(t.type_id);
    if (!ti) throw std::runtime_error("tensor " + t.name + ": unsupported type id " +
                                      std::to_string(t.type_id));
    t.type_name = ti->name;
    t.shape.assign(dims.rbegin(), dims.rend());
    // #9: the dimension product and the byte size are attacker-controlled arithmetic;
    // check every step so nothing wraps around (a wrapped n_elements made a impossible
    // tensor look small/empty and later reads ran past the buffer).
    t.n_elements = 1;
    for (auto d : dims) {
      if (d == 0) throw std::runtime_error("tensor " + t.name + ": zero dimension");
      if (t.n_elements > std::numeric_limits<uint64_t>::max() / d)
        throw std::runtime_error("tensor " + t.name + ": dimension product overflow");
      t.n_elements *= d;
    }
    if (ti->block > 1 && t.n_elements % static_cast<uint64_t>(ti->block) != 0)
      throw std::runtime_error("tensor " + t.name + ": element count not divisible by block");
    const uint64_t n_blocks = t.n_elements / static_cast<uint64_t>(ti->block);
    if (n_blocks > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(ti->bytes))
      throw std::runtime_error("tensor " + t.name + ": byte size overflow");
    t.nbytes = n_blocks * static_cast<uint64_t>(ti->bytes);
    m.tensors.push_back(std::move(t));
  }

  // #8: the alignment is attacker-controlled metadata.  A value that does not fit the
  // uint32 member (e.g. 2^32) used to truncate to zero and the data-offset computation
  // below then divided by zero (SIGFPE).  Require a power of two of sane size.
  int64_t align = m.get_int("general.alignment", 32);
  if (align <= 0 || align > (1ll << 26) || (align & (align - 1)) != 0)
    throw std::runtime_error("bad general.alignment " + std::to_string(align) +
                             " (must be a power of two in [1, 64 MiB])");
  m.alignment = static_cast<uint32_t>(align);
  const uint64_t pos = r.tell();
  const uint64_t pad = (m.alignment - (pos % m.alignment)) % m.alignment;
  if (pos > std::numeric_limits<uint64_t>::max() - pad)
    throw std::runtime_error("data offset overflow");
  m.data_offset = pos + pad;
  if (m.data_offset > m.file_size)
    throw std::runtime_error("tensor data offset past end of file");
  // Every tensor must lie inside the file: offset + nbytes is untrusted arithmetic.
  const uint64_t avail = m.file_size - m.data_offset;
  for (const auto& t : m.tensors) {
    if (t.offset > avail || t.nbytes > avail - t.offset)
      throw std::runtime_error("tensor " + t.name + " extends past end of file");
  }
  return m;
}

}  // namespace gguf
