// Determinism probe for the batch-forward path used by MTP speculative verification.
//
//   det_probe --model tiny.gguf [--ids 1,2,3] [--repeats 20] [--ctx 64] [--rows 4]
//
// Loads the model once, then for n = 1..rows runs forward(ids[0:n], 0, last_row_only=false)
// `repeats` times with identical inputs and hashes the returned logits bit-for-bit.
// Any hash change across repeats proves a nondeterministic compute/reduction path (the
// MTP verify batch is just such a batched forward).  Prints, per n, the first differing
// hash pair and the max |value| delta when it can locate one.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "engine/config.h"
#include "engine/cuda.h"
#include "engine/runner.h"

namespace {
uint64_t fnv1a(const void* data, size_t bytes) {
  const unsigned char* p = static_cast<const unsigned char*>(data);
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < bytes; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}
std::vector<int> parse_ids(const std::string& s) {
  std::vector<int> ids;
  size_t p = 0;
  while (p < s.size()) {
    size_t q = s.find(',', p);
    if (q == std::string::npos) q = s.size();
    ids.push_back(std::atoi(s.substr(p, q - p).c_str()));
    p = q + 1;
  }
  return ids;
}
runner::Container detect_container(const std::string& path) {
  std::error_code ec;
  if (std::filesystem::is_directory(path, ec)) return runner::Container::Safetensors;
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (f) {
    char magic[4] = {0, 0, 0, 0};
    const size_t got = std::fread(magic, 1, 4, f);
    std::fclose(f);
    if (got == 4 && std::memcmp(magic, "GGUF", 4) == 0) return runner::Container::Gguf;
    return runner::Container::Safetensors;
  }
  return path.find(".gguf") != std::string::npos ? runner::Container::Gguf
                                                 : runner::Container::Safetensors;
}
}  // namespace

int main(int argc, char** argv) {
  engine::config::Config& cfg = engine::config::Config::get();
  std::string model, ids_opt = "1,2,3,4,5,6,7,8";
  int repeats = 20, ctx = 64, rows = 4;
  std::vector<std::string> filtered;
  filtered.push_back(argv[0]);
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&](const char* what) -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + what);
      return argv[++i];
    };
    if (a == "--model") model = need("--model");
    else if (a == "--ids") ids_opt = need("--ids");
    else if (a == "--repeats") repeats = std::atoi(need("--repeats").c_str());
    else if (a == "--ctx") ctx = std::atoi(need("--ctx").c_str());
    else if (a == "--rows") rows = std::atoi(need("--rows").c_str());
    else filtered.push_back(a);
  }
  std::vector<char*> cargv;
  for (auto& s : filtered) cargv.push_back(const_cast<char*>(s.c_str()));
  std::vector<std::string> positional, unparsed;
  std::string cfg_err;
  if (!cfg.parse_command_line(static_cast<int>(cargv.size()), cargv.data(), 1, &positional,
                              &unparsed, &cfg_err)) {
    std::fprintf(stderr, "config error: %s\n", cfg_err.c_str());
    return 2;
  }
  if (model.empty() && !positional.empty()) model = positional[0];
  if (model.empty()) {
    std::fprintf(stderr, "missing --model\n");
    return 2;
  }
  try {
    runner::DenseRunner r(model, ctx, detect_container(model));
    const std::vector<int> ids = parse_ids(ids_opt);
    if (static_cast<int>(ids.size()) < rows) {
      std::fprintf(stderr, "need at least %d --ids\n", rows);
      return 2;
    }
    // warm up lazy initialisation
    (void)r.forward({ids[0]}, 0, true);
    cuda::sync();
    int nondet = 0;
    for (int n = 1; n <= rows; ++n) {
      std::vector<int> part(ids.begin(), ids.begin() + n);
      std::vector<float> ref;
      std::vector<uint64_t> hashes;
      bool differs = false;
      int first_bad_rep = -1;
      size_t first_bad_pos = 0;
      double max_delta = 0.0;
      for (int rep = 0; rep < repeats; ++rep) {
        std::vector<float> out = r.forward(part, 0, /*last_row_only=*/false);
        uint64_t h = fnv1a(out.data(), out.size() * sizeof(float));
        hashes.push_back(h);
        if (rep == 0) {
          ref = out;
        } else if (out.size() != ref.size()) {
          differs = true;
          if (first_bad_rep < 0) first_bad_rep = rep;
        } else {
          size_t bad = out.size();
          double md = 0.0;
          for (size_t i = 0; i < out.size(); ++i) {
            if (out[i] != ref[i]) {
              if (bad == out.size()) bad = i;
              const double d = std::fabs(static_cast<double>(out[i]) - ref[i]);
              if (d > md) md = d;
            }
          }
          if (bad != out.size()) {
            differs = true;
            if (first_bad_rep < 0) {
              first_bad_rep = rep;
              first_bad_pos = bad;
            }
            if (md > max_delta) max_delta = md;
          }
        }
      }
      std::printf("[det] n=%d repeats=%d %s", n, repeats, differs ? "NONDETERMINISTIC" : "deterministic");
      if (differs) {
        ++nondet;
        std::printf(" first_diff_rep=%d pos=%zu max_delta=%.3e", first_bad_rep, first_bad_pos,
                    max_delta);
      }
      std::printf(" hash0=%016llx\n", static_cast<unsigned long long>(hashes.front()));
      std::fflush(stdout);
    }
    std::printf("[det] RESULT %s (%d/%d sizes nondeterministic)\n",
                nondet ? "NONDETERMINISTIC" : "deterministic", nondet, rows);
    return nondet ? 1 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 2;
  }
}
