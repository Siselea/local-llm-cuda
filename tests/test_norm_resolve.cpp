// test_norm_resolve.cpp -- offline unit tests for the final-norm resolver
// (team task t10).
//
// Usage: test_norm_resolve [fixture_gguf]
//   fixture_gguf  optional GGUF file used for the loader-wiring case
//                 (default build/fixtures/tiny_gguf_moe/model.gguf; the case
//                 is skipped when the file is absent, so the test stays
//                 runnable on a bare checkout and on GPU-less CI).
//
// The resolver is header-only and CUDA-free, so everything except the last
// case runs without a GPU or an engine instance.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "engine/gguf.h"
#include "engine/norm_resolve.h"

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s\n", what);
  }
}

template <typename F>
bool run(const char* name, F fn) {
  int before = g_failures;
  fn();
  bool ok = g_failures == before;
  std::printf("  %-26s %s\n", name, ok ? "PASS" : "FAIL");
  return ok;
}

using engine::norm_resolve::Candidate;
using engine::norm_resolve::Resolution;
using engine::norm_resolve::resolve_final_norm;

bool contains(const std::string& hay, const char* needle) {
  return hay.find(needle) != std::string::npos;
}

const uint64_t kHidden = 2048;

void test_priority_order() {
  // Both spellings present -> the GGUF spelling wins, tier 0.
  std::vector<Candidate> av = {{ "output_norm.weight", kHidden },
                               { "model.norm.weight", kHidden },
                               { "blk.0.attn_norm.weight", kHidden }};
  Resolution r = resolve_final_norm(av, kHidden, true);
  check(r.found, "gguf: found");
  check(r.name == "output_norm.weight", "gguf: output_norm.weight wins");
  check(r.tier == 0, "gguf: tier 0");
  check(r.error.empty(), "gguf: no error");
}

void test_second_spelling() {
  // Only the HF spelling present -> accepted as the second candidate.
  std::vector<Candidate> av = {{ "model.norm.weight", kHidden }};
  Resolution r = resolve_final_norm(av, kHidden, true);
  check(r.found && r.name == "model.norm.weight", "gguf: model.norm.weight accepted");
  check(r.tier == 0, "gguf: alias stays tier 0");

  // safetensors order is the mirror image.
  std::vector<Candidate> st = {{ "output_norm.weight", kHidden },
                               { "model.norm.weight", kHidden }};
  Resolution rs = resolve_final_norm(st, kHidden, false);
  check(rs.found && rs.name == "model.norm.weight", "hf: model.norm.weight wins");
}

void test_shape_check_rejects() {
  // qwen4exp-shaped checkpoint: output_norm.weight absent, output_hc_norm
  // is the hyper-connection state norm (4*hidden) and must be rejected.
  std::vector<Candidate> av = {{ "output_hc_norm.weight", 4 * kHidden },
                               { "blk.0.hc_attn_norm.weight", 4 * kHidden },
                               { "blk.0.hc_ffn_norm.weight", 4 * kHidden },
                               { "blk.0.attn_q_norm.weight", 256 },
                               { "token_embd.weight", kHidden },
                               { "output.weight", 255000000ull }};
  Resolution r = resolve_final_norm(av, kHidden, true);
  check(!r.found, "qwen4exp: no final norm");
  check(r.name.empty(), "qwen4exp: no name bound");
  check(contains(r.error, "missing final norm tensor"), "qwen4exp: error kind");
  check(contains(r.error, "hidden=2048"), "qwen4exp: error states hidden size");
  check(contains(r.error, "output_hc_norm.weight (8192 elements)"),
        "qwen4exp: error lists the real norm names");
  check(contains(r.error, "blk.0.hc_attn_norm.weight"), "qwen4exp: error lists layer norms");
  check(!contains(r.error, "token_embd.weight"), "qwen4exp: non-norm names excluded");
  check(!contains(r.error, "output.weight"), "qwen4exp: head excluded");
  check(contains(r.error, "output_norm.weight"), "qwen4exp: error names the candidates");
}

void test_shape_mismatch_falls_through() {
  // First candidate exists but has the wrong size -> second candidate used.
  std::vector<Candidate> av = {{ "output_norm.weight", 4 * kHidden },
                               { "model.norm.weight", kHidden }};
  Resolution r = resolve_final_norm(av, kHidden, true);
  check(r.found && r.name == "model.norm.weight", "mismatch: falls through");
  bool noted = false;
  for (const auto& n : r.notes)
    if (contains(n, "output_norm.weight") && contains(n, "shape check rejected")) noted = true;
  check(noted, "mismatch: rejection is reported");
}

void test_global_fallback() {
  // No priority name at all, but a global norm with the right size exists.
  std::vector<Candidate> av = {{ "final_norm.weight", kHidden },
                               { "blk.0.ffn_norm.weight", kHidden }};
  Resolution r = resolve_final_norm(av, kHidden, true);
  check(r.found && r.name == "final_norm.weight", "fallback: global norm chosen");
  check(r.tier == 1, "fallback: tier 1");

  // The same fallback must be switchable off.
  Resolution off = resolve_final_norm(av, kHidden, true, false);
  check(!off.found, "fallback: disabled by flag");
  check(contains(off.error, "final_norm.weight (2048 elements)"),
        "fallback: disabled error still lists norms");
}

void test_layer_scoped_never_used() {
  // A per-layer norm of exactly `hidden` elements is NOT the final norm.
  std::vector<Candidate> av = {{ "blk.3.ffn_norm.weight", kHidden },
                               { "model.layers.7.post_attention_layernorm.weight", kHidden }};
  Resolution r = resolve_final_norm(av, kHidden, true);
  check(!r.found, "layer-scoped: not bound as final norm");
  check(contains(r.error, "model.layers.7.post_attention_layernorm.weight"),
        "layer-scoped: still listed in the diagnostic");
}

void test_ambiguous_fallback_deterministic() {
  std::vector<Candidate> av = {{ "zeta_norm.weight", kHidden },
                               { "alpha_norm.weight", kHidden }};
  Resolution r1 = resolve_final_norm(av, kHidden, true);
  Resolution r2 = resolve_final_norm(av, kHidden, true);
  check(r1.found && r1.name == "alpha_norm.weight", "ambiguous: lexicographic pick");
  check(r1.name == r2.name && r1.tier == r2.tier, "ambiguous: deterministic");
  bool noted = false;
  for (const auto& n : r1.notes)
    if (contains(n, "ambiguous") && contains(n, "zeta_norm.weight")) noted = true;
  check(noted, "ambiguous: alternatives reported");
}

void test_zero_hidden() {
  std::vector<Candidate> av = {{ "output_norm.weight", 0 }};
  Resolution r = resolve_final_norm(av, 0, true);
  check(!r.found, "hidden=0: fails");
  check(contains(r.error, "hidden == 0"), "hidden=0: says why");
}

// Loader wiring: a real GGUF header must resolve through the same table the
// loader builds (gguf::Model::tensors -> Candidate, hidden from
// `<arch>.embedding_length`).  Header-only parse: no CUDA, no weight upload.
void test_gguf_header_wiring(const char* path) {
  gguf::Model m = gguf::read(path);
  check(m.n_tensors > 0, "gguf: header parsed");
  const std::string arch = m.get_string("general.architecture", "");
  check(!arch.empty(), "gguf: general.architecture present");
  const int64_t hidden = m.get_int(arch + ".embedding_length", 0);
  check(hidden > 0, "gguf: embedding_length present");

  std::vector<Candidate> av;
  av.reserve(m.tensors.size());
  for (const auto& t : m.tensors) av.push_back(Candidate{ t.name, t.n_elements });

  Resolution r = resolve_final_norm(av, static_cast<uint64_t>(hidden), true);
  check(r.found, "gguf wiring: final norm resolved");
  check(r.name == "output_norm.weight", "gguf wiring: output_norm.weight chosen");
  check(r.tier == 0, "gguf wiring: tier 0");
  check(r.n_elements == static_cast<uint64_t>(hidden), "gguf wiring: shape validated");
  // Every layer-scoped norm is rejected by construction (shape check), so the
  // selected name can only be the global one.
  check(engine::norm_resolve::is_global_norm(r.name), "gguf wiring: global tensor");
}

}  // namespace

int main(int argc, char** argv) {
  const char* fixture = argc > 1 ? argv[1] : "build/fixtures/tiny_gguf_moe/model.gguf";
  bool ok = true;
  std::printf("test_norm_resolve\n");
  ok &= run("priority_order", test_priority_order);
  ok &= run("second_spelling", test_second_spelling);
  ok &= run("shape_check_rejects", test_shape_check_rejects);
  ok &= run("shape_mismatch_fallthrough", test_shape_mismatch_falls_through);
  ok &= run("global_fallback", test_global_fallback);
  ok &= run("layer_scoped_never_used", test_layer_scoped_never_used);
  ok &= run("ambiguous_deterministic", test_ambiguous_fallback_deterministic);
  ok &= run("zero_hidden", test_zero_hidden);

  {
    std::FILE* f = std::fopen(fixture, "rb");
    if (!f) {
      std::printf("  %-26s SKIP (no %s)\n", "gguf_header_wiring", fixture);
    } else {
      std::fclose(f);
      ok &= run("gguf_header_wiring", [&]() { test_gguf_header_wiring(fixture); });
    }
  }

  if (!ok) {
    std::printf("test_norm_resolve: FAIL\n");
    return 1;
  }
  std::printf("test_norm_resolve: PASS\n");
  return 0;
}
