// Final-norm tensor resolution for GGUF / safetensors checkpoints.
//
// The loader used to bind the output RMSNorm to a single hard-coded name
// (`output_norm.weight` for GGUF, `model.norm.weight` for safetensors) and
// threw a bare `missing tensor` when a checkpoint used a different spelling
// (e.g. qwen4exp ships `output_hc_norm.weight`).  Resolution is now a
// candidate walk with an explicit, hard-coded priority order and a shape
// check against the model's hidden size: a name is only accepted when the
// tensor really exists AND has `hidden` elements, so a differently-shaped
// norm (hyper-connection state, KV norms, per-layer norms) can never be
// silently bound to the final norm.
//
// Header-only and free of CUDA/GGUF dependencies so the priority order, the
// shape check and the diagnostic text are unit-testable offline
// (tests/test_norm_resolve.cpp).
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace engine {
namespace norm_resolve {

// One tensor visible to the loader at final-norm bind time.
struct Candidate {
  std::string name;
  uint64_t n_elements = 0;
};

struct Resolution {
  bool found = false;
  std::string name;        // selected tensor name (empty when !found)
  int tier = 0;            // 0 = priority list, 1 = shape-validated fallback
  uint64_t n_elements = 0; // element count of the selected tensor
  std::vector<std::string> notes;  // rejected candidates / fallback rationale
  std::string error;       // diagnostic when !found (lists existing *norm* names)
};

// Priority order for the final (output) RMSNorm.  Fixed and container aware:
// GGUF checkpoints spell it `output_norm.weight`, HF/safetensors spell it
// `model.norm.weight`; the other spelling is still accepted as the second
// candidate so a converted checkpoint loads without renaming.
inline std::vector<std::string> final_norm_candidates(bool gguf) {
  if (gguf)
    return {std::string("output_norm.weight"), std::string("model.norm.weight")};
  return {std::string("model.norm.weight"), std::string("output_norm.weight")};
}

inline std::string ascii_lower(const std::string& s) {
  std::string o(s);
  for (char& c : o)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  return o;
}

// Any tensor whose name mentions `norm` (the diagnostic pool).
inline bool name_mentions_norm(const std::string& n) {
  return ascii_lower(n).find("norm") != std::string::npos;
}

inline bool is_layer_scoped(const std::string& n) {
  return n.rfind("blk.", 0) == 0 || n.rfind("model.layers.", 0) == 0;
}

inline bool is_global_norm(const std::string& n) {
  return name_mentions_norm(n) && !is_layer_scoped(n);
}

// Every `*norm*` tensor the checkpoint actually contains, with its element
// count, wrapped for readability (a 40-layer hybrid model lists ~90 names).
inline std::string describe_norm_tensors(const std::vector<Candidate>& available) {
  std::string out;
  size_t listed = 0;
  for (const auto& c : available) {
    if (!name_mentions_norm(c.name)) continue;
    out += (listed % 8 == 0) ? "\n    - " : ", ";
    ++listed;
    out += c.name;
    out += " (";
    out += std::to_string(c.n_elements);
    out += " elements)";
  }
  if (listed == 0) out = " <none: no tensor name contains 'norm'>";
  return out;
}

// Resolve the final norm tensor.
//
// tier 0: walk final_norm_candidates() in order; accept the first one that
//         exists and holds exactly `hidden` elements.
// tier 1: (only when `allow_shape_fallback`) accept a *global* (not
//         blk.N./model.layers.N.) name containing `norm` whose element count
//         is exactly `hidden`; several such names are ambiguous, so the
//         lexicographically first is chosen and every alternative is listed
//         in `notes`.
// Anything else fails with an error that lists the *norm* tensors the
// checkpoint actually contains, so a naming mismatch is diagnosable from the
// message alone.
inline Resolution resolve_final_norm(const std::vector<Candidate>& available,
                                     uint64_t hidden, bool gguf,
                                     bool allow_shape_fallback = true) {
  Resolution r;
  if (hidden == 0) {
    r.error = "internal: final-norm resolution called with hidden == 0";
    return r;
  }
  const std::vector<std::string> prio = final_norm_candidates(gguf);
  for (const std::string& want : prio) {
    const Candidate* hit = nullptr;
    for (const auto& c : available)
      if (c.name == want) hit = &c;
    if (!hit) {
      r.notes.push_back(want + ": absent");
      continue;
    }
    if (hit->n_elements != hidden) {
      r.notes.push_back(want + ": " + std::to_string(hit->n_elements) +
                        " elements != hidden " + std::to_string(hidden) +
                        " (shape check rejected it)");
      continue;
    }
    r.found = true;
    r.name = hit->name;
    r.tier = 0;
    r.n_elements = hit->n_elements;
    return r;
  }

  if (allow_shape_fallback) {
    std::vector<std::string> alts;
    for (const auto& c : available) {
      if (!is_global_norm(c.name)) continue;
      if (c.n_elements != hidden) {
        r.notes.push_back(c.name + ": " + std::to_string(c.n_elements) +
                          " elements != hidden " + std::to_string(hidden) +
                          " (shape check rejected it)");
        continue;
      }
      alts.push_back(c.name);
    }
    std::sort(alts.begin(), alts.end());
    if (!alts.empty()) {
      r.found = true;
      r.name = alts.front();
      r.tier = 1;
      r.n_elements = hidden;
      r.notes.push_back("no priority candidate matched; shape-validated "
                        "global norm fallback used");
      if (alts.size() > 1) {
        std::string amb = "ambiguous: ";
        for (size_t i = 1; i < alts.size(); ++i) {
          if (i > 1) amb += ", ";
          amb += alts[i];
        }
        r.notes.push_back(amb + " also have " + std::to_string(hidden) +
                          " elements");
      }
      return r;
    }
  }

  std::string msg = "missing final norm tensor: none of [";
  for (size_t i = 0; i < prio.size(); ++i) {
    if (i) msg += ", ";
    msg += prio[i];
  }
  msg += "] is usable for hidden=" + std::to_string(hidden);
  msg += "; tensors in this checkpoint whose name contains 'norm': ";
  msg += describe_norm_tensors(available);
  if (allow_shape_fallback)
    msg += " (a shape-validated global *norm* fallback was tried and rejected)";
  r.error = msg;
  return r;
}

}  // namespace norm_resolve
}  // namespace engine
