// Property test I11: device-side MoE router (>256 experts) vs a host reference.
//
// Property: for random router logits the device kernel moe_route must select the same
// top-k experts (same set, descending-weight order, same slot_tok) as an independent
// host reference that mirrors the kernel's float math; and the device/host path
// partition must agree with runner::device_route_supported().
//
// History that this test pins down: 5ead6ef added support for models with more than
// 256 experts (+ host-route fallback); 6267417 then replaced the 256-expert cap with a
// dynamic-shared-memory kernel and raised the device limit to the IR expert cap
// (runner.h:23 kMaxDeviceRouteExperts = 4096).  So at HEAD 257/512/1024 experts are
// DEVICE-routed and only >4096 experts fall back to the host router.  This test fails
// if the old 256 cap ever comes back, and it runs the real moe_route kernel over the
// >256 domain (257/512/1024) rather than asserting the stale ">256 => host" claim.
//
// The logits are built as a random permutation with a guaranteed value gap of
// 8/ne - 0.004, so the top-k set is well separated: a difference between the device
// expf and the host exp can never flip a selection by ULP noise.  The host reference
// still recomputes softmax/sigmoid and the top-k scan from the same logits.
//
// Seeds: <exe> [seed]; every configuration derives from one LCG, and a failure prints
// the seed plus the full configuration.  Exit code 1 == failure.
//
// Runtime note: mirrors the runner gate (runner.cpp:4474-4475): the device router is
// only used for n_tokens <= 8, so the trials use n_tokens in {1, 8}.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "engine/cuda.h"
#include "engine/kernels.h"
#include "engine/runner.h"

namespace {

int g_fail = 0, g_checks = 0;
uint32_t g_rng = 0x51D11u;

void check(bool ok, const std::string& what, const std::string& detail = "") {
  ++g_checks;
  if (!ok) {
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s%s%s\n", what.c_str(), detail.empty() ? "" : " ",
                 detail.c_str());
  }
}

uint32_t next_u32() {
  g_rng = g_rng * 1664525u + 1013904223u;
  return g_rng;
}

float next_unit() { return static_cast<float>((next_u32() >> 8) & 0xFFFFu) / 65535.f; }

// Random permutation ranks with a wide value gap: rank r gets 4 - 8*r/ne plus a
// jitter smaller than half the gap.  The planted top-k is the first k ranks, so a
// mismatch means the kernel mis-selected/mis-indexed, not that two probabilities
// were within one ULP.
void make_logits(std::vector<float>& x, int n_tokens, int ne) {
  x.resize(static_cast<size_t>(n_tokens) * ne);
  std::vector<int> perm(ne);
  for (int i = 0; i < ne; ++i) perm[i] = i;
  for (int i = ne - 1; i > 0; --i) {
    const int j = static_cast<int>(next_u32() % static_cast<uint32_t>(i + 1));
    std::swap(perm[i], perm[j]);
  }
  for (int t = 0; t < n_tokens; ++t) {
    for (int r = 0; r < ne; ++r) {
      // jitter < gap/2 even for ne = 1024 (gap 0.0078 -> jitter 0.002).
      const float jitter = 0.002f * next_unit();
      x[static_cast<size_t>(t) * ne + perm[r]] =
          4.f - 8.f * static_cast<float>(r) / static_cast<float>(ne) + jitter;
    }
  }
}

// Host reference: same float math as moe_route (softmax or sigmoid, then a top-k scan
// with a strict '>' and a -1e30 sentinel, ties keeping the lowest index).
void host_topk(const std::vector<float>& logits, int n_tokens, int ne, int topk, int sig,
               int norm, std::vector<int>& exp, std::vector<float>& w) {
  exp.assign(static_cast<size_t>(n_tokens) * topk, -1);
  w.assign(static_cast<size_t>(n_tokens) * topk, 0.f);
  std::vector<float> pr(ne);
  for (int t = 0; t < n_tokens; ++t) {
    const float* row = logits.data() + static_cast<size_t>(t) * ne;
    if (sig) {
      for (int e = 0; e < ne; ++e) pr[e] = 1.f / (1.f + std::exp(-row[e]));
    } else {
      float mx = -1e30f;
      for (int e = 0; e < ne; ++e) mx = std::fmax(mx, row[e]);
      float sum = 0.f;
      for (int e = 0; e < ne; ++e) {
        pr[e] = std::exp(row[e] - mx);
        sum += pr[e];
      }
      for (int e = 0; e < ne; ++e) pr[e] /= sum;
    }
    float wsum = 0.f;
    for (int k = 0; k < topk; ++k) {
      int best = 0;
      float bv = -1e30f;
      for (int e = 0; e < ne; ++e) {
        if (pr[e] > bv) {
          bv = pr[e];
          best = e;
        }
      }
      wsum += bv;
      pr[best] = -1e30f;
      exp[static_cast<size_t>(t) * topk + k] = best;
      w[static_cast<size_t>(t) * topk + k] = bv;
    }
    if (norm && topk > 0) {
      for (int k = 0; k < topk; ++k) w[static_cast<size_t>(t) * topk + k] /=
          (wsum > 0.f ? wsum : 1.f);
    }
  }
}

struct RouteOut {
  std::vector<int> exp, tok;
  std::vector<float> w;
};

// Launch the real moe_route kernel the way runner.cpp:4507-4517 does.
RouteOut run_device(void* fn, const std::vector<float>& logits, int n_tokens, int ne,
                    int topk, int sig, int norm) {
  cuda::Buffer dlogits(logits.size() * 4);
  RouteOut out;
  out.exp.assign(static_cast<size_t>(n_tokens) * topk, -1);
  out.tok.assign(out.exp.size(), -1);
  out.w.assign(out.exp.size(), 0.f);
  cuda::Buffer dexp(out.exp.size() * 4), dtok(out.exp.size() * 4), dw(out.w.size() * 4);
  dlogits.upload(logits.data(), logits.size() * 4);

  void* pl = dlogits.data();
  int nen = ne, tk = topk, sg = sig, nt = norm;
  void* pe = dexp.data();
  void* pt = dtok.data();
  void* pw = dw.data();
  void* args[] = {&pl, &nen, &tk, &sg, &nt, &pe, &pt, &pw};
  cuda::launch(fn, n_tokens, 1, 1, 32, 1, 1, static_cast<size_t>(ne) * sizeof(float), args);
  cuda::sync();

  dexp.download(out.exp.data(), out.exp.size() * 4);
  dtok.download(out.tok.data(), out.tok.size() * 4);
  dw.download(out.w.data(), out.w.size() * 4);
  return out;
}

std::string cfg_tag(int ne, int topk, int sig, int norm, int n_tokens) {
  return "ne=" + std::to_string(ne) + " topk=" + std::to_string(topk) +
         " sigmoid=" + std::to_string(sig) + " norm_topk=" + std::to_string(norm) +
         " n_tokens=" + std::to_string(n_tokens);
}

}  // namespace

int main(int argc, char** argv) {
  uint32_t seed = 0x51D11u;
  if (argc > 1) seed = static_cast<uint32_t>(std::strtoul(argv[1], nullptr, 0));
  g_rng = seed;
  std::printf("test_prop_moe_router seed=0x%08x\n", seed);

  // ---- path partition (the real decision function, not a local copy) ----
  check(runner::kMaxDeviceRouteExperts == 4096,
        "device-route expert limit is the IR expert cap (4096)",
        "kMaxDeviceRouteExperts=" + std::to_string(runner::kMaxDeviceRouteExperts));
  int missing = 0, first_missing = -1;
  for (int n = 1; n <= 4096; ++n) {
    if (!runner::device_route_supported(n)) {
      ++missing;
      if (first_missing < 0) first_missing = n;
    }
  }
  check(missing == 0, "device_route_supported() is true for every n in [1, 4096]",
        "missing=" + std::to_string(missing) +
            " first_missing=" + std::to_string(first_missing));
  check(!runner::device_route_supported(0) && !runner::device_route_supported(-7),
        "expert_count <= 0 is not device-routed");
  check(!runner::device_route_supported(4097) && !runner::device_route_supported(8192),
        "expert_count > 4096 uses the host-route fallback");
  check(runner::device_route_supported(257) && runner::device_route_supported(512) &&
            runner::device_route_supported(1024),
        "257/512/1024 experts are device-routed (6267417 raised the old 256 cap)");

  void* k_route = nullptr;
  try {
    cuda::init();
  } catch (const std::exception& e) {
    std::printf("test_prop_moe_router: SKIPPED (no CUDA device: %s)\n", e.what());
    return 0;
  }
  // The module must outlive this block: unloading it invalidates the CUfunction
  // handles (cuLaunchKernel then fails with CUresult=400).
  std::unique_ptr<cuda::Module> mod_keep;
  try {
    mod_keep = std::make_unique<cuda::Module>(
        cuda::compile_ptx(kernels::kQuantCommon + kernels::kMoeFused, "moe_route_prop"));
    k_route = mod_keep->kernel("moe_route");
  } catch (const std::exception& e) {
    std::printf("test_prop_moe_router: FAILED to compile moe_route: %s\n", e.what());
    return 1;
  }
  if (!k_route) {
    std::printf("test_prop_moe_router: FAILED (moe_route kernel symbol missing)\n");
    return 1;
  }

  // ---- device top-k vs host top-k ----
  const int ne_list[] = {1, 8, 255, 256, 257, 512, 1024};
  int trials = 0, over256_launches = 0, norm_trials = 0, norm_bad = 0;
  for (int ne : ne_list) {
    for (int topk0 : {1, 4, 8}) {
      const int topk = std::min(topk0, ne);
      for (int sig : {0, 1}) {
        for (int norm : {0, 1}) {
          for (int n_tokens : {1, 8}) {
            ++trials;
            if (ne > 256) ++over256_launches;
            std::vector<float> logits;
            make_logits(logits, n_tokens, ne);
            std::vector<int> h_exp;
            std::vector<float> h_w;
            host_topk(logits, n_tokens, ne, topk, sig, norm, h_exp, h_w);
            const RouteOut dev = run_device(k_route, logits, n_tokens, ne, topk, sig, norm);

            const std::string tag = cfg_tag(ne, topk, sig, norm, n_tokens);
            bool same = dev.exp.size() == h_exp.size();
            size_t first_bad = 0;
            float wdiff = 0.f;
            for (size_t i = 0; same && i < h_exp.size(); ++i) {
              const float d = std::fabs(dev.w[i] - h_w[i]);
              if (d > wdiff) wdiff = d;
              const float tol = 2e-5f * std::fmax(1.f, std::fabs(h_w[i]));
              if (dev.exp[i] != h_exp[i] || d > tol) {
                same = false;
                first_bad = i;
              }
            }
            check(same, "device top-k matches host reference", tag);
            if (!same) {
              const size_t i = first_bad;
              std::fprintf(stderr,
                           "  [%s] slot %zu: dev exp=%d w=%.9g host exp=%d w=%.9g\n",
                           tag.c_str(), i, dev.exp[i], dev.w[i], h_exp[i], h_w[i]);
            }
            bool tok_ok = true;
            for (int t = 0; t < n_tokens && tok_ok; ++t) {
              for (int k = 0; k < topk; ++k) {
                if (dev.tok[static_cast<size_t>(t) * topk + k] != t) tok_ok = false;
              }
            }
            check(tok_ok, "slot_tok == token row", tag);
            if (norm) {
              ++norm_trials;
              for (int t = 0; t < n_tokens; ++t) {
                float s = 0.f;
                for (int k = 0; k < topk; ++k) s += dev.w[static_cast<size_t>(t) * topk + k];
                if (std::fabs(s - 1.f) > 1e-4f) ++norm_bad;
              }
            }
          }
        }
      }
    }
  }
  check(norm_trials > 0 && norm_bad == 0, "norm_topk weights sum to 1 per token",
        "bad_rows=" + std::to_string(norm_bad) + "/" + std::to_string(norm_trials));
  std::printf("  trials=%d, device launches over the >256-expert domain=%d\n", trials,
              over256_launches);

  if (g_fail != 0) {
    std::fprintf(stderr, "PROP MOE ROUTER: FAILED (%d/%d checks, seed=0x%08x)\n", g_fail,
                 g_checks, seed);
    return 1;
  }
  std::printf("PROP MOE ROUTER: GREEN (%d checks, seed=0x%08x)\n", g_checks, seed);
  return 0;
}
