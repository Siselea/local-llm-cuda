// test_t6_integration.cpp -- wiring checks for team task t6:
//   1) config defaults for the six new flags (kDefs registration),
//   2) config-file override path,
//   3) planner offload plumbing (struct level, no device needed).
// Kernel-level parity/perf lives in test_q4km_kernels; the offload runtime has
// its own test_moe_offload.
#include <cstdio>
#include <fstream>
#include <string>
#include "engine/config.h"
#include "engine/planner.h"

static int failures = 0;
static void check(bool ok, const char* what) {
  std::printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++failures;
}

int main() {
  // 1) Defaults.
  {
    auto& cfg = engine::config::Config::get();
    cfg.ensure_initialized();
    check(cfg.get_bool("q4km_decode") == true, "default q4km_decode=true");
    check(cfg.get_bool("q4km_prefill") == false, "default q4km_prefill=false");
    check(cfg.get_bool("moe_offload") == true, "default moe_offload=true");
    check(cfg.get_int("moe_hot_mb") == 384, "default moe_hot_mb=384");
    check(cfg.get_int("moe_warm_mb") == 192, "default moe_warm_mb=192");
    check(cfg.get_int("moe_prefetch_depth") == 2, "default moe_prefetch_depth=2");
  }
  // 2) File override.
  {
    const std::string path = "build/t6_test_config.ini";
    {
      std::ofstream f(path);
      f << "# t6 test config\nq4km_prefill = true\nmoe_hot_mb = 512\nmoe_offload = false\n";
    }
    auto& cfg = engine::config::Config::get();
    std::string err;
    check(cfg.load_file(path, &err), "load_file ok");
    check(cfg.get_bool("q4km_prefill") == true, "override q4km_prefill=true");
    check(cfg.get_int("moe_hot_mb") == 512, "override moe_hot_mb=512");
    check(cfg.get_bool("moe_offload") == false, "override moe_offload=false");
    check(cfg.get_bool("q4km_decode") == true, "untouched key keeps default");
  }
  // 3) Planner offload plumbing.
  {
    planner::OffloadBudget ob;
    ob.hot_bytes = 384ull << 20;
    ob.warm_bytes = 192ull << 20;
    ob.prefetch_depth = 2;
    check(ob.hot_bytes == (384ull << 20) && ob.warm_bytes == (192ull << 20) && ob.prefetch_depth == 2,
          "OffloadBudget fields");
    planner::OffloadPlan op;
    check(!op.enabled && op.hot_bytes == 0 && op.experts_cached_est == 0, "OffloadPlan defaults");
    planner::PlacementPlan pp;
    check(!pp.offload.enabled, "PlacementPlan.offload defaults");
  }
  std::printf(failures == 0 ? "ALL PASS\n" : "FAILURES: %d\n", failures);
  return failures == 0 ? 0 : 1;
}
