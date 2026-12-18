// test_ges_core.cpp — unit tests for the GES — GPU Energy Super pure-logic
// core (workload profiler, compute estimator, credit scheduler, feedback
// controller).  No GPU, no NVML, no config: every case is deterministic.
//
// Build:  bash build.sh test_ges_core.exe   (or the single-file form below)
//   python -m ziglang c++ -mcpu=x86_64_v3 -std=c++17 -O2 -Wall -Iinclude \
//       src/ges.cpp tests/test_ges_core.cpp -o build/test_ges_core.exe
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "engine/ges.h"

namespace {

int g_failures = 0;
int g_checks = 0;

bool check(bool ok, const char* what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s\n", what);
  }
  return ok;
}

template <typename F>
bool run(const char* name, F fn) {
  int before = g_failures;
  fn();
  const bool ok = g_failures == before;
  std::printf("  %-34s %s\n", name, ok ? "PASS" : "FAIL");
  return ok;
}

using namespace ges;

Hardware hw_default() {
  Hardware h;
  h.sm_count = 28;
  h.max_ctas_per_sm = 8;  // cta_capacity = 224
  h.dram_bw_gbps = 360.0;
  h.power_limit_w = 170.0;
  return h;
}

LayerWorkload make_wl(const std::vector<int>& slot_expert, int n_experts, int tiles,
                      int inter = 512, int hidden = 2048) {
  LayerWorkload wl;
  wl.layer = 1;
  wl.n_experts = n_experts;
  wl.n_slots = static_cast<int>(slot_expert.size());
  wl.slot_expert = slot_expert.data();
  wl.hidden = hidden;
  wl.inter = inter;
  wl.tiles = tiles;
  wl.quant_bits = 4;
  return wl;
}

// ---------------------------------------------------------------------------
void test_mode_parse() {
  Mode m = Mode::Off;
  check(parse_mode("performance", &m) && m == Mode::Performance, "parse performance");
  check(parse_mode("BALANCED", &m) && m == Mode::Balanced, "parse BALANCED (case)");
  check(parse_mode("energy", &m) && m == Mode::Energy, "parse energy");
  check(parse_mode("off", &m) && m == Mode::Off, "parse off");
  check(!parse_mode("turbo", &m), "reject unknown mode");
  check(std::strcmp(mode_name(Mode::Balanced), "balanced") == 0, "mode_name");
  check(std::strcmp(mode_name(Mode::Energy), "energy") == 0, "mode_name energy");
}

void test_estimator() {
  Hardware hw = hw_default();
  const Estimate e = estimate_work(1, 2048, 512, 4, hw);
  check(e.tiles == 64, "tiles = ceil(512/8) = 64");
  check(std::fabs(e.flops - 6.0 * 2048 * 512) < 1e-3, "flops = 6*hidden*inter*tokens");
  check(std::fabs(e.weight_bytes - 3.0 * 2048 * 512 * 0.5) < 1e-3,
        "weight bytes = 3*hidden*inter*quant_bits/8");
  check(e.act_bytes > 0.0 && e.bytes > e.weight_bytes, "activation bytes included");
  check(std::fabs(e.ai - e.flops / e.bytes) < 1e-6, "ai = flops / bytes");

  const Estimate e2 = estimate_work(8, 2048, 512, 4, hw);
  check(std::fabs(e2.flops - 8.0 * e.flops) < 1e-3, "flops scales with tokens");
  check(e2.ai > e.ai, "more tokens -> larger arithmetic intensity");

  const Estimate z = estimate_work(0, 2048, 512, 4, hw);
  check(z.flops == 0.0 && z.tokens == 0, "zero tokens -> zero flops");
  check(z.tiles == 64, "zero tokens still reports tiles");

  const Estimate odd = estimate_work(1, 100, 9, 4, hw);
  check(odd.tiles == 2, "tiles rounds up: ceil(9/8)=2");

  Hardware fast = hw;
  fast.fp32_gflops = 100000.0;
  fast.dram_bw_gbps = 100.0;  // ridge 1000 flops/byte -> memory bound
  const Estimate m = estimate_work(1, 2048, 512, 4, fast);
  check(m.memory_bound, "ridge point classifies memory bound");
  fast.fp32_gflops = 1.0;  // ridge 0.01 -> compute bound
  check(!estimate_work(1, 2048, 512, 4, fast).memory_bound, "low ridge -> compute bound");
}

void test_profiler() {
  Hardware hw = hw_default();
  Profiler p(4);
  p.record(0, 2, 1, 2048, 512, 4, hw, 32, 0.4, 1);
  p.record(1, 2, 3, 2048, 512, 4, hw, 16, 0.8, 3);
  p.record(1, 0, 2, 2048, 512, 4, hw, 64, 0.2, 2);
  check(p.total_calls() == 3, "profiler calls");
  check(p.total_tokens() == 6, "profiler tokens 1+3+2");
  const ExpertRecord& r2 = p.record_of(2);
  check(r2.calls == 2 && r2.tokens == 4, "expert 2 aggregated");
  check(r2.last_tokens == 3 && r2.last_budget == 16, "expert 2 last record");
  check(std::fabs(r2.budget_ctas - (32.0 + 16.0 * 3)) < 1e-6, "budget-ctas accumulates slot budgets");
  check(p.top_expert() == 2, "top expert = 2 (4 tokens)");
  const ExpertRecord& r3 = p.record_of(3);
  check(r3.calls == 0 && r3.tokens == 0, "unused expert is zero");
  p.reset(2);
  check(p.total_calls() == 0 && p.n_experts() == 2, "profiler reset");
}

void test_scheduler_performance_full() {
  Scheduler s;
  SchedulerConfig cfg;
  cfg.mode = Mode::Performance;
  cfg.hw = hw_default();
  s.configure(cfg);
  const std::vector<int> se = {3, 5, 7, 9, 11, 13, 15, 17};
  LayerWorkload wl = make_wl(se, 256, 64);
  const Allocation a = s.schedule(wl);
  check(a.slot_budget.size() == 8, "performance: 8 slots");
  bool all_full = true;
  for (int b : a.slot_budget) all_full = all_full && b == 64;
  check(all_full, "performance: every slot gets the full 64 CTAs");
  check(a.credit_total == 512 && a.total_ctas == 512, "performance: credit = 8*64 = 512");
  check(a.credit_unused == 0, "performance: no unused credit");
}

void test_scheduler_balanced_pool() {
  Scheduler s;
  SchedulerConfig cfg;
  cfg.mode = Mode::Balanced;
  cfg.hw = hw_default();
  s.configure(cfg);
  const std::vector<int> se = {3, 5, 7, 9, 11, 13, 15, 17};
  LayerWorkload wl = make_wl(se, 256, 64);
  const Allocation a = s.schedule(wl);
  check(a.credit_total == 224, "balanced: credit pool = 28 SM * 8 = 224");
  check(a.total_ctas == 224, "balanced: all credits placed");
  bool all_eq = true;
  for (int b : a.slot_budget) all_eq = all_eq && (b == 28);
  check(all_eq, "balanced: equal demand -> equal 28 CTAs per slot");

  // fewer slots than the pool: policy raises the cap to n_slots*tiles when smaller
  const std::vector<int> se2 = {1, 2};
  LayerWorkload wl2 = make_wl(se2, 4, 64);
  const Allocation a2 = s.schedule(wl2);
  check(a2.credit_total == 128, "balanced: min(full=128, capacity=224) = 128");
}

void test_scheduler_conservation_and_determinism() {
  Scheduler s;
  SchedulerConfig cfg;
  cfg.mode = Mode::Balanced;
  cfg.hw = hw_default();
  s.configure(cfg);
  // 5 slots: expert 10 has 3 slots, expert 20 has 2 slots.
  const std::vector<int> se = {10, 10, 10, 20, 20};
  LayerWorkload wl = make_wl(se, 32, 16);
  const int overrides[] = {0, 5, 6, 7, 12, 40, 80, 100000};
  bool ok = true;
  for (int ov : overrides) {
    s.set_credit_override(ov);
    const Allocation a = s.schedule(wl);
    int sum = 0;
    for (size_t i = 0; i < a.slot_budget.size(); ++i) {
      const int b = a.slot_budget[i];
      sum += b;
      ok = ok && b >= 1 && b <= 16;
    }
    const int64_t full = 5LL * 16;
    int64_t C = ov > 0 ? ov : s.policy_credit(5, 16);
    if (C < 5) C = 5;
    if (C > full) C = full;
    ok = ok && (a.credit_total == C);
    ok = ok && (sum == a.total_ctas) && (a.total_ctas == C);
    ok = ok && (a.credit_unused == 0);
    const Allocation b = s.schedule(wl);
    ok = ok && b.slot_budget == a.slot_budget && b.credit_total == a.credit_total;
  }
  check(ok, "conservation, bounds, deterministic for every override");
}

void test_scheduler_demand_proportional() {
  Scheduler s;
  SchedulerConfig cfg;
  cfg.mode = Mode::Balanced;
  cfg.hw = hw_default();
  s.configure(cfg);
  // 8 slots: expert 0 has 5 slots, expert 1 has 3 slots.
  const std::vector<int> se = {0, 0, 0, 0, 0, 1, 1, 1};
  LayerWorkload wl = make_wl(se, 8, 16);
  s.set_credit_override(64);  // 8 base + 56 extras split 5:3
  const Allocation a = s.schedule(wl);
  check(a.expert_slots[0] == 5 && a.expert_slots[1] == 3, "demand slots counted");
  check(a.expert_budget[0] > a.expert_budget[1], "more tokens -> larger expert budget");
  check(a.total_ctas == 64, "credit 64 fully placed");
  // per-slot budgets within an expert differ by at most 1
  int mn = 99, mx = 0;
  for (int i = 0; i < 5; ++i) {
    mn = std::min(mn, a.slot_budget[i]);
    mx = std::max(mx, a.slot_budget[i]);
  }
  check(mx - mn <= 1, "slots of one expert differ by at most one CTA");
}

void test_scheduler_priority_and_aging() {
  Scheduler s;
  SchedulerConfig cfg;
  cfg.mode = Mode::Balanced;
  cfg.hw = hw_default();
  cfg.aging_gain = 1.0;
  cfg.max_age = 8;
  s.configure(cfg);
  const std::vector<int> se = {0, 1};
  LayerWorkload wl = make_wl(se, 2, 8);
  const double prio[2] = {1.0, 4.0};
  wl.expert_priority = prio;
  s.set_credit_override(4);  // 2 base + 2 extras -> weighted 1:4
  Allocation a = s.schedule(wl);
  const int first_e0 = a.expert_budget[0];
  check(a.expert_budget[1] > a.expert_budget[0], "higher priority gets more credit first");
  check(first_e0 == 1 && a.expert_budget[1] == 3, "prio split (1 vs 3)");
  s.end_layer(wl, a);
  // Under-served expert 0 must accumulate age ...
  check(s.ages()[0] >= 1.0, "aging: under-served expert gains age");
  check(s.ages()[1] == 0.0, "aging: over-served expert resets age");
  // ... and the next layer must grant it more than the first layer did.
  Allocation b = s.schedule(wl);
  check(b.expert_budget[0] > first_e0, "aging: under-served expert gets boosted next layer");
  s.end_layer(wl, b);
  // Sustained under-service eventually reaches the max age bound.
  for (int i = 0; i < 20; ++i) {
    Allocation c = s.schedule(wl);
    s.end_layer(wl, c);
  }
  check(s.ages()[0] <= 8.0 && s.ages()[1] <= 8.0, "aging: bounded by max_age");
}

void test_scheduler_min_floor() {
  Scheduler s;
  SchedulerConfig cfg;
  cfg.mode = Mode::Energy;
  cfg.hw = hw_default();
  s.configure(cfg);
  const std::vector<int> se = {0, 1, 2, 3, 4};
  LayerWorkload wl = make_wl(se, 8, 32);
  s.set_credit_override(1);  // below the floor -> must clamp up to n_slots
  const Allocation a = s.schedule(wl);
  check(a.credit_total == 5, "override below floor clamps up to n_slots=5");
  bool one = true;
  for (int b : a.slot_budget) one = one && b == 1;
  check(one, "min floor: every slot gets exactly 1 CTA");
}

void test_scheduler_reclaim_stats() {
  Scheduler s;
  SchedulerConfig cfg;
  cfg.mode = Mode::Energy;
  cfg.hw = hw_default();
  s.configure(cfg);
  const std::vector<int> se = {0, 1};
  LayerWorkload wl = make_wl(se, 4, 16);
  s.set_credit_override(16);
  Allocation a = s.schedule(wl);
  s.end_layer(wl, a);
  s.set_credit_override(8);
  Allocation b = s.schedule(wl);
  s.end_layer(wl, b);
  const Scheduler::Stats& st = s.stats();
  check(st.layers == 2 && st.slots == 4, "stats: layers/slots accounted");
  check(st.credits == 24 && st.ctas == 24, "stats: credits/ctas accounted");
  check(st.reclaimed == 8, "stats: shrinking override reclaims 16-8=8 credits");
  check(st.avg_slot_budget == 6.0, "stats: avg slot budget = 24/4 = 6");
}

void test_scheduler_invalid_inputs() {
  Scheduler s;
  SchedulerConfig cfg;
  cfg.mode = Mode::Balanced;
  cfg.hw = hw_default();
  s.configure(cfg);
  LayerWorkload empty;
  const Allocation a = s.schedule(empty);
  check(a.slot_budget.empty() && a.total_ctas == 0, "empty workload -> empty allocation");
  const std::vector<int> bad = {0, 99};
  LayerWorkload wl = make_wl(bad, 8, 16);
  const Allocation b = s.schedule(wl);
  check(b.slot_budget.empty() && b.total_ctas == 0, "expert index out of range -> invalid empty");
  const std::vector<int> se = {0, 1};
  LayerWorkload wl0 = make_wl(se, 4, 0);
  wl0.inter = 0;
  const Allocation c = s.schedule(wl0);
  check(c.slot_budget.empty(), "tiles=0 and inter=0 -> empty");
}

void test_controller_bounds_and_invalid() {
  FeedbackController c;
  ControllerConfig cfg;
  cfg.warmup = 2;
  cfg.cooldown = 3;
  c.configure(cfg);
  c.begin(8, 512, 224);
  check(c.total() == 224 && c.lo() == 8 && c.hi() == 512 && c.active(), "begin sets bounds");
  bool inbounds = true;
  int last = c.total();
  for (int i = 0; i < 500; ++i) {
    const double v = 5.0 + 0.001 * ((i * 37) % 11);
    const int t = c.observe(v);
    inbounds = inbounds && t >= 8 && t <= 512;
    last = t;
  }
  check(inbounds, "controller stays inside [lo,hi]");
  const int before = c.total();
  check(c.observe(NAN) == before, "NaN metric ignored");
  check(c.observe(0.0) == before, "zero metric ignored");
  check(c.observe(-3.0) == before, "negative metric ignored");
  check(c.observe(INFINITY) == before, "infinite metric ignored");
  check(last >= 8 && last <= 512, "total in bounds after the loop");
  c.begin(64, 64, 64);
  check(c.total() == 64, "lo==hi begin");
  const int t64 = c.observe(1.0);
  check(t64 == 64, "lo==hi cannot move");
}

void test_controller_converges() {
  // Synthetic latency curve: minimum at 64 CTAs (lower is better).
  auto metric = [](int total) { return 5.0 + 1e-4 * (total - 64.0) * (total - 64.0); };
  FeedbackController c;
  ControllerConfig cfg;
  cfg.warmup = 4;
  cfg.cooldown = 3;
  cfg.step = 0.2;
  cfg.hysteresis = 0.02;
  c.configure(cfg);
  c.begin(8, 512, 512);
  for (int t = 0; t < 400; ++t) {
    const int total_before = c.total();
    c.observe(metric(total_before));
  }
  // The controller should have walked down from 512 towards the optimum.
  check(c.total() < 128, "controller walks towards the optimum from the ceiling");
  check(c.total() >= 8 && c.total() <= 512, "controller total stays bounded");
  check(c.adjustments() >= 3, "controller made adjustments");
}

void test_controller_energy_mode_direction() {
  // Energy per token: more CTAs -> more energy (pretend), optimum at the floor.
  auto metric = [](int total) { return 0.5 + 0.001 * total; };
  FeedbackController c;
  ControllerConfig cfg;
  cfg.warmup = 2;
  cfg.cooldown = 2;
  cfg.step = 0.25;
  c.configure(cfg);
  c.begin(16, 512, 256);
  for (int t = 0; t < 200; ++t) c.observe(metric(c.total()));
  check(c.total() <= 32, "energy controller drives the credit total to the floor");
}

void test_stats_json() {
  Scheduler s;
  SchedulerConfig cfg;
  cfg.mode = Mode::Performance;
  cfg.hw = hw_default();
  s.configure(cfg);
  const std::vector<int> se = {0, 1};
  LayerWorkload wl = make_wl(se, 2, 8);
  const Allocation a = s.schedule(wl);
  s.end_layer(wl, a);
  const std::string js = scheduler_stats_json(s);
  check(js.find("\"layers\":1") != std::string::npos, "stats json has layers:1");
  check(js.find("\"mode\":\"performance\"") != std::string::npos, "stats json mode");
  check(js.find("\"ctas\":16") != std::string::npos, "stats json ctas 16 (2 slots x 8 tiles)");

  FeedbackController c;
  c.begin(8, 64, 16);
  const std::string cj = controller_stats_json(c);
  check(cj.find("\"total\":16") != std::string::npos, "controller json total");
  check(cj.find("\"lo\":8") != std::string::npos && cj.find("\"hi\":64") != std::string::npos,
        "controller json bounds");
}

}  // namespace

int main() {
  std::printf("test_ges_core (GES — GPU Energy Super core)\n");
  bool ok = true;
  ok &= run("mode_parse", test_mode_parse);
  ok &= run("estimator", test_estimator);
  ok &= run("profiler", test_profiler);
  ok &= run("scheduler_performance_full", test_scheduler_performance_full);
  ok &= run("scheduler_balanced_pool", test_scheduler_balanced_pool);
  ok &= run("scheduler_conservation", test_scheduler_conservation_and_determinism);
  ok &= run("scheduler_demand_proportional", test_scheduler_demand_proportional);
  ok &= run("scheduler_priority_and_aging", test_scheduler_priority_and_aging);
  ok &= run("scheduler_min_floor", test_scheduler_min_floor);
  ok &= run("scheduler_reclaim_stats", test_scheduler_reclaim_stats);
  ok &= run("scheduler_invalid_inputs", test_scheduler_invalid_inputs);
  ok &= run("controller_bounds_invalid", test_controller_bounds_and_invalid);
  ok &= run("controller_converges", test_controller_converges);
  ok &= run("controller_energy_direction", test_controller_energy_mode_direction);
  ok &= run("stats_json", test_stats_json);
  std::printf("test_ges_core: %d checks, %d failures\n", g_checks, g_failures);
  if (!ok || g_failures != 0) {
    std::printf("test_ges_core: FAIL\n");
    return 1;
  }
  std::printf("test_ges_core: PASS\n");
  return 0;
}
