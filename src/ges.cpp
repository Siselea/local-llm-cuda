// GES — GPU Energy Super core implementation.  See include/engine/ges.h.
#include "engine/ges.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace ges {

const char* mode_name(Mode m) {
  switch (m) {
    case Mode::Off: return "off";
    case Mode::Performance: return "performance";
    case Mode::Balanced: return "balanced";
    case Mode::Energy: return "energy";
  }
  return "off";
}

bool parse_mode(const std::string& text, Mode* out) {
  std::string s;
  s.reserve(text.size());
  for (char c : text) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    s.push_back(c);
  }
  Mode m;
  if (s == "off" || s == "0" || s == "false") m = Mode::Off;
  else if (s == "performance" || s == "perf") m = Mode::Performance;
  else if (s == "balanced" || s == "balance") m = Mode::Balanced;
  else if (s == "energy" || s == "eco") m = Mode::Energy;
  else return false;
  if (out) *out = m;
  return true;
}

// ---------------------------------------------------------------------------
// Compute estimator
// ---------------------------------------------------------------------------
Estimate estimate_work(long long tokens, int hidden, int inter, int quant_bits,
                       const Hardware& hw) {
  Estimate e;
  e.tokens = tokens > 0 ? tokens : 0;
  e.hidden = hidden > 0 ? hidden : 0;
  e.inter = inter > 0 ? inter : 0;
  e.quant_bits = quant_bits > 0 ? quant_bits : 4;
  e.tiles = e.inter > 0 ? (e.inter + 7) / 8 : 0;
  if (tokens <= 0 || hidden <= 0 || inter <= 0) {
    e.bytes = 3.0 * static_cast<double>(e.hidden) * static_cast<double>(e.inter) *
              static_cast<double>(e.quant_bits) / 8.0;
    e.weight_bytes = e.bytes;
    return e;
  }
  e.flops = 6.0 * static_cast<double>(tokens) * static_cast<double>(hidden) *
            static_cast<double>(inter);
  e.weight_bytes = 3.0 * static_cast<double>(hidden) * static_cast<double>(inter) *
                   static_cast<double>(e.quant_bits) / 8.0;
  // Per slot the fused kernel reads the hidden state once (gate+up share it),
  // writes the gated activation (inter f32) and the down kernel adds into the
  // output row (hidden f32).  Counted as bytes actually moved per token.
  e.act_bytes = static_cast<double>(tokens) * 4.0 * (2.0 * hidden + inter);
  e.bytes = e.weight_bytes + e.act_bytes;
  e.ai = e.bytes > 0.0 ? e.flops / e.bytes : 0.0;
  // Ridge point = CUDA-core peak / memory bandwidth.  Without a known fp32
  // peak we use the commonly quoted ~8 flops/byte crossover for GDDR6.
  const double ridge = (hw.fp32_gflops > 0.0 && hw.dram_bw_gbps > 0.0)
                           ? hw.fp32_gflops / hw.dram_bw_gbps
                           : 8.0;
  e.memory_bound = e.ai < ridge;
  return e;
}

// ---------------------------------------------------------------------------
// Profiler
// ---------------------------------------------------------------------------
void Profiler::reset(int n_experts) {
  records_.assign(static_cast<size_t>(n_experts > 0 ? n_experts : 0), ExpertRecord{});
  for (int i = 0; i < n_experts; ++i) records_[static_cast<size_t>(i)].expert = i;
  total_calls_ = 0;
  total_tokens_ = 0;
  total_flops_ = 0.0;
  total_bytes_ = 0.0;
}

void Profiler::record(int layer, int expert, long long tokens, int hidden, int inter,
                      int quant_bits, const Hardware& hw, int slot_budget,
                      double ms, int slots) {
  (void)layer;
  if (expert < 0) return;
  if (expert >= static_cast<int>(records_.size()))
    records_.resize(static_cast<size_t>(expert) + 1);
  ExpertRecord& r = records_[static_cast<size_t>(expert)];
  r.expert = expert;
  const Estimate est = estimate_work(tokens, hidden, inter, quant_bits, hw);
  ++r.calls;
  r.tokens += tokens > 0 ? tokens : 0;
  r.flops += est.flops;
  r.bytes += est.bytes;
  const int nslots = slots > 0 ? slots : (tokens > 0 ? static_cast<int>(tokens) : 1);
  r.budget_ctas += static_cast<double>(slot_budget > 0 ? slot_budget : 0) * nslots;
  r.time_ms += ms > 0.0 ? ms : 0.0;
  r.last_tokens = static_cast<int>(tokens > 0 ? tokens : 0);
  r.last_budget = slot_budget > 0 ? slot_budget : 0;
  ++total_calls_;
  total_tokens_ += tokens > 0 ? tokens : 0;
  total_flops_ += est.flops;
  total_bytes_ += est.bytes;
}

const ExpertRecord& Profiler::record_of(int expert) const {
  static const ExpertRecord kEmpty{};
  if (expert < 0 || expert >= static_cast<int>(records_.size())) return kEmpty;
  return records_[static_cast<size_t>(expert)];
}

int Profiler::top_expert() const {
  int best = -1;
  long long best_tokens = 0;
  for (const ExpertRecord& r : records_) {
    if (r.tokens > best_tokens) {
      best_tokens = r.tokens;
      best = r.expert;
    }
  }
  return best;
}

// ---------------------------------------------------------------------------
// Scheduler
// ---------------------------------------------------------------------------
void Scheduler::configure(const SchedulerConfig& cfg) {
  cfg_ = cfg;
  age_.clear();
  override_ = 0;
  reset_stats();
  prev_credit_ = 0;
  has_prev_credit_ = false;
}

void Scheduler::reset() {
  age_.clear();
  override_ = 0;
  stats_ = Stats{};
  prev_credit_ = 0;
  has_prev_credit_ = false;
}

int Scheduler::policy_credit(int n_slots, int tiles) const {
  if (n_slots <= 0 || tiles <= 0) return 0;
  const int64_t full = static_cast<int64_t>(n_slots) * tiles;
  if (cfg_.mode == Mode::Performance || cfg_.mode == Mode::Off) return static_cast<int>(full);
  int64_t cap = cfg_.credit_cap > 0 ? cfg_.credit_cap : cfg_.hw.cta_capacity();
  if (cap < n_slots) cap = n_slots;  // every active slot always gets one CTA
  if (cap > full) cap = full;
  return static_cast<int>(cap);
}

Allocation Scheduler::schedule(const LayerWorkload& wl) const {
  Allocation a;
  if (wl.n_slots <= 0 || wl.slot_expert == nullptr) return a;
  const int tiles = wl.tiles > 0 ? wl.tiles
                                 : (wl.inter > 0 ? (wl.inter + 7) / 8 : 0);
  if (tiles <= 0) return a;
  int n_experts = wl.n_experts;
  if (n_experts <= 0) {
    for (int s = 0; s < wl.n_slots; ++s)
      n_experts = std::max(n_experts, wl.slot_expert[s] + 1);
  }
  if (n_experts <= 0) return a;
  a.tiles = tiles;
  a.expert_budget.assign(static_cast<size_t>(n_experts), 0);
  a.expert_slots.assign(static_cast<size_t>(n_experts), 0);
  std::vector<int> demand(static_cast<size_t>(n_experts), 0);
  for (int s = 0; s < wl.n_slots; ++s) {
    const int e = wl.slot_expert[s];
    if (e < 0 || e >= n_experts) return Allocation{};  // invalid workload
    ++demand[static_cast<size_t>(e)];
  }
  for (int e = 0; e < n_experts; ++e)
    a.expert_slots[static_cast<size_t>(e)] = demand[static_cast<size_t>(e)];

  const int n_slots = wl.n_slots;
  const int64_t full = static_cast<int64_t>(n_slots) * tiles;
  int64_t C = override_ > 0 ? static_cast<int64_t>(override_) : policy_credit(n_slots, tiles);
  if (C < n_slots) C = n_slots;
  if (C > full) C = full;
  a.credit_total = static_cast<int>(C);
  const int64_t R = C - n_slots;  // extras beyond the one-CTA-per-slot floor

  // Weight of each expert: demand * priority * aging bonus.
  std::vector<double> weight(static_cast<size_t>(n_experts), 0.0);
  std::vector<double> cap(static_cast<size_t>(n_experts), 0.0);
  for (int e = 0; e < n_experts; ++e) {
    const int d = demand[static_cast<size_t>(e)];
    if (d <= 0) continue;
    double prio = 1.0;
    if (wl.expert_priority) prio = wl.expert_priority[e];
    if (!(prio > 0.0)) prio = 0.0;  // NaN / negative = muted
    const double age = e < static_cast<int>(age_.size()) ? age_[static_cast<size_t>(e)] : 0.0;
    weight[static_cast<size_t>(e)] =
        static_cast<double>(d) * prio * (1.0 + cfg_.aging_gain * age);
    cap[static_cast<size_t>(e)] = static_cast<double>(d) * static_cast<double>(tiles - 1);
  }

  // Water-fill the extra credits proportional to the weights, bounded by the
  // per-expert cap (demand * (tiles-1) extras: a slot can never exceed tiles).
  std::vector<double> extra(static_cast<size_t>(n_experts), 0.0);
  for (int iter = 0; iter < 16; ++iter) {
    double rem = static_cast<double>(R);
    for (int e = 0; e < n_experts; ++e) rem -= extra[static_cast<size_t>(e)];
    if (rem <= 1e-9) break;
    double wsum = 0.0;
    for (int e = 0; e < n_experts; ++e) {
      if (extra[static_cast<size_t>(e)] < cap[static_cast<size_t>(e)] - 1e-9)
        wsum += weight[static_cast<size_t>(e)];
    }
    if (wsum <= 0.0) break;
    bool progressed = false;
    for (int e = 0; e < n_experts; ++e) {
      const size_t u = static_cast<size_t>(e);
      if (weight[u] <= 0.0 || extra[u] >= cap[u] - 1e-9) continue;
      const double add = rem * weight[u] / wsum;
      if (add <= 0.0) continue;
      const double before = extra[u];
      extra[u] = std::min(cap[u], extra[u] + add);
      progressed = progressed || (extra[u] != before);
    }
    if (!progressed) break;
  }

  // Integerise: floor + distribute the remaining credits by fractional part
  // (ties broken by the lower expert index -> deterministic).
  std::vector<int> extra_i(static_cast<size_t>(n_experts), 0);
  int assigned = 0;
  for (int e = 0; e < n_experts; ++e) {
    extra_i[static_cast<size_t>(e)] = static_cast<int>(std::floor(extra[static_cast<size_t>(e)] + 1e-9));
    assigned += extra_i[static_cast<size_t>(e)];
  }
  int64_t leftover = R - assigned;
  std::vector<int> order(static_cast<size_t>(n_experts));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int l, int r) {
    const double fl = extra[static_cast<size_t>(l)] - std::floor(extra[static_cast<size_t>(l)] + 1e-9);
    const double fr = extra[static_cast<size_t>(r)] - std::floor(extra[static_cast<size_t>(r)] + 1e-9);
    if (fl != fr) return fl > fr;
    return l < r;
  });
  while (leftover > 0) {
    bool any = false;
    for (int e : order) {
      if (leftover <= 0) break;
      const size_t u = static_cast<size_t>(e);
      if (static_cast<double>(extra_i[u]) + 1.0 <= cap[u] + 1e-9) {
        ++extra_i[u];
        --leftover;
        any = true;
      }
    }
    if (!any) break;
  }

  int total = 0;
  for (int e = 0; e < n_experts; ++e) {
    const size_t u = static_cast<size_t>(e);
    a.expert_budget[u] = demand[u] + extra_i[u];
    total += a.expert_budget[u];
  }
  a.total_ctas = total;
  a.credit_unused = std::max(0, a.credit_total - total);

  // Expand the expert budgets onto slots.  Slots of one expert are expected to
  // be contiguous but the code only relies on per-expert slot counters.
  a.slot_budget.assign(static_cast<size_t>(n_slots), 0);
  std::vector<int> seen(static_cast<size_t>(n_experts), 0);
  for (int s = 0; s < n_slots; ++s) {
    const int e = wl.slot_expert[s];
    const size_t u = static_cast<size_t>(e);
    const int d = demand[u];
    const int base = a.expert_budget[u] / d;
    const int rem = a.expert_budget[u] % d;
    const int idx = seen[u]++;
    a.slot_budget[static_cast<size_t>(s)] = base + (idx < rem ? 1 : 0);
  }
  return a;
}

void Scheduler::end_layer(const LayerWorkload& wl, const Allocation& alloc) {
  const int n_slots = wl.n_slots;
  if (n_slots <= 0 || wl.slot_expert == nullptr) return;
  int n_experts = wl.n_experts;
  if (n_experts <= 0) {
    for (int s = 0; s < n_slots; ++s) n_experts = std::max(n_experts, wl.slot_expert[s] + 1);
  }
  if (n_experts <= 0) return;
  if (static_cast<int>(age_.size()) < n_experts) age_.resize(static_cast<size_t>(n_experts), 0.0);

  // Aging ledger: compare the expert budget with the demand-proportional share
  // of the credit total.  Under-served active experts gain age, over-served
  // ones lose it, inactive experts reset to zero.
  const double total = static_cast<double>(alloc.credit_total);
  std::vector<int> demand(static_cast<size_t>(n_experts), 0);
  for (int s = 0; s < n_slots; ++s) {
    const int e = wl.slot_expert[s];
    if (e >= 0 && e < n_experts) ++demand[static_cast<size_t>(e)];
  }
  for (int e = 0; e < n_experts; ++e) {
    double& age = age_[static_cast<size_t>(e)];
    const int d = demand[static_cast<size_t>(e)];
    if (d <= 0) {
      age = 0.0;
      continue;
    }
    const double fair = total * static_cast<double>(d) / static_cast<double>(n_slots);
    const double got = e < static_cast<int>(alloc.expert_budget.size())
                           ? static_cast<double>(alloc.expert_budget[static_cast<size_t>(e)])
                           : 0.0;
    if (got + 0.5 < fair) age += 1.0;
    else if (got > fair + 0.5) age -= 1.0;
    if (age < 0.0) age = 0.0;
    if (age > static_cast<double>(cfg_.max_age)) age = static_cast<double>(cfg_.max_age);
  }

  // Observability.
  ++stats_.layers;
  stats_.slots += static_cast<uint64_t>(n_slots);
  stats_.ctas += static_cast<uint64_t>(alloc.total_ctas);
  stats_.credits += static_cast<uint64_t>(alloc.credit_total);
  stats_.unused += static_cast<uint64_t>(alloc.credit_unused);
  if (alloc.credit_unused > 0) ++stats_.clamped_layers;
  if (has_prev_credit_ && alloc.credit_total < prev_credit_)
    stats_.reclaimed += static_cast<uint64_t>(prev_credit_ - alloc.credit_total);
  prev_credit_ = alloc.credit_total;
  has_prev_credit_ = true;
  stats_.avg_slot_budget =
      stats_.slots ? static_cast<double>(stats_.ctas) / static_cast<double>(stats_.slots) : 0.0;
}

// ---------------------------------------------------------------------------
// Feedback controller
// ---------------------------------------------------------------------------
void FeedbackController::begin(int lo, int hi, int initial_total) {
  lo_ = lo < 1 ? 1 : lo;
  hi_ = hi < lo_ ? lo_ : hi;
  total_ = std::min(std::max(initial_total, lo_), hi_);
  dir_ = 0;
  cooldown_ = 0;
  warmup_ = cfg_.warmup < 0 ? 0 : cfg_.warmup;
  stale_ = 0;
  adjustments_ = 0;
  ema_ = 0.0;
  probe_ema_ = 0.0;
  has_probe_ = false;
}

void FeedbackController::reset() {
  lo_ = hi_ = total_ = 0;
  dir_ = 0;
  cooldown_ = 0;
  warmup_ = 0;
  stale_ = 0;
  adjustments_ = 0;
  ema_ = 0.0;
  probe_ema_ = 0.0;
  has_probe_ = false;
}

int FeedbackController::observe(double metric) {
  if (!active()) return total_;
  if (!(std::isfinite(metric) && metric > 0.0)) return total_;
  const double alpha = cfg_.ema_alpha > 0.0 && cfg_.ema_alpha <= 1.0 ? cfg_.ema_alpha : 0.25;
  ema_ = ema_ > 0.0 ? (1.0 - alpha) * ema_ + alpha * metric : metric;
  if (warmup_ > 0) {
    --warmup_;
    return total_;
  }
  if (cooldown_ > 0) {
    --cooldown_;
    return total_;
  }

  auto step = [&]() {
    const double stepd = cfg_.step > 0.0 ? cfg_.step : 0.125;
    int next = static_cast<int>(std::lround(static_cast<double>(total_) * (1.0 + dir_ * stepd)));
    if (next == total_) next += dir_;
    if (next > hi_) next = hi_;
    if (next < lo_) next = lo_;
    total_ = next;
    // Reflect at the boundaries so the next probe goes the other way.
    if (total_ >= hi_ && dir_ > 0) dir_ = -1;
    else if (total_ <= lo_ && dir_ < 0) dir_ = 1;
    probe_ema_ = ema_;
    has_probe_ = true;
    cooldown_ = cfg_.cooldown < 0 ? 0 : cfg_.cooldown;
    stale_ = 0;
    ++adjustments_;
  };

  if (!has_probe_) {
    if (dir_ == 0) dir_ = total_ < hi_ ? 1 : -1;
    step();
    return total_;
  }

  const double improvement = probe_ema_ > 0.0 ? (probe_ema_ - ema_) / probe_ema_ : 0.0;
  if (improvement > cfg_.hysteresis) {
    step();  // direction confirmed
  } else if (improvement < -cfg_.hysteresis) {
    dir_ = -dir_;
    step();
  } else {
    if (++stale_ >= (cfg_.patience < 1 ? 1 : cfg_.patience)) {
      step();  // no signal for a while: keep probing (direction unchanged)
    }
  }
  return total_;
}

// ---------------------------------------------------------------------------
// JSON helpers
// ---------------------------------------------------------------------------
std::string scheduler_stats_json(const Scheduler& s) {
  const Scheduler::Stats& t = s.stats();
  char buf[512];
  std::snprintf(buf, sizeof(buf),
                "{\"layers\":%llu,\"slots\":%llu,\"ctas\":%llu,\"credits\":%llu,"
                "\"unused\":%llu,\"clamped_layers\":%llu,\"reclaimed\":%llu,"
                "\"avg_slot_budget\":%.3f,\"mode\":\"%s\"}",
                static_cast<unsigned long long>(t.layers),
                static_cast<unsigned long long>(t.slots),
                static_cast<unsigned long long>(t.ctas),
                static_cast<unsigned long long>(t.credits),
                static_cast<unsigned long long>(t.unused),
                static_cast<unsigned long long>(t.clamped_layers),
                static_cast<unsigned long long>(t.reclaimed), t.avg_slot_budget,
                mode_name(s.mode()));
  return std::string(buf);
}

std::string controller_stats_json(const FeedbackController& c) {
  char buf[256];
  std::snprintf(buf, sizeof(buf),
                "{\"total\":%d,\"lo\":%d,\"hi\":%d,\"direction\":%d,\"ema\":%.4f,"
                "\"adjustments\":%d}",
                c.total(), c.lo(), c.hi(), c.direction(), c.ema(), c.adjustments());
  return std::string(buf);
}

}  // namespace ges
