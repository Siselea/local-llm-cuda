// GES — GPU Energy Super: expert-centric dynamic GPU compute allocation.
//
// This header is the pure-logic core (no CUDA, no NVML, no config): workload
// profiler, compute estimator, compute-credit scheduler and the feedback
// controller.  The engine-side glue lives in runner.cpp; the device energy
// monitor lives in ges_energy.h.  Everything here is deterministic and unit
// tested by tests/test_ges_core.cpp.
//
// Design constraints that shaped it (documented in docs/GES-ENERGY-DESIGN.md):
//  * GES never skips or approximates compute.  A "budget" is the number of
//    thread blocks (CTAs) an expert slot may use; the kernel's grid-stride loop
//    covers every output row with any budget in [1, tiles].
//  * There is no per-expert CUDA context / stream / SM partition.  A budget is
//    a logical credit; the hardware scheduler still multiplexes the SMs.
//  * Credits are per layer: unused credits are reclaimed for the next layer.
//    Weights are never reclaimed here.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ges {

// Execution modes; the names are the values accepted by the `ges_mode` key.
enum class Mode { Off = 0, Performance = 1, Balanced = 2, Energy = 3 };

const char* mode_name(Mode m);
bool parse_mode(const std::string& text, Mode* out);

// Static device description used by the estimator and the credit pool.
struct Hardware {
  int sm_count = 28;
  int max_ctas_per_sm = 8;      // CTA slots per SM the Balanced pool assumes
  double dram_bw_gbps = 360.0;  // HBM/GDDR bandwidth (GB/s)
  double fp16_tflops = 0.0;     // tensor-core peak (0 = unknown, not needed)
  double fp32_gflops = 0.0;     // CUDA-core peak (0 = unknown)
  double power_limit_w = 170.0; // board power limit (W)
  int64_t cta_capacity() const {
    return static_cast<int64_t>(sm_count) * max_ctas_per_sm;
  }
};

// Cost model of one expert evaluation (gate, up and down matrices).
struct Estimate {
  long long tokens = 0;
  int hidden = 0;
  int inter = 0;
  int quant_bits = 4;
  double flops = 0.0;         // 3 matrices * 2 * hidden * inter * tokens
  double weight_bytes = 0.0;  // 3 * hidden * inter * quant_bits / 8
  double act_bytes = 0.0;     // f32 activations read/written
  double bytes = 0.0;         // weight_bytes + act_bytes
  double ai = 0.0;            // arithmetic intensity (flops per byte)
  bool memory_bound = true;   // ai below the machine ridge point
  int tiles = 0;              // ceil(inter / 8): row tiles of the fused kernel
};

Estimate estimate_work(long long tokens, int hidden, int inter, int quant_bits,
                       const Hardware& hw);

// ---------------------------------------------------------------------------
// Workload Profiler
// ---------------------------------------------------------------------------
// One aggregated record per expert (across the layers it was evaluated in).
struct ExpertRecord {
  int expert = 0;
  long long calls = 0;         // evaluations (one per layer visit)
  long long tokens = 0;        // routed token slots
  double flops = 0.0;
  double bytes = 0.0;
  double budget_ctas = 0.0;    // sum of the CTA budgets the expert was granted
  double time_ms = 0.0;        // observed time attributable to the expert (0 = unknown)
  int last_tokens = 0;         // demand of the most recent evaluation
  int last_budget = 0;         // per-slot CTA budget of the most recent evaluation
};

class Profiler {
 public:
  Profiler() = default;
  explicit Profiler(int n_experts) { reset(n_experts); }
  void reset(int n_experts);
  int n_experts() const { return static_cast<int>(records_.size()); }

  // Record one (layer, expert) evaluation.  `slot_budget` is the per-slot CTA
  // budget used (0 = not known); `ms` the time of the whole layer slice for
  // this expert (0 = not measured).
  void record(int layer, int expert, long long tokens, int hidden, int inter,
              int quant_bits, const Hardware& hw, int slot_budget = 0,
              double ms = 0.0, int slots = 0);
  const ExpertRecord& record_of(int expert) const;
  const std::vector<ExpertRecord>& records() const { return records_; }

  long long total_calls() const { return total_calls_; }
  long long total_tokens() const { return total_tokens_; }
  double total_flops() const { return total_flops_; }
  double total_bytes() const { return total_bytes_; }
  int top_expert() const;  // expert with the most tokens (-1 when none)

 private:
  std::vector<ExpertRecord> records_;
  long long total_calls_ = 0;
  long long total_tokens_ = 0;
  double total_flops_ = 0.0;
  double total_bytes_ = 0.0;
};

// ---------------------------------------------------------------------------
// Compute Credit Scheduler
// ---------------------------------------------------------------------------
// A layer's workload: slots are (token, expert) activations, already grouped
// by expert (the runner's exp_off layout).  `expert_priority` is optional
// (nullptr = weight 1 for every expert).
struct LayerWorkload {
  int layer = 0;
  int n_experts = 0;                // number of experts in the layer
  int n_slots = 0;                  // token-expert pairs
  const int* slot_expert = nullptr; // [n_slots]
  const double* expert_priority = nullptr;  // [n_experts] or nullptr
  int hidden = 0;
  int inter = 0;
  int quant_bits = 4;
  int tiles = 0;                    // 0 -> ceil(inter / 8)
};

struct Allocation {
  std::vector<int> slot_budget;    // [n_slots] per-slot CTA budget (>= 1, <= tiles)
  std::vector<int> expert_budget;  // [n_experts] total CTA budget per expert
  std::vector<int> expert_slots;   // [n_experts] active slots per expert
  int credit_total = 0;            // CTA credits offered to this layer
  int total_ctas = 0;              // sum(slot_budget)
  int credit_unused = 0;           // credits that could not be placed (caps)
  int tiles = 0;
};

struct SchedulerConfig {
  Mode mode = Mode::Performance;
  Hardware hw;
  // Aging: an active expert that received less than its demand-proportional
  // share accumulates an age bonus that raises its weight in later layers.
  double aging_gain = 0.25;
  int max_age = 8;
  // Static per-layer credit cap for Balanced/Energy; 0 = hardware capacity.
  // (The feedback controller overrides this through set_credit_override.)
  int credit_cap = 0;
};

class Scheduler {
 public:
  Scheduler() = default;
  explicit Scheduler(const SchedulerConfig& cfg) { configure(cfg); }

  void configure(const SchedulerConfig& cfg);
  const SchedulerConfig& config() const { return cfg_; }
  Mode mode() const { return cfg_.mode; }
  void set_mode(Mode m) { cfg_.mode = m; }
  void reset();

  // Feedback controller lever: an explicit total CTA budget for the next
  // layers (0 = clear the override and use the mode's policy).  Values are
  // clamped into [n_slots, n_slots * tiles] inside schedule().
  void set_credit_override(int total_ctas) { override_ = total_ctas; }
  int credit_override() const { return override_; }

  // Decide the credits for one layer.  Pure function of the config, the aging
  // ledger and the workload: calling it twice with the same state yields the
  // same allocation (it does not mutate the ledger; end_layer() does).
  Allocation schedule(const LayerWorkload& wl) const;

  // Commit the aging ledger update after a layer with `alloc` has run.
  void end_layer(const LayerWorkload& wl, const Allocation& alloc);

  // The total credit pool the mode offers for `n_slots` slots of `tiles` tiles.
  int policy_credit(int n_slots, int tiles) const;

  // Observability.
  struct Stats {
    uint64_t layers = 0;
    uint64_t slots = 0;
    uint64_t ctas = 0;
    uint64_t credits = 0;
    uint64_t unused = 0;
    uint64_t clamped_layers = 0;
    uint64_t reclaimed = 0;  // credits dropped by a shrinking override
    double avg_slot_budget = 0.0;
  };
  const Stats& stats() const { return stats_; }
  void reset_stats() { stats_ = Stats{}; }

  const std::vector<double>& ages() const { return age_; }

 private:
  SchedulerConfig cfg_{};
  int override_ = 0;
  std::vector<double> age_;  // per expert, [0, max_age]
  Stats stats_{};
  int prev_credit_ = 0;
  bool has_prev_credit_ = false;
};

// ---------------------------------------------------------------------------
// Feedback Controller
// ---------------------------------------------------------------------------
// Hill-climbing over the total CTA credit with EMA smoothing, hysteresis and a
// cooldown: Balanced minimises token latency (ms), Energy minimises energy per
// token (J).  Bounded to [lo, hi]; no oscillation without a real signal.
struct ControllerConfig {
  double step = 0.125;       // multiplicative step per adjustment
  double hysteresis = 0.02;  // relative change needed to trust the signal
  double ema_alpha = 0.25;   // EMA smoothing of the per-token metric
  int cooldown = 8;          // tokens observed between two adjustments
  int warmup = 4;            // initial observations before the first step
  int patience = 6;          // no-decision observations before forcing a step
};

class FeedbackController {
 public:
  FeedbackController() = default;
  explicit FeedbackController(const ControllerConfig& cfg) : cfg_(cfg) {}

  void configure(const ControllerConfig& cfg) { cfg_ = cfg; }
  // Start a new generation: bounds of the credit total and the initial value.
  void begin(int lo, int hi, int initial_total);
  void reset();
  // Feed one token's objective value (lower is better).  Invalid samples
  // (NaN, <= 0) are ignored.  Returns the credit total to use next.
  int observe(double metric);
  // The value the next layer should pass to Scheduler::set_credit_override().
  int total() const { return total_; }
  int lo() const { return lo_; }
  int hi() const { return hi_; }
  // -1 = probing downwards (fewer CTAs), +1 = probing upwards, 0 = undecided.
  int direction() const { return dir_; }
  double ema() const { return ema_; }
  int adjustments() const { return adjustments_; }
  bool active() const { return lo_ > 0 && hi_ >= lo_; }
  // Make the current total the new ceiling/floor? not needed.

 private:
  ControllerConfig cfg_{};
  int lo_ = 0;
  int hi_ = 0;
  int total_ = 0;
  int dir_ = 0;
  int cooldown_ = 0;
  int warmup_ = 0;
  int stale_ = 0;
  int adjustments_ = 0;
  double ema_ = 0.0;
  double probe_ema_ = 0.0;
  bool has_probe_ = false;
};

// Minimal JSON for the observability line (no dependency on json.h).
std::string scheduler_stats_json(const Scheduler& s);
std::string controller_stats_json(const FeedbackController& c);

}  // namespace ges
