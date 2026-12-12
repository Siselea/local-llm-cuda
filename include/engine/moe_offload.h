#pragma once
// MoE expert offload runtime (team task t5).
//
// Two-tier (hot/warm) expert LRU cache over page-locked host staging buffers,
// a dedicated asynchronous H2D copy stream with event-based completion, and a
// trace-based prefetch predictor.  Host-side only: device bytes move through
// cuda:: primitives (driver API, no CUDA Toolkit needed).
// Design: docs/moe_offload_design.md (team t3 deliverable).
//
// Threading: single-threaded.  The decode loop owns the runtime; "async"
// refers to the dedicated copy stream, not host threads.  Do not use while a
// CUDA graph capture is open (cuda:: copy helpers skip during capture).
// cuda::init() must have been called before constructing a runtime.
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace moe_offload {

struct OffloadConfig {
  size_t hot_budget_bytes = 384ull << 20;   // device bytes reserved for the hot tier
  size_t warm_budget_bytes = 192ull << 20;  // device bytes reserved for the warm tier
  int prefetch_depth = 2;                   // experts predicted per layer for prefetch
  int promote_after = 4;                    // accesses before a warm entry promotes to hot
};

struct ExpertStats {
  uint64_t acquire_hits = 0;         // acquire() found the expert device-resident
  uint64_t acquire_misses = 0;       // acquire() had to copy
  uint64_t acquire_blocked = 0;      // ... of which waited on an in-flight copy
  uint64_t evictions = 0;
  uint64_t evictions_warm = 0;       // ... of which were warm-tier
  uint64_t evictions_overshoot = 0;  // ... where budget pressure had no evictable victim
  uint64_t promotions = 0;           // warm -> hot
  uint64_t prefetch_issued = 0;
  uint64_t prefetch_dedup = 0;       // prefetches collapsed (already resident / in flight)
  uint64_t prefetch_hits = 0;        // prefetched expert later acquired while resident
  uint64_t copies_async = 0;
  uint64_t copies_sync = 0;
  uint64_t bytes_h2d = 0;
  uint64_t prefetch_skipped = 0;     // prefetch found no free staging slot (never blocks)
  uint64_t source_read_errors = 0;   // lazy file-backed read failed (acquire -> nullptr)
  uint64_t staging_reuses = 0;       // pinned slot memory recycled (no new pool allocation)
  size_t resident_hot_bytes = 0;
  size_t resident_warm_bytes = 0;
};

// Residency of one (layer, expert) slot.
enum class SlotState { HostOnly, CopyInFlight, Device };

struct SlotInfo {
  int layer = -1;
  int expert = -1;
  SlotState state = SlotState::HostOnly;
  size_t bytes = 0;
  bool warm = true;          // false = hot tier
  int refs = 0;
  uint64_t last_use = 0;
  uint32_t freq = 0;
};

// One byte range of a file-backed expert source.  A registered expert blob is
// the concatenation of its segments: for GGUF the gate/up/down per-expert
// slabs live at three unrelated file offsets.
struct ExpertSourceSegment {
  std::string path;
  long long file_offset = 0;
  size_t bytes = 0;
};

// Per-layer expert geometry recorded at registration time, so the forward path
// can slice a staged expert blob without re-reading the GGUF directory.
struct LayerLayout {
  int n_experts = 0;
  size_t gate_bytes = 0;   // gate slab at offset 0 of the staged blob
  size_t up_bytes = 0;     // up slab at offset gate_bytes
  size_t down_bytes = 0;   // down slab at offset gate_bytes + up_bytes
  size_t expert_bytes() const { return gate_bytes + up_bytes + down_bytes; }
};

// Per-layer expert-frequency trace with optional exponential decay; predicts
// which experts a layer will route to next (design doc: prefetch strategy).
class PrefetchPredictor {
 public:
  void observe(int layer, const int* expert_ids, int n_experts);
  // Top-k expert ids for `layer` by decayed frequency (ties: smaller id first).
  // Empty when the layer has no history or k <= 0.
  std::vector<int> predict(int layer, int k) const;
  uint64_t observations() const { return observations_; }
  // Multiplicative decay applied to a layer's trace on each observe() of it.
  void set_decay(double factor) { decay_ = factor; }

 private:
  struct Trace {
    std::unordered_map<int, double> freq;
  };
  std::unordered_map<int, Trace> traces_;
  double decay_ = 1.0;
  uint64_t observations_ = 0;
};

class MoeOffloadRuntime {
 public:
  explicit MoeOffloadRuntime(const OffloadConfig& cfg = OffloadConfig{});
  ~MoeOffloadRuntime();
  MoeOffloadRuntime(const MoeOffloadRuntime&) = delete;
  MoeOffloadRuntime& operator=(const MoeOffloadRuntime&) = delete;

  // Register the host source of one expert (raw quantized bytes, e.g. the
  // fused gate|up|down slices of one expert).  The bytes are copied into a
  // page-locked staging buffer so later H2D copies are truly asynchronous.
  // Re-registering replaces the source; throws when the slot is referenced or
  // has a copy in flight that cannot be waited out.
  void register_expert(int layer, int expert, const void* host_bytes, size_t bytes);

  // Register the *file source* of one expert: a lightweight descriptor only, no
  // host copy and no I/O.  The bytes are read lazily into the shared pinned
  // staging pool the first time the slot is acquired (and re-read after an
  // eviction), so the pinned footprint stays O(pool) instead of O(model).
  void register_expert_source(int layer, int expert, const std::string& path,
                              long long file_offset, size_t bytes);
  // Multi-segment form (one expert = gate|up|down file ranges).
  void register_expert_source(int layer, int expert,
                              const std::vector<ExpertSourceSegment>& segments);

  // Record the per-layer expert geometry used by the forward consumption path.
  void set_layer_layout(int layer, int n_experts, size_t gate_bytes, size_t up_bytes,
                        size_t down_bytes);
  // False when no layout was recorded for that layer (i.e. no offload sources).
  bool layer_layout(int layer, LayerLayout* out) const;

  // Ensure (layer, expert) is device-resident and ready; returns its device
  // pointer, or nullptr when the slot was never registered.
  //   - resident       -> hit (refs++)
  //   - copy in flight -> waits on the copy event (acquire_blocked++)
  //   - host-only      -> miss: makes room under tier pressure, then copies
  //                       (async + wait when allow_async, else sync upload)
  // Miss-inserted entries land in the hot tier.
  const void* acquire(int layer, int expert, bool allow_async = true);

  // Release one use (refs--).  The entry stays resident until eviction
  // pressure; referenced slots are never evicted.
  void release(int layer, int expert);

  // Fire-and-forget H2D prefetch on the dedicated copy stream (warm tier).
  // False when nothing was issued (unregistered / already resident / in
  // flight -- the latter two count as prefetch_dedup).
  bool prefetch(int layer, int expert);

  // Predictor-driven: prefetch the top `n_predict` (default
  // cfg.prefetch_depth) historically-hot experts of layer `current_layer +
  // 1`.  Returns the number of copies issued.
  int prefetch_next_layer(int current_layer, int n_predict = -1);

  // Record a router output: feeds the predictor and refreshes
  // recency/frequency of the registered slots (may promote warm -> hot).
  void observe(int layer, const int* expert_ids, int n_experts);

  // Block until every copy issued so far has completed (copy-stream sync).
  void wait_copies();

  // Drop a resident expert back to host-only (frees its device buffer).
  // False when unregistered, not resident, referenced, or in flight.
  bool evict(int layer, int expert);

  // Snapshot of one slot; defaults (HostOnly) when unregistered.
  SlotInfo slot_info(int layer, int expert) const;
  // Device pointer when resident (state == Device), else nullptr.
  const void* device_ptr(int layer, int expert) const;
  // Synchronous D2H of a resident expert's bytes; waits out an in-flight
  // copy first.  False when unregistered or host-only.
  bool download_expert(int layer, int expert, void* dst);

  const ExpertStats& stats() const;
  size_t resident_experts() const;   // Device or CopyInFlight slots
  size_t resident_bytes() const;     // hot + warm resident bytes
  int n_registered() const;
  // Pinned staging pool: the configured slot count (max(2, prefetch_depth + 2))
  // and the host bytes actually pinned (grows lazily, bounded by that count).
  int pool_slots() const;
  size_t staged_host_bytes() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace moe_offload
