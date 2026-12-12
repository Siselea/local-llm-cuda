#include "engine/moe_offload.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/cuda.h"

namespace moe_offload {

// ---------------------------------------------------------------------------
// PrefetchPredictor
// ---------------------------------------------------------------------------

void PrefetchPredictor::observe(int layer, const int* expert_ids, int n_experts) {
  ++observations_;
  auto it = traces_.find(layer);
  if (it == traces_.end()) it = traces_.emplace(layer, Trace{}).first;
  Trace& tr = it->second;
  if (decay_ != 1.0)
    for (auto& kv : tr.freq) kv.second *= decay_;
  for (int i = 0; i < n_experts; ++i) tr.freq[expert_ids[i]] += 1.0;
}

std::vector<int> PrefetchPredictor::predict(int layer, int k) const {
  std::vector<int> out;
  if (k <= 0) return out;
  auto it = traces_.find(layer);
  if (it == traces_.end()) return out;
  std::vector<std::pair<double, int>> ranked;
  ranked.reserve(it->second.freq.size());
  for (const auto& kv : it->second.freq)
    if (kv.second > 0.0) ranked.emplace_back(kv.second, kv.first);
  if (ranked.empty()) return out;
  std::sort(ranked.begin(), ranked.end(),
            [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
              if (a.first != b.first) return a.first > b.first;
              return a.second < b.second;  // deterministic tie-break
            });
  for (size_t i = 0; i < ranked.size() && int(i) < k; ++i) out.push_back(ranked[i].second);
  return out;
}

// ---------------------------------------------------------------------------
// MoeOffloadRuntime
// ---------------------------------------------------------------------------

namespace {

uint64_t slot_key(int layer, int expert) {
  return (uint64_t(uint32_t(layer)) << 32) | uint32_t(expert);
}

enum class CopyMode { Sync, AsyncWait, AsyncFire };

struct Entry {
  int layer = 0;
  int expert = 0;
  size_t bytes = 0;
  std::unique_ptr<cuda::PinnedBuffer> pinned;  // page-locked host staging
  std::unique_ptr<cuda::Buffer> device;        // null while host-only
  cuda::Event copied;                          // recorded on the copy stream
  SlotState state = SlotState::HostOnly;
  bool warm = true;           // false = hot tier
  bool from_prefetch = false; // set by prefetch(), cleared when acquired
  int refs = 0;
  uint64_t last_use = 0;
  uint32_t freq = 0;
};

}  // namespace

struct MoeOffloadRuntime::Impl {
  OffloadConfig cfg;
  // std::map, not unordered_map: Entry holds a non-movable cuda::Event and
  // node-based storage never moves elements.  Expert counts are small.
  std::map<uint64_t, Entry> entries;
  void* copy_stream = nullptr;  // dedicated H2D stream (design: async copy mgr)
  uint64_t clock = 0;
  std::map<int, uint64_t> layer_obs;
  uint64_t max_layer_obs = 0;
  PrefetchPredictor predictor;
  ExpertStats stats;

  explicit Impl(const OffloadConfig& c) : cfg(c) {
    copy_stream = cuda::create_stream();
  }

  ~Impl() {
    if (copy_stream) {
      // No copy may outlive its device buffers.
      try { cuda::stream_sync(copy_stream); } catch (...) {}
    }
    entries.clear();
    if (copy_stream) {
      try { cuda::destroy_stream(copy_stream); } catch (...) {}
    }
  }

  Entry* find(int layer, int expert) {
    auto it = entries.find(slot_key(layer, expert));
    return it == entries.end() ? nullptr : &it->second;
  }

  size_t& tier_bytes(bool warm) {
    return warm ? stats.resident_warm_bytes : stats.resident_hot_bytes;
  }
  size_t tier_budget(bool warm) const {
    return warm ? cfg.warm_budget_bytes : cfg.hot_budget_bytes;
  }

  // Design doc eviction score: combined = 0.4*lru + 0.3*freq + 0.2*recency
  // + 0.1*layer_affinity, each factor in [0,1]; higher = keep longer.  (lru
  // and recency are correlated by construction -- the doc lists both.)
  double eviction_score(const Entry& e) const {
    double age = double(clock >= e.last_use ? clock - e.last_use : 0);
    double lru = 1.0 - age / double(clock + 1);
    double freq = std::min(1.0, double(e.freq) / double(std::max(1, cfg.promote_after * 2)));
    double recency = std::exp(-age / 64.0);
    auto it = layer_obs.find(e.layer);
    double affinity =
        (it != layer_obs.end() && max_layer_obs > 0)
            ? double(it->second) / double(max_layer_obs)
            : 0.0;
    return 0.4 * lru + 0.3 * freq + 0.2 * recency + 0.1 * affinity;
  }

  void evict_entry(Entry& e) {
    if (e.warm) {
      stats.resident_warm_bytes -= e.bytes;
      ++stats.evictions_warm;
    } else {
      stats.resident_hot_bytes -= e.bytes;
    }
    e.device.reset();
    e.state = SlotState::HostOnly;
    ++stats.evictions;
  }

  // Make room for `need` bytes in `warm_tier`.  Victims must be
  // device-resident, unreferenced, and in the SAME tier: cross-tier eviction
  // cannot relieve tier-budget pressure (the design's "warm first" rule maps
  // to the warm tier carrying its own budget).  When no victim exists the
  // copy proceeds anyway (overshoot) -- in-use experts are never evicted.
  void make_room(bool warm_tier, size_t need) {
    while (tier_bytes(warm_tier) + need > tier_budget(warm_tier)) {
      Entry* victim = nullptr;
      double victim_score = 0.0;
      for (auto& kv : entries) {
        Entry& e = kv.second;
        if (e.state != SlotState::Device || e.refs > 0 || e.warm != warm_tier) continue;
        double score = eviction_score(e);
        if (!victim || score < victim_score) {
          victim = &e;
          victim_score = score;
        }
      }
      if (!victim) {
        ++stats.evictions_overshoot;
        return;
      }
      evict_entry(*victim);
    }
  }

  void copy_in(Entry& e, bool warm_tier, CopyMode mode) {
    make_room(warm_tier, e.bytes);
    e.device = std::make_unique<cuda::Buffer>(e.bytes);
    e.warm = warm_tier;
    tier_bytes(warm_tier) += e.bytes;
    if (mode == CopyMode::Sync) {
      e.device->upload(e.pinned->data(), e.bytes);
      e.state = SlotState::Device;
      ++stats.copies_sync;
    } else {
      // Same pattern as the runner's prefill expert streaming: stage on the
      // dedicated copy stream, record completion on it, couple waiters via
      // the event.  Pageable (non-pinned) sources would block the host here,
      // which is why register_expert() stages through pinned memory.
      void* saved = cuda::current_stream();
      cuda::set_stream(copy_stream);
      e.device->upload_async(e.pinned->data(), e.bytes);
      e.copied.record_on(copy_stream);
      cuda::set_stream(saved);
      e.state = SlotState::CopyInFlight;
      ++stats.copies_async;
      if (mode == CopyMode::AsyncWait) {
        e.copied.synchronize();
        e.state = SlotState::Device;
      }
    }
    stats.bytes_h2d += e.bytes;
  }

  void maybe_promote(Entry& e) {
    if (!e.warm || e.state != SlotState::Device) return;
    if (int(e.freq) < cfg.promote_after) return;
    if (stats.resident_hot_bytes + e.bytes > cfg.hot_budget_bytes) return;  // no room: stay warm
    stats.resident_warm_bytes -= e.bytes;
    stats.resident_hot_bytes += e.bytes;
    e.warm = false;
    ++stats.promotions;
  }
};

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

MoeOffloadRuntime::MoeOffloadRuntime(const OffloadConfig& cfg)
    : impl_(new Impl(cfg)) {}

MoeOffloadRuntime::~MoeOffloadRuntime() = default;

void MoeOffloadRuntime::register_expert(int layer, int expert, const void* host_bytes,
                                        size_t bytes) {
  if (host_bytes == nullptr || bytes == 0)
    throw std::runtime_error("moe_offload: register_expert requires a non-empty source");
  Impl& d = *impl_;
  Entry& e = d.entries[slot_key(layer, expert)];  // default-constructs when new
  if (e.refs > 0)
    throw std::runtime_error("moe_offload: register_expert on a referenced slot (layer " +
                             std::to_string(layer) + ", expert " + std::to_string(expert) + ")");
  if (e.state == SlotState::CopyInFlight) {
    e.copied.synchronize();  // wait the outstanding copy out, then drop it
    e.state = SlotState::Device;
  }
  if (e.state == SlotState::Device && e.device) {
    if (e.warm) d.stats.resident_warm_bytes -= e.bytes;
    else d.stats.resident_hot_bytes -= e.bytes;
    e.device.reset();
  }
  e.state = SlotState::HostOnly;
  e.layer = layer;
  e.expert = expert;
  e.bytes = bytes;
  e.pinned = std::make_unique<cuda::PinnedBuffer>(bytes);
  std::memcpy(e.pinned->data(), host_bytes, bytes);
}

const void* MoeOffloadRuntime::acquire(int layer, int expert, bool allow_async) {
  Impl& d = *impl_;
  Entry* e = d.find(layer, expert);
  if (!e) return nullptr;
  if (e->from_prefetch) {
    ++d.stats.prefetch_hits;
    e->from_prefetch = false;
  }
  switch (e->state) {
    case SlotState::Device:
      ++d.stats.acquire_hits;
      break;
    case SlotState::CopyInFlight:
      ++d.stats.acquire_blocked;
      e->copied.synchronize();
      e->state = SlotState::Device;
      ++d.stats.acquire_hits;
      break;
    case SlotState::HostOnly:
      ++d.stats.acquire_misses;
      d.copy_in(*e, /*warm_tier=*/false,
                allow_async ? CopyMode::AsyncWait : CopyMode::Sync);
      break;
  }
  e->last_use = ++d.clock;
  ++e->freq;
  ++d.layer_obs[layer];
  if (d.layer_obs[layer] > d.max_layer_obs) d.max_layer_obs = d.layer_obs[layer];
  d.maybe_promote(*e);
  ++e->refs;
  return e->device->data();
}

void MoeOffloadRuntime::release(int layer, int expert) {
  Entry* e = impl_->find(layer, expert);
  if (!e)
    throw std::runtime_error("moe_offload: release of unregistered slot (layer " +
                             std::to_string(layer) + ", expert " + std::to_string(expert) + ")");
  if (e->refs <= 0)
    throw std::runtime_error("moe_offload: release without acquire (layer " +
                             std::to_string(layer) + ", expert " + std::to_string(expert) + ")");
  --e->refs;
}

bool MoeOffloadRuntime::prefetch(int layer, int expert) {
  Impl& d = *impl_;
  Entry* e = d.find(layer, expert);
  if (!e) return false;
  if (e->state != SlotState::HostOnly) {
    ++d.stats.prefetch_dedup;
    return false;
  }
  d.copy_in(*e, /*warm_tier=*/true, CopyMode::AsyncFire);
  e->from_prefetch = true;
  ++d.stats.prefetch_issued;
  return true;
}

int MoeOffloadRuntime::prefetch_next_layer(int current_layer, int n_predict) {
  Impl& d = *impl_;
  int n = n_predict < 0 ? d.cfg.prefetch_depth : n_predict;
  std::vector<int> ids = d.predictor.predict(current_layer + 1, n);
  int issued = 0;
  for (int id : ids)
    if (prefetch(current_layer + 1, id)) ++issued;
  return issued;
}

void MoeOffloadRuntime::observe(int layer, const int* expert_ids, int n_experts) {
  Impl& d = *impl_;
  d.predictor.observe(layer, expert_ids, n_experts);
  uint64_t add = n_experts > 0 ? uint64_t(n_experts) : 0;
  d.layer_obs[layer] += add;
  if (d.layer_obs[layer] > d.max_layer_obs) d.max_layer_obs = d.layer_obs[layer];
  for (int i = 0; i < n_experts; ++i) {
    Entry* e = d.find(layer, expert_ids[i]);
    if (!e) continue;
    e->last_use = ++d.clock;
    ++e->freq;
    d.maybe_promote(*e);
  }
}

void MoeOffloadRuntime::wait_copies() {
  Impl& d = *impl_;
  cuda::stream_sync(d.copy_stream);
  // The stream sync completed every recorded copy; fold in-flight slots to
  // Device so slot_info() and prefetch bookkeeping observe it without an
  // individual event wait.
  for (auto& kv : d.entries) {
    Entry& e = kv.second;
    if (e.state != SlotState::CopyInFlight) continue;
    e.copied.synchronize();  // no-op: already complete after the stream sync
    e.state = SlotState::Device;
  }
}

bool MoeOffloadRuntime::evict(int layer, int expert) {
  Impl& d = *impl_;
  Entry* e = d.find(layer, expert);
  if (!e) return false;
  if (e->state != SlotState::Device || e->refs > 0) return false;
  d.evict_entry(*e);
  return true;
}

SlotInfo MoeOffloadRuntime::slot_info(int layer, int expert) const {
  SlotInfo si;
  si.layer = layer;
  si.expert = expert;
  auto it = impl_->entries.find(slot_key(layer, expert));
  if (it == impl_->entries.end()) return si;
  const Entry& e = it->second;
  si.state = e.state;
  si.bytes = e.bytes;
  si.warm = e.warm;
  si.refs = e.refs;
  si.last_use = e.last_use;
  si.freq = e.freq;
  return si;
}

const void* MoeOffloadRuntime::device_ptr(int layer, int expert) const {
  auto it = impl_->entries.find(slot_key(layer, expert));
  if (it == impl_->entries.end() || it->second.state != SlotState::Device) return nullptr;
  return it->second.device->data();
}

bool MoeOffloadRuntime::download_expert(int layer, int expert, void* dst) {
  Impl& d = *impl_;
  Entry* e = d.find(layer, expert);
  if (!e) return false;
  if (e->state == SlotState::CopyInFlight) {
    e->copied.synchronize();
    e->state = SlotState::Device;
  }
  if (e->state != SlotState::Device) return false;  // host-only: nothing on device
  e->device->download(dst, e->bytes);
  return true;
}

const ExpertStats& MoeOffloadRuntime::stats() const { return impl_->stats; }

size_t MoeOffloadRuntime::resident_experts() const {
  size_t n = 0;
  for (const auto& kv : impl_->entries)
    if (kv.second.state != SlotState::HostOnly) ++n;
  return n;
}

size_t MoeOffloadRuntime::resident_bytes() const {
  return impl_->stats.resident_hot_bytes + impl_->stats.resident_warm_bytes;
}

int MoeOffloadRuntime::n_registered() const { return int(impl_->entries.size()); }

}  // namespace moe_offload
