#include "engine/moe_offload.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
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
  // Host source.  Exactly one of the two is populated:
  //   * segments -> lazy file-backed source (read at acquire time, no host copy)
  //   * pinned   -> in-memory source copied here by register_expert()
  std::vector<ExpertSourceSegment> segments;
  std::unique_ptr<cuda::PinnedBuffer> pinned;
  std::unique_ptr<cuda::Buffer> device;  // null while host-only
  cuda::Event copied;                    // recorded on the copy stream
  // Guards the device bytes of a slot whose last reference was released while
  // kernels were still reading them (see release()).
  std::unique_ptr<cuda::Event> used;
  bool used_live = false;
  SlotState state = SlotState::HostOnly;
  bool warm = true;            // false = hot tier
  bool from_prefetch = false;  // set by prefetch(), cleared when acquired
  int refs = 0;
  uint64_t last_use = 0;
  uint32_t freq = 0;
  int slot = -1;  // staging pool slot currently holding these bytes, or -1
};

// One slot of the shared pinned staging pool.  A slot is leased from the host
// read until the H2D copy that consumes those bytes has completed; owner is
// the slot_key() of the expert staged there (0 = free).
struct PoolSlot {
  std::unique_ptr<cuda::PinnedBuffer> buf;
  uint64_t owner = 0;
  size_t used = 0;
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
  // Shared pinned staging pool: max(2, prefetch_depth + 2) slots, each sized to
  // the largest registered expert and allocated lazily on first use.  The
  // pinned footprint is therefore O(pool), independent of the model size.
  std::vector<PoolSlot> pool;
  size_t pool_slot_bytes = 0;  // largest registered expert
  int pool_rr = 0;             // round-robin cursor for foreground reclaim
  std::map<int, LayerLayout> layouts;  // per-layer expert geometry

  explicit Impl(const OffloadConfig& c) : cfg(c) {
    copy_stream = cuda::create_stream();
  }

  ~Impl() {
    if (copy_stream) {
      // No copy may outlive its device buffers.
      try { cuda::stream_sync(copy_stream); } catch (...) {}
    }
    entries.clear();
    pool.clear();
    if (copy_stream) {
      try { cuda::destroy_stream(copy_stream); } catch (...) {}
    }
  }

  int pool_limit() const { return std::max(2, cfg.prefetch_depth + 2); }

  Entry* find(int layer, int expert) {
    auto it = entries.find(slot_key(layer, expert));
    return it == entries.end() ? nullptr : &it->second;
  }

  Entry* find_key(uint64_t key) {
    auto it = entries.find(key);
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

  // Drop the staging lease of an entry (its host bytes are no longer needed).
  void release_slot(Entry& e) {
    if (e.slot < 0) return;
    const size_t idx = static_cast<size_t>(e.slot);
    if (idx < pool.size() && pool[idx].owner == slot_key(e.layer, e.expert)) {
      pool[idx].owner = 0;
      pool[idx].used = 0;
    }
    e.slot = -1;
  }

  // Free one pool slot, waiting out the copy that still reads it (foreground
  // path only -- prefetch never calls this).
  void reclaim_slot(size_t idx) {
    PoolSlot& s = pool[idx];
    if (s.owner == 0) return;
    Entry* o = find_key(s.owner);
    if (o != nullptr && o->state == SlotState::CopyInFlight) {
      o->copied.synchronize();  // the staging bytes are drained once this lands
      o->state = SlotState::Device;
    }
    if (o != nullptr && o->slot == int(idx)) o->slot = -1;
    s.owner = 0;
    s.used = 0;
  }

  int alloc_slot_blocking() {
    if (pool.empty()) pool.resize(static_cast<size_t>(pool_limit()));
    for (size_t i = 0; i < pool.size(); ++i)
      if (pool[i].owner == 0) return int(i);
    // Every slot is leased: reclaim the round-robin victim, waiting out its
    // in-flight copy.  Foreground acquires are allowed to block.
    const size_t idx = static_cast<size_t>(pool_rr) % pool.size();
    ++pool_rr;
    reclaim_slot(idx);
    return int(idx);
  }

  int alloc_slot_nowait() {
    if (pool.empty()) pool.resize(static_cast<size_t>(pool_limit()));
    for (size_t i = 0; i < pool.size(); ++i)
      if (pool[i].owner == 0) return int(i);
    return -1;
  }

  // Read an entry's source bytes (in-memory copy or lazy file segments).
  bool read_source(Entry& e, void* dst) {
    if (e.segments.empty()) {
      if (!e.pinned) return false;
      std::memcpy(dst, e.pinned->data(), e.bytes);
      return true;
    }
    size_t off = 0;
    for (const ExpertSourceSegment& sg : e.segments) {
      if (sg.path.empty() || sg.bytes == 0 || sg.file_offset < 0) return false;
      std::ifstream f(sg.path, std::ios::binary);
      if (!f) return false;
      f.seekg(static_cast<std::streamoff>(sg.file_offset), std::ios::beg);
      if (!f) return false;
      f.read(static_cast<char*>(dst) + off, static_cast<std::streamsize>(sg.bytes));
      if (!f || static_cast<size_t>(f.gcount()) != sg.bytes) return false;
      off += sg.bytes;
    }
    return off == e.bytes;
  }

  // Load an entry's host source into a leased staging slot.  Returns the slot
  // index, or -1 when the read failed or (prefetch) no slot was free.
  int stage_source(Entry& e, bool wait_for_slot) {
    if (e.slot >= 0 && static_cast<size_t>(e.slot) < pool.size() &&
        pool[static_cast<size_t>(e.slot)].owner == slot_key(e.layer, e.expert)) {
      ++stats.staging_reuses;
      return e.slot;
    }
    const int idx = wait_for_slot ? alloc_slot_blocking() : alloc_slot_nowait();
    if (idx < 0) return -1;
    PoolSlot& s = pool[static_cast<size_t>(idx)];
    if (!s.buf || s.buf->size() < e.bytes)
      s.buf = std::make_unique<cuda::PinnedBuffer>(std::max(e.bytes, pool_slot_bytes));
    else
      ++stats.staging_reuses;   // pinned pool memory recycled, no new allocation
    if (!read_source(e, s.buf->data())) {
      ++stats.source_read_errors;
      s.owner = 0;
      s.used = 0;
      return -1;
    }
    s.owner = slot_key(e.layer, e.expert);
    s.used = e.bytes;
    e.slot = idx;
    return idx;
  }

  void evict_entry(Entry& e) {
    if (e.warm) {
      stats.resident_warm_bytes -= e.bytes;
      ++stats.evictions_warm;
    } else {
      stats.resident_hot_bytes -= e.bytes;
    }
    if (e.device) {
      // Kernels issued by a caller that already released this slot may still be
      // reading it: drain them before the buffer goes away.
      if (e.used && e.used_live) {
        try { e.used->synchronize(); } catch (...) {}
        e.used_live = false;
      }
      e.device.reset();
    }
    release_slot(e);
    e.state = SlotState::HostOnly;
    ++stats.evictions;
  }

  // Make room for need bytes in warm_tier.  Victims must be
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

  // Stage the entry's host bytes, then issue the H2D copy.  Returns false when
  // the source could not be read or (prefetch) no staging slot was available;
  // the entry is left host-only in that case so callers degrade to host compute.
  bool copy_in(Entry& e, bool warm_tier, CopyMode mode, bool wait_for_slot) {
    const int idx = stage_source(e, wait_for_slot);
    if (idx < 0) return false;
    PoolSlot& s = pool[static_cast<size_t>(idx)];
    make_room(warm_tier, e.bytes);
    e.device = std::make_unique<cuda::Buffer>(e.bytes);
    e.warm = warm_tier;
    tier_bytes(warm_tier) += e.bytes;
    if (mode == CopyMode::Sync) {
      e.device->upload(s.buf->data(), e.bytes);
      e.state = SlotState::Device;
      ++stats.copies_sync;
      release_slot(e);
    } else {
      // Same pattern as the runner's prefill expert streaming: stage on the
      // dedicated copy stream, record completion on it, couple waiters via the
      // event.  The pinned staging slot stays leased until the copy lands.
      void* saved = cuda::current_stream();
      cuda::set_stream(copy_stream);
      e.device->upload_async(s.buf->data(), e.bytes);
      e.copied.record_on(copy_stream);
      cuda::set_stream(saved);
      e.state = SlotState::CopyInFlight;
      ++stats.copies_async;
      if (mode == CopyMode::AsyncWait) {
        e.copied.synchronize();
        e.state = SlotState::Device;
        release_slot(e);
      }
    }
    stats.bytes_h2d += e.bytes;
    return true;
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

  // Drop device + staging state ahead of (re-)registration.
  void drop_residency(Entry& e) {
    if (e.state == SlotState::CopyInFlight) {
      e.copied.synchronize();
      e.state = SlotState::Device;
    }
    if (e.state == SlotState::Device && e.device) {
      if (e.warm) stats.resident_warm_bytes -= e.bytes;
      else stats.resident_hot_bytes -= e.bytes;
      if (e.used && e.used_live) {
        try { e.used->synchronize(); } catch (...) {}
        e.used_live = false;
      }
      e.device.reset();
    }
    e.state = SlotState::HostOnly;
    release_slot(e);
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
  d.drop_residency(e);
  e.layer = layer;
  e.expert = expert;
  e.bytes = bytes;
  e.segments.clear();
  e.pinned = std::make_unique<cuda::PinnedBuffer>(bytes);
  std::memcpy(e.pinned->data(), host_bytes, bytes);
  d.pool_slot_bytes = std::max(d.pool_slot_bytes, bytes);
}

void MoeOffloadRuntime::register_expert_source(int layer, int expert, const std::string& path,
                                               long long file_offset, size_t bytes) {
  std::vector<ExpertSourceSegment> segs(1);
  segs[0].path = path;
  segs[0].file_offset = file_offset;
  segs[0].bytes = bytes;
  register_expert_source(layer, expert, segs);
}

void MoeOffloadRuntime::register_expert_source(
    int layer, int expert, const std::vector<ExpertSourceSegment>& segments) {
  if (segments.empty())
    throw std::runtime_error("moe_offload: register_expert_source requires a non-empty source");
  size_t total = 0;
  for (const ExpertSourceSegment& sg : segments) {
    if (sg.path.empty())
      throw std::runtime_error("moe_offload: register_expert_source requires a file path");
    if (sg.bytes == 0)
      throw std::runtime_error("moe_offload: register_expert_source requires a non-empty range");
    if (sg.file_offset < 0)
      throw std::runtime_error("moe_offload: register_expert_source got a negative file offset");
    total += sg.bytes;
  }
  Impl& d = *impl_;
  Entry& e = d.entries[slot_key(layer, expert)];
  if (e.refs > 0)
    throw std::runtime_error("moe_offload: register_expert_source on a referenced slot (layer " +
                             std::to_string(layer) + ", expert " + std::to_string(expert) + ")");
  d.drop_residency(e);
  e.layer = layer;
  e.expert = expert;
  e.bytes = total;
  e.segments = segments;
  e.pinned.reset();  // descriptor only: nothing is read or pinned at load time
  d.pool_slot_bytes = std::max(d.pool_slot_bytes, total);
}

void MoeOffloadRuntime::set_layer_layout(int layer, int n_experts, size_t gate_bytes,
                                         size_t up_bytes, size_t down_bytes) {
  LayerLayout l;
  l.n_experts = n_experts;
  l.gate_bytes = gate_bytes;
  l.up_bytes = up_bytes;
  l.down_bytes = down_bytes;
  impl_->layouts[layer] = l;
}

bool MoeOffloadRuntime::layer_layout(int layer, LayerLayout* out) const {
  auto it = impl_->layouts.find(layer);
  if (it == impl_->layouts.end()) return false;
  if (out != nullptr) *out = it->second;
  return true;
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
      d.release_slot(*e);
      ++d.stats.acquire_hits;
      break;
    case SlotState::HostOnly: {
      ++d.stats.acquire_misses;
      const bool warm_tier = false;
      const bool wait_for_slot = true;
      const CopyMode mode = allow_async ? CopyMode::AsyncWait : CopyMode::Sync;
      if (!d.copy_in(*e, warm_tier, mode, wait_for_slot))
        return nullptr;  // unreadable source: the caller keeps its own path
      break;
    }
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
  Impl& d = *impl_;
  Entry* e = d.find(layer, expert);
  if (!e)
    throw std::runtime_error("moe_offload: release of unregistered slot (layer " +
                             std::to_string(layer) + ", expert " + std::to_string(expert) + ")");
  if (e->refs <= 0)
    throw std::runtime_error("moe_offload: release without acquire (layer " +
                             std::to_string(layer) + ", expert " + std::to_string(expert) + ")");
  --e->refs;
  if (e->refs == 0 && e->state == SlotState::Device) {
    // The caller may have queued kernels that still read these device bytes, so
    // mark the compute-stream position: eviction waits for it before freeing.
    if (!e->used) e->used = std::make_unique<cuda::Event>();
    e->used->record();
    e->used_live = true;
  }
}

bool MoeOffloadRuntime::prefetch(int layer, int expert) {
  Impl& d = *impl_;
  Entry* e = d.find(layer, expert);
  if (!e) return false;
  if (e->state != SlotState::HostOnly) {
    ++d.stats.prefetch_dedup;
    return false;
  }
  const bool warm_tier = true;
  const bool wait_for_slot = false;  // prefetch never blocks on a copy it issues
  if (!d.copy_in(*e, warm_tier, CopyMode::AsyncFire, wait_for_slot)) {
    ++d.stats.prefetch_skipped;
    return false;
  }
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
  // individual event wait, and return their staging slots to the pool.
  for (auto& kv : d.entries) {
    Entry& e = kv.second;
    if (e.state != SlotState::CopyInFlight) continue;
    e.copied.synchronize();  // no-op: already complete after the stream sync
    e.state = SlotState::Device;
    d.release_slot(e);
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
    d.release_slot(*e);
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

int MoeOffloadRuntime::pool_slots() const { return impl_->pool_limit(); }

size_t MoeOffloadRuntime::staged_host_bytes() const {
  size_t n = 0;
  for (const auto& s : impl_->pool)
    if (s.buf) n += s.buf->size();
  return n;
}

}  // namespace moe_offload
