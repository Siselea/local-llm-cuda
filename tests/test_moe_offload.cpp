// test_moe_offload.cpp -- unit + GGUF integration tests for the MoE expert
// offload runtime (team task t5).
//
// Usage: test_moe_offload [fixture_dir]
//   fixture_dir  output of tests/make_tiny_gguf_moe.py
//                (default build/fixtures/tiny_gguf_moe)
//
// Skips cleanly (exit 0) when no CUDA device is available -- CI builds run on
// GPU-less Windows runners, matching tests/test_gguf_moe_offload.cpp.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/cuda.h"
#include "engine/gguf.h"
#include "engine/moe_offload.h"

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
  std::printf("  %-22s %s\n", name, ok ? "PASS" : "FAIL");
  return ok;
}

// Deterministic pseudo-random bytes (LCG; no <random> seeding surprises).
std::vector<unsigned char> blob(size_t n, uint32_t seed) {
  std::vector<unsigned char> v(n);
  uint64_t s = uint64_t(seed) * 6364136223846793005ull + 1442695040888963407ull;
  for (size_t i = 0; i < n; ++i) {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    v[i] = static_cast<unsigned char>(s >> 33);
  }
  return v;
}

using moe_offload::MoeOffloadRuntime;
using moe_offload::OffloadConfig;
using moe_offload::SlotState;

void test_roundtrip_and_stats() {
  OffloadConfig cfg;
  cfg.hot_budget_bytes = 1 << 20;
  cfg.warm_budget_bytes = 1 << 20;
  MoeOffloadRuntime r(cfg);
  auto a = blob(4096, 1);
  auto b = blob(1024, 2);
  r.register_expert(0, 0, a.data(), a.size());
  r.register_expert(0, 1, b.data(), b.size());
  check(r.n_registered() == 2, "roundtrip: registered count");

  check(r.acquire(0, 0, false) != nullptr, "roundtrip: sync acquire a");
  check(r.stats().copies_sync == 1 && r.stats().copies_async == 0, "roundtrip: sync copy counted");
  std::vector<unsigned char> back(4096);
  check(r.download_expert(0, 0, back.data()), "roundtrip: download a");
  check(back == a, "roundtrip: a bit-exact");

  check(r.acquire(0, 1) != nullptr, "roundtrip: async acquire b");
  check(r.stats().copies_async == 1, "roundtrip: async copy counted");
  std::vector<unsigned char> back_b(1024);
  check(r.download_expert(0, 1, back_b.data()), "roundtrip: download b");
  check(back_b == b, "roundtrip: b bit-exact");

  check(r.acquire(0, 0) != nullptr && r.acquire(0, 1) != nullptr, "roundtrip: re-acquire hits");
  check(r.stats().acquire_misses == 2 && r.stats().acquire_hits == 2, "roundtrip: hit/miss counts");
  check(r.stats().bytes_h2d == 5120, "roundtrip: bytes_h2d");
  check(r.stats().resident_hot_bytes == 5120 && r.stats().resident_warm_bytes == 0,
        "roundtrip: hot bytes");
  check(r.slot_info(0, 0).warm == false, "roundtrip: acquire inserts hot");
  check(r.resident_experts() == 2 && r.resident_bytes() == 5120, "roundtrip: resident counts");
  r.release(0, 0);
  r.release(0, 1);
}

void test_lru_eviction() {
  OffloadConfig cfg;
  cfg.hot_budget_bytes = 2 * 4096;  // exactly two 4 KiB experts
  cfg.warm_budget_bytes = 2 * 4096;
  MoeOffloadRuntime r(cfg);
  auto x = blob(4096, 11);
  r.register_expert(0, 0, x.data(), x.size());
  r.register_expert(0, 1, x.data(), x.size());
  r.register_expert(0, 2, x.data(), x.size());

  check(r.acquire(0, 0) != nullptr, "lru: acquire 0");
  r.release(0, 0);
  check(r.acquire(0, 1) != nullptr, "lru: acquire 1");
  r.release(0, 1);
  check(r.acquire(0, 2) != nullptr, "lru: acquire 2 evicts LRU 0");
  r.release(0, 2);
  check(r.slot_info(0, 0).state == SlotState::HostOnly, "lru: 0 evicted");
  check(r.slot_info(0, 1).state == SlotState::Device, "lru: 1 resident");
  check(r.slot_info(0, 2).state == SlotState::Device, "lru: 2 resident");
  check(r.stats().evictions == 1, "lru: one eviction");

  check(r.acquire(0, 0) != nullptr, "lru: re-acquire 0 evicts 1");
  r.release(0, 0);
  check(r.slot_info(0, 1).state == SlotState::HostOnly, "lru: 1 evicted second");
  check(r.stats().evictions == 2, "lru: two evictions");
  std::vector<unsigned char> back(4096);
  check(r.download_expert(0, 0, back.data()) && back == x, "lru: recopy bit-exact");
}

void test_refcount_protection() {
  OffloadConfig cfg;
  cfg.hot_budget_bytes = 4096;  // one expert
  cfg.warm_budget_bytes = 4096;
  MoeOffloadRuntime r(cfg);
  auto x = blob(4096, 21);
  r.register_expert(0, 0, x.data(), x.size());
  r.register_expert(0, 1, x.data(), x.size());

  check(r.acquire(0, 0) != nullptr, "refs: acquire A");            // refs=1, never released
  check(r.acquire(0, 1) != nullptr, "refs: acquire B overshoots"); // A in use -> no victim
  check(r.slot_info(0, 0).state == SlotState::Device, "refs: in-use A survives pressure");
  check(r.slot_info(0, 1).state == SlotState::Device, "refs: B resident (overshoot)");
  check(r.stats().evictions == 0, "refs: nothing evicted while A referenced");
  check(r.stats().evictions_overshoot >= 1, "refs: overshoot counted");
  check(r.evict(0, 0) == false, "refs: explicit evict refused while referenced");

  r.release(0, 0);
  check(r.evict(0, 0) == true, "refs: evict works after release");
  check(r.slot_info(0, 0).state == SlotState::HostOnly, "refs: A host-only again");
  r.release(0, 1);
}

void test_tier_promotion() {
  OffloadConfig cfg;
  cfg.promote_after = 2;
  MoeOffloadRuntime r(cfg);
  auto x = blob(2048, 31);
  r.register_expert(0, 0, x.data(), x.size());

  check(r.prefetch(0, 0), "tiers: prefetch issued");
  r.wait_copies();
  check(r.slot_info(0, 0).state == SlotState::Device, "tiers: prefetch resident");
  check(r.slot_info(0, 0).warm == true, "tiers: prefetch lands warm");

  check(r.acquire(0, 0) != nullptr, "tiers: first acquire");
  r.release(0, 0);
  check(r.slot_info(0, 0).warm == true && r.stats().promotions == 0, "tiers: not yet promoted");
  check(r.acquire(0, 0) != nullptr, "tiers: second acquire");
  r.release(0, 0);
  check(r.slot_info(0, 0).warm == false, "tiers: promoted to hot");
  check(r.stats().promotions == 1, "tiers: promotion counted");
  check(r.stats().resident_warm_bytes == 0 && r.stats().resident_hot_bytes == 2048,
        "tiers: bytes moved");
  std::vector<unsigned char> back(2048);
  check(r.download_expert(0, 0, back.data()) && back == x, "tiers: still bit-exact");
}

void test_async_prefetch() {
  OffloadConfig cfg;
  MoeOffloadRuntime r(cfg);
  auto x = blob(256 * 1024, 41);
  r.register_expert(0, 0, x.data(), x.size());

  check(r.prefetch(0, 0), "async: prefetch issued");
  check(r.stats().prefetch_issued == 1 && r.stats().copies_async == 1, "async: copy issued");
  check(r.slot_info(0, 0).state == SlotState::CopyInFlight, "async: in flight before wait");
  check(r.prefetch(0, 0) == false, "async: duplicate prefetch refused");
  check(r.stats().prefetch_dedup == 1, "async: dedup counted");
  check(r.prefetch(5, 5) == false, "async: unregistered prefetch refused");

  check(r.acquire(0, 0) != nullptr, "async: acquire waits out the copy");
  check(r.stats().acquire_blocked == 1, "async: blocked acquire counted");
  check(r.stats().acquire_hits == 1 && r.stats().prefetch_hits == 1, "async: hit counted");
  check(r.slot_info(0, 0).state == SlotState::Device, "async: resident after wait");
  std::vector<unsigned char> back(x.size());
  check(r.download_expert(0, 0, back.data()) && back == x, "async: bit-exact after async copy");
  r.wait_copies();
}

void test_prefetch_next_layer() {
  OffloadConfig cfg;
  cfg.prefetch_depth = 2;
  MoeOffloadRuntime r(cfg);
  auto x = blob(512, 51);
  for (int e = 0; e < 3; ++e) r.register_expert(1, e, x.data(), x.size());

  int trace[] = {1, 1, 2};
  r.observe(1, trace, 3);  // layer 1 hot experts: 1 (x2), 2 (x1)
  int issued = r.prefetch_next_layer(0, 2);
  check(issued == 2, "nextlayer: two copies issued");
  r.wait_copies();
  check(r.slot_info(1, 1).state == SlotState::Device, "nextlayer: expert 1 resident");
  check(r.slot_info(1, 2).state == SlotState::Device, "nextlayer: expert 2 resident");
  check(r.slot_info(1, 0).state == SlotState::HostOnly, "nextlayer: expert 0 not prefetched");
  check(r.slot_info(1, 1).warm == true, "nextlayer: prefetch is warm");
}

void test_predictor() {
  moe_offload::PrefetchPredictor p;
  int ids[] = {2, 2, 2, 1, 1, 0};  // 2:3, 1:2, 0:1 -- unambiguous top-2
  p.observe(0, ids, 6);
  auto top = p.predict(0, 2);
  check(top.size() == 2 && top[0] == 2 && top[1] == 1, "predictor: top-2 order");
  check(p.predict(1, 2).empty(), "predictor: unknown layer empty");
  check(p.predict(0, 0).empty(), "predictor: k=0 empty");
  int seven[] = {7, 7};
  p.observe(3, seven, 2);
  auto one = p.predict(3, 1);
  check(one.size() == 1 && one[0] == 7, "predictor: single pick");
  p.set_decay(0.0);  // next observe wipes layer 0's trace
  int zero[] = {0};
  p.observe(0, zero, 1);
  auto after = p.predict(0, 4);
  check(after.size() == 1 && after[0] == 0, "predictor: decay resets history");
}

void test_gguf_roundtrip(const std::string& dir) {
  std::string model_path = dir + "/model.gguf";
  {
    std::ifstream probe(model_path, std::ios::binary);
    if (!probe) {
      std::printf("  gguf_roundtrip        SKIP (no %s -- run tests/make_tiny_gguf_moe.py)\n",
                  model_path.c_str());
      return;
    }
  }
  gguf::Model m = gguf::read(model_path);
  int64_t n_expert = m.get_int("llama.expert_count", 0);
  check(n_expert == 4, "gguf: expert_count == 4");
  if (n_expert <= 0) return;

  struct Fused {
    const gguf::TensorInfo* gate = nullptr;
    const gguf::TensorInfo* up = nullptr;
    const gguf::TensorInfo* down = nullptr;
  };
  std::map<int, Fused> layers;
  const std::string suffix = "_exps.weight";
  for (const gguf::TensorInfo& t : m.tensors) {
    if (t.name.compare(0, 4, "blk.") != 0) continue;
    size_t pos = t.name.find(suffix);
    if (pos == std::string::npos || pos + suffix.size() != t.name.size()) continue;
    int layer = std::atoi(t.name.c_str() + 4);
    size_t ffn = t.name.find("ffn_", 4);
    if (ffn == std::string::npos || ffn + 4 > pos) continue;
    std::string proj = t.name.substr(ffn + 4, pos - (ffn + 4));
    Fused& f = layers[layer];
    if (proj == "gate") f.gate = &t;
    else if (proj == "up") f.up = &t;
    else if (proj == "down") f.down = &t;
  }
  check(layers.size() == 2, "gguf: two MoE layers found");
  for (const auto& kv : layers)
    check(kv.second.gate && kv.second.up && kv.second.down, "gguf: gate/up/down present");
  if (layers.empty()) return;

  // Per-expert host blobs: fused gate|up|down slices concatenated expert-major.
  std::vector<std::vector<unsigned char>> blobs;
  int n_layers = 0;
  {
    std::ifstream f(model_path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot reopen " + model_path);
    int max_layer = -1;
    for (const auto& kv : layers) max_layer = std::max(max_layer, kv.first);
    n_layers = max_layer + 1;
    blobs.assign(size_t(n_layers) * size_t(n_expert), std::vector<unsigned char>());
    for (const auto& kv : layers) {
      int L = kv.first;
      const Fused& fu = kv.second;
      uint64_t per = fu.gate->nbytes / uint64_t(n_expert);
      check(fu.gate->nbytes % uint64_t(n_expert) == 0, "gguf: gate divisible by experts");
      check(fu.up->nbytes == fu.gate->nbytes && fu.down->nbytes == fu.gate->nbytes,
            "gguf: projections share size");
      for (int64_t e = 0; e < n_expert; ++e) {
        std::vector<unsigned char>& b = blobs[size_t(L) * size_t(n_expert) + size_t(e)];
        b.resize(3 * per);
        const gguf::TensorInfo* parts[3] = {fu.gate, fu.up, fu.down};
        for (int p = 0; p < 3; ++p) {
          f.seekg(std::streamoff(m.data_offset + parts[p]->offset + uint64_t(e) * per));
          f.read(reinterpret_cast<char*>(b.data()) + size_t(p) * per, std::streamsize(per));
          check(f.gcount() == std::streamsize(per), "gguf: slice read");
        }
      }
    }
  }

  MoeOffloadRuntime r;  // default budgets: far above the tiny fixture
  for (int L = 0; L < n_layers; ++L)
    for (int64_t e = 0; e < n_expert; ++e) {
      const std::vector<unsigned char>& b =
          blobs[size_t(L) * size_t(n_expert) + size_t(e)];
      r.register_expert(L, int(e), b.data(), b.size());
    }
  check(r.n_registered() == n_layers * int(n_expert), "gguf: all experts registered");

  // Layer 1 through the predictor-driven async path.
  std::vector<int> ids((size_t(n_expert)));
  for (int64_t e = 0; e < n_expert; ++e) ids[size_t(e)] = int(e);
  r.observe(1, ids.data(), int(ids.size()));
  int issued = r.prefetch_next_layer(0, int(ids.size()));
  check(issued == int(ids.size()), "gguf: prefetch_next_layer issued all");
  r.wait_copies();
  for (int64_t e = 0; e < n_expert; ++e) {
    const std::vector<unsigned char>& expect = blobs[size_t(1) * size_t(n_expert) + size_t(e)];
    check(r.slot_info(1, int(e)).state == SlotState::Device, "gguf: layer1 resident");
    std::vector<unsigned char> back(expect.size());
    check(r.download_expert(1, int(e), back.data()), "gguf: layer1 download");
    check(back == expect, "gguf: layer1 bit-exact");
  }
  // Layer 0 through the synchronous acquire path.
  for (int64_t e = 0; e < n_expert; ++e) {
    const std::vector<unsigned char>& expect = blobs[size_t(e)];
    check(r.acquire(0, int(e), false) != nullptr, "gguf: layer0 sync acquire");
    std::vector<unsigned char> back(expect.size());
    check(r.download_expert(0, int(e), back.data()), "gguf: layer0 download");
    check(back == expect, "gguf: layer0 bit-exact");
    r.release(0, int(e));
  }
}

// --- t9: lazy file-backed expert sources ------------------------------------
// Register per-expert file descriptors (no host copy, no I/O at load), then
// prove the bytes are read from the file at acquire time, land on the device
// bit-exactly, are re-read after an eviction, and that the shared pinned
// staging pool stays bounded by its slot count instead of the model size.
void test_lazy_file_sources() {
  const int kExperts = 6;
  const size_t kGate = 4096, kUp = 4096, kDown = 2048;
  const size_t kExpert = kGate + kUp + kDown;
  const size_t kPad = 512;
  const char* path = "build/t9_lazy_source.bin";

  // File layout mirrors one GGUF layer: three expert-major slabs at unrelated
  // offsets (gate | pad | up | pad | down), so every expert source is a
  // three-segment descriptor rather than one contiguous range.
  const size_t off_g = 0;
  const size_t off_u = off_g + kGate * kExperts + kPad;
  const size_t off_d = off_u + kUp * kExperts + kPad;
  std::vector<unsigned char> file(off_d + kDown * kExperts + kPad, 0);
  std::vector<std::vector<unsigned char>> expect;
  expect.reserve(kExperts);
  for (int e = 0; e < kExperts; ++e) {
    std::vector<unsigned char> g = blob(kGate, 100 + e);
    std::vector<unsigned char> u = blob(kUp, 200 + e);
    std::vector<unsigned char> d = blob(kDown, 300 + e);
    std::memcpy(file.data() + off_g + kGate * e, g.data(), kGate);
    std::memcpy(file.data() + off_u + kUp * e, u.data(), kUp);
    std::memcpy(file.data() + off_d + kDown * e, d.data(), kDown);
    std::vector<unsigned char> whole;
    whole.insert(whole.end(), g.begin(), g.end());
    whole.insert(whole.end(), u.begin(), u.end());
    whole.insert(whole.end(), d.begin(), d.end());
    expect.push_back(std::move(whole));
  }
  {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(file.data()),
            static_cast<std::streamsize>(file.size()));
    check(f.good(), "lazy: temp source file written");
  }

  OffloadConfig cfg;
  cfg.hot_budget_bytes = 2 * kExpert;   // two experts
  cfg.warm_budget_bytes = kExpert;
  cfg.prefetch_depth = 0;               // pool = max(2, 0 + 2) = 2 slots
  MoeOffloadRuntime r(cfg);

  for (int e = 0; e < kExperts; ++e) {
    std::vector<moe_offload::ExpertSourceSegment> segs;
    segs.push_back({path, static_cast<long long>(off_g + kGate * e), kGate});
    segs.push_back({path, static_cast<long long>(off_u + kUp * e), kUp});
    segs.push_back({path, static_cast<long long>(off_d + kDown * e), kDown});
    bool threw = false;
    try {
      r.register_expert_source(0, e, segs);
    } catch (const std::exception&) {
      threw = true;
    }
    check(!threw, "lazy: register_expert_source");
  }
  r.set_layer_layout(0, kExperts, kGate, kUp, kDown);
  check(r.n_registered() == kExperts, "lazy: all sources registered");
  // Descriptor-only registration: nothing was read or pinned up front.
  check(r.staged_host_bytes() == 0, "lazy: no staging pinned at registration");
  check(r.pool_slots() == 2, "lazy: pool slot count = max(2, depth + 2)");
  moe_offload::LayerLayout ll;
  check(r.layer_layout(0, &ll) && ll.n_experts == kExperts && ll.gate_bytes == kGate &&
            ll.up_bytes == kUp && ll.down_bytes == kDown && ll.expert_bytes() == kExpert,
        "lazy: layer layout recorded");

  // Every acquire must read the expert's three file ranges and reproduce them
  // bit-exactly on the device.
  std::vector<unsigned char> back(kExpert);
  size_t staged_peak = 0;
  for (int e = 0; e < kExperts; ++e) {
    const void* dev = r.acquire(0, e);
    check(dev != nullptr, "lazy: acquire file-backed expert");
    check(r.download_expert(0, e, back.data()) && back == expect[static_cast<size_t>(e)],
          "lazy: file bytes land bit-exactly");
    staged_peak = std::max(staged_peak, r.staged_host_bytes());
    r.release(0, e);
  }
  // Six experts went through a two-slot pool: bounded staging + slot reuse.
  check(staged_peak <= static_cast<size_t>(r.pool_slots()) * kExpert,
        "lazy: pinned staging bounded by pool, not expert count");
  check(r.staged_host_bytes() <= static_cast<size_t>(r.pool_slots()) * kExpert,
        "lazy: staging returns to the pool bound");
  check(r.stats().staging_reuses > 0, "lazy: pool slots reused across acquires");
  check(r.stats().source_read_errors == 0, "lazy: no read errors on valid sources");

  // Expert 0 has been evicted by budget pressure: acquiring it again must
  // re-read the file and still produce identical bytes.
  check(r.stats().evictions > 0, "lazy: eviction under budget pressure");
  const void* again = r.acquire(0, 0);
  check(again != nullptr, "lazy: re-acquire after eviction");
  check(r.download_expert(0, 0, back.data()) && back == expect[0],
        "lazy: re-read after eviction bit-exact");
  r.release(0, 0);

  // A source that cannot be read must degrade to acquire() == nullptr (the
  // forward path then keeps its host expert path) instead of throwing.
  r.register_expert_source(1, 0, "build/t9_missing_source.bin", 0, 1024);
  check(r.acquire(1, 0) == nullptr, "lazy: unreadable source -> nullptr");
  check(r.stats().source_read_errors >= 1, "lazy: unreadable source counted");

  // One-segment descriptor form + the "prefetch never blocks the caller"
  // contract: with both pool slots leased by in-flight prefetches, further
  // prefetches are skipped and counted instead of waiting or throwing.
  for (int e = 0; e < kExperts; ++e)
    r.register_expert_source(2, e, path, static_cast<long long>(off_g + kGate * e), kGate);
  int issued = 0;
  for (int e = 0; e < kExperts; ++e)
    if (r.prefetch(2, e)) ++issued;
  check(issued <= r.pool_slots(), "lazy: prefetch never exceeds the pool");
  check(r.stats().prefetch_skipped > 0, "lazy: prefetch skips when no slot is free");
  check(r.staged_host_bytes() <= static_cast<size_t>(r.pool_slots()) *
                                     std::max(kGate, kExpert),
        "lazy: staging still pool-bounded after prefetch");
  r.wait_copies();

  std::remove(path);
}

}  // namespace

int main(int argc, char** argv) {
  std::string fixture = argc > 1 ? argv[1] : "build/fixtures/tiny_gguf_moe";
  try {
    cuda::init();
  } catch (const std::exception& e) {
    std::printf("test_moe_offload: SKIPPED (no CUDA device: %s)\n", e.what());
    return 0;
  }
  try {
    std::printf("test_moe_offload: device=%s\n", cuda::device_info().name.c_str());
    bool ok = true;
    ok &= run("roundtrip_and_stats", test_roundtrip_and_stats);
    ok &= run("lru_eviction", test_lru_eviction);
    ok &= run("refcount_protection", test_refcount_protection);
    ok &= run("tier_promotion", test_tier_promotion);
    ok &= run("async_prefetch", test_async_prefetch);
    ok &= run("prefetch_next_layer", test_prefetch_next_layer);
    ok &= run("predictor", test_predictor);
    ok &= run("lazy_file_sources", test_lazy_file_sources);
    ok &= run("gguf_roundtrip", [&]() {
      test_gguf_roundtrip(fixture);
      return true;
    });
    if (!ok) {
      std::printf("test_moe_offload: FAILED (%d checks)\n", g_failures);
      return 1;
    }
    std::printf("test_moe_offload: PASS\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_moe_offload: error: %s\n", e.what());
    return 2;
  }
}
