#!/usr/bin/env python3
"""Three-deep pinned host ring: ready layer k+2's bytes one layer ahead so the H2D copy for
layer k+2 can start immediately when compute(k) finishes, and the host memcpy for k+3 hides
behind compute(k+1).  Removes the ~60-77 ms host-memcpy delay that currently delays every
streamed layer's DMA (measured ~+68 ms/layer on the 35B).

Device slots stay 2 (layer k -> slot k%2); the host ring is 3 deep (layer k -> ring k%3).

  activate : prepare ring 0,1,2; issue H2D 0 -> slot0, H2D 1 -> slot1
  end(k)   : (done_ev(k%2) recorded by the caller) prepare ring k+3; issue H2D k+2
  begin(k) : device-wait ev[k%2] (unchanged)
"""
import sys

def patch(path, pairs):
    s = open(path, encoding='utf-8').read()
    for old, new in pairs:
        n = s.count(old)
        assert n == 1, (path, old[:70], n)
        s = s.replace(old, new)
    open(path, 'w', encoding='utf-8', newline='\n').write(s)
    print('patched', path)

patch('include/engine/runner.h', [
('''  cuda::PinnedBuffer prefill_stream_host_[2][3];''',
 '''  cuda::PinnedBuffer prefill_stream_host_[3][3];  // 3-deep pinned ring (layer k -> k%3)'''),
('''  int prefill_stream_planned_layers_ = -1;''',
 '''  int prefill_stream_planned_layers_ = -1;
  bool prefill_stream_ring_ready_[3] = {false, false, false};'''),
('''  void grouped_prefill_moe(int layer, int n_tokens, const std::vector<int>& exp_off,
                           const int* d_idx_base, const float* d_w_base);''',
 '''  void prefill_stream_prepare_ring(int k);
  void prefill_stream_issue_upload(int k);
  void grouped_prefill_moe(int layer, int n_tokens, const std::vector<int>& exp_off,
                           const int* d_idx_base, const float* d_w_base);'''),
])

P = 'src/runner.cpp'
s = open(P, encoding='utf-8').read()

# A. activate: the pinned ring is allocated lazily by prepare_ring()
old = '''      if (prefill_stream_slab_[slot][part].size() < need)
        prefill_stream_slab_[slot][part] = cuda::Buffer(need);
      if (prefill_stream_host_[slot][part].size() < need)
        prefill_stream_host_[slot][part].resize(need);'''
assert s.count(old) == 1
s = s.replace(old, '''      if (prefill_stream_slab_[slot][part].size() < need)
        prefill_stream_slab_[slot][part] = cuda::Buffer(need);''')

# B. prime the 3-deep ring in the pinned mode (pageable path unchanged)
old = '''  // prime both slots: layer 0 while the first GPU-resident layers run, layer 1 next.
  // BUGFIX: next_ must advance past the primed layers, otherwise end(0) re-uploads layer 0
  // into slot 0 and every layer k>=2 runs with the weights of layer k-2.
  int primed = 0;
  for (int k = 0; k < 2 && k < static_cast<int>(prefill_stream_layers_.size()); ++k) {
    prefill_stream_schedule_upload(k);
    ++primed;
  }
  prefill_stream_next_ = primed;'''
assert s.count(old) == 1
s = s.replace(old, '''  static const bool pinned_ring = ENGINE_ENV_ON("ENGINE_PFSTREAM_PINNED");
  if (pinned_ring) {
    const int n_layers = static_cast<int>(prefill_stream_layers_.size());
    for (int k = 0; k < std::min(3, n_layers); ++k) prefill_stream_prepare_ring(k);
    for (int k = 0; k < std::min(2, n_layers); ++k) prefill_stream_issue_upload(k);
    prefill_stream_next_ = std::min(2, n_layers);
  } else {
    // prime both slots: layer 0 while the first GPU-resident layers run, layer 1 next.
    // next_ must advance past the primed layers, otherwise end(0) re-uploads layer 0 into
    // slot 0 and every layer k>=2 runs with the weights of layer k-2.
    int primed = 0;
    for (int k = 0; k < 2 && k < static_cast<int>(prefill_stream_layers_.size()); ++k) {
      prefill_stream_schedule_upload(k);
      ++primed;
    }
    prefill_stream_next_ = primed;
  }''')

# C. end_layer: pinned ring bookkeeping
old = '''  // Prefetch two layers ahead into the slot just released (overlaps the next layer).
  if (prefill_stream_next_ < static_cast<int>(prefill_stream_layers_.size()))
    prefill_stream_schedule_upload(prefill_stream_next_++);'''
assert s.count(old) == 1
s = s.replace(old, '''  if (ENGINE_ENV_ON("ENGINE_PFSTREAM_PINNED")) {
    const int n_layers = static_cast<int>(prefill_stream_layers_.size());
    // Host-copy layer k+3 (hidden behind compute(k+1)), then start the DMA for layer k+2
    // (it waits for this layer's compute-done event, i.e. overlaps compute(k+1)).
    if (prefill_stream_next_ + 1 < n_layers)
      prefill_stream_prepare_ring(prefill_stream_next_ + 1);
    if (prefill_stream_next_ < n_layers) prefill_stream_issue_upload(prefill_stream_next_);
    prefill_stream_next_ = std::min(n_layers, prefill_stream_next_ + 1);
    return;
  }
  // Prefetch two layers ahead into the slot just released (overlaps the next layer).
  if (prefill_stream_next_ < static_cast<int>(prefill_stream_layers_.size()))
    prefill_stream_schedule_upload(prefill_stream_next_++);''')

# D. helper implementations
old = '''bool DenseRunner::prefill_stream_begin_layer(int layer_ix) {'''
assert s.count(old) == 1
s = s.replace(old, '''// Host-copy CPU layer k's three slabs into ring slot k%3.  Pure host memcpy: it is
// scheduled one layer ahead of the DMA so it hides behind compute.
void DenseRunner::prefill_stream_prepare_ring(int k) {
  if (k < 0 || k >= static_cast<int>(prefill_stream_layers_.size())) return;
  const int ring = k % 3;
  const int layer = prefill_stream_layers_[static_cast<size_t>(k)];
  const LayerW& L = layers_[static_cast<size_t>(layer)];
  const std::array<size_t, 3>& sz = prefill_stream_layer_bytes_[static_cast<size_t>(k)];
  const size_t ne = static_cast<size_t>(ir_.moe.n_expert);
  const unsigned char* srcs[3] = {L.h_gate_bytes.data(), L.h_up_bytes.data(),
                                  L.h_down_bytes.data()};
  for (int part = 0; part < 3; ++part) {
    const size_t need = sz[part] * ne;
    if (prefill_stream_host_[ring][part].size() < need)
      prefill_stream_host_[ring][part].resize(need);
    std::memcpy(prefill_stream_host_[ring][part].data(), srcs[part], need);
  }
  prefill_stream_ring_ready_[ring] = true;
  if (ENGINE_ENV_ON("ENGINE_PREFILL_STREAM_DBG"))
    std::fprintf(stderr, "[pfstream] ring prepare k=%d ring=%d\\n", k, ring);
}

// Start the H2D copy of CPU layer k from ring slot k%3 into device slot k%2.
void DenseRunner::prefill_stream_issue_upload(int k) {
  if (k < 0 || k >= static_cast<int>(prefill_stream_layers_.size())) return;
  const int ring = k % 3;
  const int slot = k % 2;
  const std::array<size_t, 3>& sz = prefill_stream_layer_bytes_[static_cast<size_t>(k)];
  const size_t ne = static_cast<size_t>(ir_.moe.n_expert);
  if (prefill_stream_done_live_[slot]) {
    prefill_stream_done_ev_[slot].stream_wait(prefill_stream_copy_);
    prefill_stream_done_live_[slot] = false;
  }
  void* saved = cuda::current_stream();
  cuda::set_stream(prefill_stream_copy_);
  prefill_stream_slab_[slot][0].upload_async(prefill_stream_host_[ring][0].data(), sz[0] * ne);
  prefill_stream_slab_[slot][1].upload_async(prefill_stream_host_[ring][1].data(), sz[1] * ne);
  prefill_stream_slab_[slot][2].upload_async(prefill_stream_host_[ring][2].data(), sz[2] * ne);
  prefill_stream_ev_[slot].record_on(prefill_stream_copy_);
  prefill_stream_ev_live_[slot] = true;
  prefill_stream_ring_ready_[ring] = false;
  cuda::set_stream(saved);
  if (ENGINE_ENV_ON("ENGINE_PREFILL_STREAM_DBG"))
    std::fprintf(stderr, "[pfstream] ring upload k=%d ring=%d slot=%d\\n", k, ring, slot);
}

bool DenseRunner::prefill_stream_begin_layer(int layer_ix) {''')

open(P, 'w', encoding='utf-8', newline='\n').write(s)
print('patched 3-deep pinned ring')
