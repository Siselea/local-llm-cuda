#!/usr/bin/env python3
"""Step 2: layer-major / single-pass streaming prefill (prototype, opt-in).

Engine env switch: ENGINE_PREFILL_STREAM_GPU=1.

Idea: prefill a prompt in ONE pass (rows = prompt, via --prefill-rows), and for every
CPU-placed MoE layer stream that layer's host-resident expert bytes (gate|up|down slabs,
still quantized) through a shared VRAM staging arena with a second copy stream, then run
the existing GPU expert kernels on it.  The layer's `q_experts` is replaced by temporary
views whose `raw` pointer addresses the staging slab (no 3*ne cudaMallocs per layer), and
`cpu_begin` is raised to `ne` so run_moe takes the all-GPU path.  A double-buffered slot
scheme hides the H2D copy behind the previous layer's compute:
    begin(k): host-wait the copy event of slot k%2 (normally already done)
    end(k):   record a compute-done event on the main stream, schedule upload k+2 into the
              same slot (the copy stream waits for that event, so no host sync)
"""
P = 'include/engine/runner.h'
s = open(P, encoding='utf-8').read()

# 1) QTensor: raw device pointer views -------------------------------------
old = '''    std::string type;
    int block_bytes = 0, block_elems = 0;
    int n_out = 0, n_in = 0;
    bool valid = false;
  };'''
assert s.count(old) == 1
s = s.replace(old, '''    std::string type;
    int block_bytes = 0, block_elems = 0;
    int n_out = 0, n_in = 0;
    bool valid = false;
    // Prefill expert streaming: when non-null, matmul reads the quantized slab from this
    // device pointer instead of `data` (the streaming arena slices one per-layer buffer
    // into per-expert views instead of allocating 3*ne buffers).
    const unsigned char* raw = nullptr;
    const unsigned char* data_ptr() const {
      return raw ? raw : static_cast<const unsigned char*>(data.data());
    }
    uint64_t data_bytes() const {
      if (!raw) return data.size();
      const uint64_t blocks = (static_cast<uint64_t>(n_out) * static_cast<uint64_t>(n_in)) /
                              static_cast<uint64_t>(block_elems);
      return blocks * static_cast<uint64_t>(block_bytes);
    }
  };''')

# 2) streaming state + helpers (next to prefill_graph_) --------------------
old = '  bool prefill_graph_ = true;\n'
assert s.count(old) == 1
s = s.replace(old, '''  bool prefill_graph_ = true;

  // ---- prefill expert streaming (prototype; ENGINE_PREFILL_STREAM_GPU=1) ----
  bool prefill_stream_gpu_ = false;
  bool prefill_stream_active_ = false;
  void* prefill_stream_copy_ = nullptr;          // dedicated H2D copy stream
  cuda::Event prefill_stream_ev_[2];             // copy-complete events (per slot)
  bool prefill_stream_ev_live_[2] = {false, false};
  cuda::Event prefill_stream_done_ev_[2];        // compute-done events (per slot)
  bool prefill_stream_done_live_[2] = {false, false};
  cuda::Buffer prefill_stream_slab_[2][3];       // [slot][gate, up, down]
  size_t prefill_stream_bytes_[3] = {0, 0, 0};
  std::vector<int> prefill_stream_layers_;       // CPU MoE layers, pipeline order
  int prefill_stream_next_ = 0;                  // next index into prefill_stream_layers_
  std::vector<QTensor> prefill_stream_q_;        // temporary views installed on the layer
  std::vector<QTensor> prefill_stream_q_saved_;  // the layer's original q_experts (empty)
  int prefill_stream_installed_ = -1;
  int prefill_stream_installed_k_ = -1;
  int prefill_stream_saved_cpu_begin_ = -1;
  void prefill_stream_activate();
  void prefill_stream_deactivate();
  void prefill_stream_schedule_upload(int k);
  bool prefill_stream_begin_layer(int layer_ix);
  void prefill_stream_end_layer();
''')
open(P, 'w', encoding='utf-8', newline='\n').write(s)
print('runner.h: QTensor raw views + streaming state')

# ------------------------------------------------------------------ runner.cpp
P = 'src/runner.cpp'
s = open(P, encoding='utf-8').read()

# 3) matmul/gemv: use data_ptr()/data_bytes() ------------------------------
reps = [
  ('        void* ps = static_cast<unsigned char*>(w.data.data()) + blk0 * w.block_bytes;',
   '        void* ps = const_cast<unsigned char*>(w.data_ptr()) + blk0 * w.block_bytes;'),
  ('    const long long row_bytes = w.data.size() / w.n_out;',
   '    const long long row_bytes = static_cast<long long>(w.data_bytes()) / w.n_out;'),
  ('    void* pw = w.data.data();',
   '    void* pw = const_cast<unsigned char*>(w.data_ptr());'),
  ('      const double gbs = ms > 0 ? (static_cast<double>(w.data.size()) / 1e9) / (ms / 1000.0) : 0.0;',
   '      const double gbs =\n          ms > 0 ? (static_cast<double>(w.data_bytes()) / 1e9) / (ms / 1000.0) : 0.0;'),
]
for old, new in reps:
    n = s.count(old)
    assert n >= 1, old[:50]
    s = s.replace(old, new)
# the remaining two dequant slab pointers (f16 prefill + f32 slab paths)
s = s.replace('        void* ps = static_cast<unsigned char*>(w.data.data()) + blk0 * w.block_bytes;',
              '        void* ps = const_cast<unsigned char*>(w.data_ptr()) + blk0 * w.block_bytes;')
print('matmul: data_ptr/data_bytes patched (%d w.data sites left: %d)' %
      (len(reps), s.count('w.data.data()') + s.count('w.data.size()')))

# 4) ctor: env switch -----------------------------------------------------
old = '  prefill_graph_ = cfg.get_bool("prefill_graph");\n'
assert s.count(old) == 1
s = s.replace(old, '''  prefill_graph_ = cfg.get_bool("prefill_graph");
  // Prefill expert streaming (prototype): single-pass prefill with the CPU-resident
  // experts streamed through a VRAM staging arena.  Env-only for now; the flag must
  // never change the default path.
  prefill_stream_gpu_ = ENGINE_ENV_ON("ENGINE_PREFILL_STREAM_GPU");
  if (prefill_stream_gpu_) {
    // The layer loop performs host-side copies/prefetch; a chunk graph would freeze that
    // sequence.  The dense f32 mirror is not needed by this path either.
    prefill_graph_ = false;
    prefill_f32_ = false;
    std::fprintf(stderr, "[pfstream] prefill expert streaming enabled\\n");
  }
''')

# 5) dtor: destroy the copy stream ---------------------------------------
old = 'DenseRunner::~DenseRunner() {'
assert s.count(old) == 1
s = s.replace(old, '''DenseRunner::~DenseRunner() {
  if (prefill_stream_copy_) {
    cuda::destroy_stream(prefill_stream_copy_);
    prefill_stream_copy_ = nullptr;
  }''')

# 6) run_pipeline: install streaming views around the layer call ----------
old = '''    const double layer_act0 = g_prof_active_ms;
    run_layer(l, n, start_pos);
'''
assert s.count(old) == 1
s = s.replace(old, '''    const double layer_act0 = g_prof_active_ms;
    const bool streamed_here = prefill_stream_active_ && prefill_stream_begin_layer(l);
    run_layer(l, n, start_pos);
    if (streamed_here) prefill_stream_end_layer();
''')

# 7) forward_impl: activate around the single-pass pipeline ---------------
old = '''    run_pipeline(n, start_pos, last_row_only);
    if (kProfK && n == 1 && ++kProfToken >= 4)'''
assert s.count(old) == 1
s = s.replace(old, '''    // Streaming prefill is only meaningful as a single pass (one upload per layer):
    // require the prompt to fit the activation row cap (--prefill-rows).
    const bool stream_here =
        prefill_stream_gpu_ && n > 1 && n <= static_cast<int>(rows_);
    if (stream_here) prefill_stream_activate();
    run_pipeline(n, start_pos, last_row_only);
    if (stream_here) prefill_stream_deactivate();
    if (kProfK && n == 1 && ++kProfToken >= 4)''')

# 8) implementations at the end of the file --------------------------------
impl = r'''
// ======================= prefill expert streaming (prototype) ===============
// Streams the host-resident experts of every CPU-placed MoE layer through a shared VRAM
// staging arena so a single-pass prefill runs those layers entirely on the GPU.  Weight
// bytes are copied verbatim (still quantized), so the GPU kernels see exactly the same
// slabs as a GPU-resident layer.
void DenseRunner::prefill_stream_activate() {
  if (prefill_stream_active_ || ir_.moe.n_expert <= 0) return;
  const int ne = ir_.moe.n_expert;
  prefill_stream_layers_.clear();
  for (int l = 0; l < ir_.n_layer; ++l) {
    const LayerW& L = layers_[static_cast<size_t>(l)];
    if (L.is_moe && L.cpu_begin == 0 && !L.h_gate_bytes.empty() && !L.h_up_bytes.empty() &&
        !L.h_down_bytes.empty())
      prefill_stream_layers_.push_back(l);
  }
  if (prefill_stream_layers_.empty()) return;
  const LayerW& L0 = layers_[static_cast<size_t>(prefill_stream_layers_[0])];
  const size_t g = static_cast<size_t>(expert_inter_) * static_cast<size_t>(hidden_) /
                   static_cast<size_t>(L0.h_be_g) * static_cast<size_t>(L0.h_bb_g);
  const size_t u = static_cast<size_t>(expert_inter_) * static_cast<size_t>(hidden_) /
                   static_cast<size_t>(L0.h_be_u) * static_cast<size_t>(L0.h_bb_u);
  const size_t d = static_cast<size_t>(hidden_) * static_cast<size_t>(expert_inter_) /
                   static_cast<size_t>(L0.h_be_d) * static_cast<size_t>(L0.h_bb_d);
  // Every streamable layer must use the same expert layout (same per-expert slab sizes).
  for (int l : prefill_stream_layers_) {
    const LayerW& L = layers_[static_cast<size_t>(l)];
    if (L.h_gate_bytes.size() != g * static_cast<size_t>(ne) ||
        L.h_up_bytes.size() != u * static_cast<size_t>(ne) ||
        L.h_down_bytes.size() != d * static_cast<size_t>(ne)) {
      std::fprintf(stderr, "[pfstream] layer %d has an unexpected expert layout; disabled\n",
                   l);
      return;
    }
  }
  if (!prefill_stream_copy_) prefill_stream_copy_ = cuda::create_stream();
  prefill_stream_bytes_[0] = g;
  prefill_stream_bytes_[1] = u;
  prefill_stream_bytes_[2] = d;
  for (int slot = 0; slot < 2; ++slot) {
    if (prefill_stream_slab_[slot][0].size() < g) prefill_stream_slab_[slot][0] = cuda::Buffer(g);
    if (prefill_stream_slab_[slot][1].size() < u) prefill_stream_slab_[slot][1] = cuda::Buffer(u);
    if (prefill_stream_slab_[slot][2].size() < d) prefill_stream_slab_[slot][2] = cuda::Buffer(d);
    prefill_stream_ev_live_[slot] = false;
    prefill_stream_done_live_[slot] = false;
  }
  prefill_stream_next_ = 0;
  // prime both slots: layer 0 while the first GPU-resident layers run, layer 1 next.
  for (int k = 0; k < 2 && k < static_cast<int>(prefill_stream_layers_.size()); ++k)
    prefill_stream_schedule_upload(k);
  prefill_stream_active_ = true;
  std::fprintf(stderr, "[pfstream] active: %zu CPU MoE layers, %zu MiB/layer staged\n",
               prefill_stream_layers_.size(), (g + u + d) / 1048576);
}

void DenseRunner::prefill_stream_schedule_upload(int k) {
  if (k < 0 || k >= static_cast<int>(prefill_stream_layers_.size())) return;
  const int slot = k % 2;
  const int layer = prefill_stream_layers_[static_cast<size_t>(k)];
  const LayerW& L = layers_[static_cast<size_t>(layer)];
  // The slot may still be read by the previous layer's compute: make the copy stream
  // wait for that layer's compute-done event (device-side, no host block).
  if (prefill_stream_done_live_[slot]) {
    prefill_stream_done_ev_[slot].stream_wait(prefill_stream_copy_);
    prefill_stream_done_live_[slot] = false;
  }
  void* saved = cuda::current_stream();
  cuda::set_stream(prefill_stream_copy_);
  prefill_stream_slab_[slot][0].upload_async(L.h_gate_bytes.data(), prefill_stream_bytes_[0]);
  prefill_stream_slab_[slot][1].upload_async(L.h_up_bytes.data(), prefill_stream_bytes_[1]);
  prefill_stream_slab_[slot][2].upload_async(L.h_down_bytes.data(), prefill_stream_bytes_[2]);
  prefill_stream_ev_[slot].record_on(prefill_stream_copy_);
  prefill_stream_ev_live_[slot] = true;
  cuda::set_stream(saved);
  if (ENGINE_ENV_ON("ENGINE_PREFILL_STREAM_DBG"))
    std::fprintf(stderr, "[pfstream] upload layer %d -> slot %d (%zu MiB)\n", layer, slot,
                 (prefill_stream_bytes_[0] + prefill_stream_bytes_[1] +
                  prefill_stream_bytes_[2]) / 1048576);
}

bool DenseRunner::prefill_stream_begin_layer(int layer_ix) {
  if (!prefill_stream_active_) return false;
  const auto it = std::find(prefill_stream_layers_.begin(), prefill_stream_layers_.end(),
                            layer_ix);
  if (it == prefill_stream_layers_.end()) return false;
  const int k = static_cast<int>(it - prefill_stream_layers_.begin());
  const int slot = k % 2;
  const auto w0 = std::chrono::steady_clock::now();
  if (prefill_stream_ev_live_[slot]) prefill_stream_ev_[slot].synchronize();
  const double wait_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
  if (ENGINE_ENV_ON("ENGINE_PREFILL_STREAM_DBG"))
    std::fprintf(stderr, "[pfstream] begin layer %d k=%d slot=%d wait=%.2f ms\n", layer_ix, k,
                 slot, wait_ms);
  LayerW& L = layers_[static_cast<size_t>(layer_ix)];
  const int ne = ir_.moe.n_expert;
  prefill_stream_q_.clear();
  prefill_stream_q_.reserve(static_cast<size_t>(ne) * 3);
  const int n_out[3] = {expert_inter_, expert_inter_, hidden_};
  const int n_in[3] = {hidden_, hidden_, expert_inter_};
  const std::string types[3] = {L.h_type_g, L.h_type_u, L.h_type_d};
  const int bbs[3] = {L.h_bb_g, L.h_bb_u, L.h_bb_d};
  const int bes[3] = {L.h_be_g, L.h_be_u, L.h_be_d};
  for (int e = 0; e < ne; ++e) {
    for (int part = 0; part < 3; ++part) {
      QTensor q;
      q.type = types[part];
      q.block_bytes = bbs[part];
      q.block_elems = bes[part];
      q.n_out = n_out[part];
      q.n_in = n_in[part];
      q.valid = true;
      q.raw = static_cast<const unsigned char*>(prefill_stream_slab_[slot][part].data()) +
              static_cast<size_t>(e) * prefill_stream_bytes_[part];
      prefill_stream_q_.push_back(std::move(q));
    }
  }
  prefill_stream_q_saved_.swap(L.q_experts);
  L.q_experts.swap(prefill_stream_q_);
  prefill_stream_saved_cpu_begin_ = L.cpu_begin;
  L.cpu_begin = ne;   // every expert is "GPU-resident" for this pass
  prefill_stream_installed_ = layer_ix;
  prefill_stream_installed_k_ = k;
  return true;
}

void DenseRunner::prefill_stream_end_layer() {
  if (prefill_stream_installed_ < 0) return;
  LayerW& L = layers_[static_cast<size_t>(prefill_stream_installed_)];
  const int slot = prefill_stream_installed_k_ % 2;
  // Record that this layer's compute is done on the main stream; the copy stream will
  // wait for it before overwriting the slot.
  prefill_stream_done_ev_[slot].record_on(cuda::current_stream());
  prefill_stream_done_live_[slot] = true;
  L.cpu_begin = prefill_stream_saved_cpu_begin_;
  prefill_stream_q_.swap(L.q_experts);
  prefill_stream_q_.clear();
  prefill_stream_q_saved_.swap(L.q_experts);
  prefill_stream_installed_ = -1;
  prefill_stream_installed_k_ = -1;
  // Prefetch two layers ahead into the slot just released (overlaps the next layer).
  if (prefill_stream_next_ < static_cast<int>(prefill_stream_layers_.size()))
    prefill_stream_schedule_upload(prefill_stream_next_++);
}

void DenseRunner::prefill_stream_deactivate() {
  if (!prefill_stream_active_) return;
  prefill_stream_active_ = false;
  for (int slot = 0; slot < 2; ++slot) {
    if (prefill_stream_ev_live_[slot]) {
      prefill_stream_ev_[slot].synchronize();
      prefill_stream_ev_live_[slot] = false;
    }
  }
  if (ENGINE_ENV_ON("ENGINE_PREFILL_STREAM_DBG"))
    std::fprintf(stderr, "[pfstream] deactivated\n");
}
'''
# append before the final namespace close of runner.cpp
marker = '\n}  // namespace runner\n'
assert s.count(marker) == 1, s[-200:]
s = s.replace(marker, impl + marker)
open(P, 'w', encoding='utf-8', newline='\n').write(s)
print('runner.cpp: streaming prefill implemented')
