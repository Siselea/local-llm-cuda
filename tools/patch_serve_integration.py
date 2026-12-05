#!/usr/bin/env python3
"""Step 3: serve integration of the streaming prefill behind config/CLI with auto mode.

* src/config.cpp : prefill_stream_gpu = auto|on|off (default auto), prefill_stream_min_tokens
                   (default 1500), prefill_stream_reserve_mb (default 2200).  The generic
                   CLI parser exposes --prefill-stream-gpu / --prefill-stream-min-tokens.
* runner         : mode read from config (env fallback already handled by the config
                   layer); auto = MoE model with CPU-resident experts and prompt >=
                   min_tokens; the auto placement keeps `reserve` free when the model has to
                   split, and the prefill row cap grows enough for a single pass when the
                   streaming budget fits; any failure falls back to the existing path.
* serve          : request path is unchanged -- each forward() decides per prompt length;
                   startup prints the resolved mode / threshold / planned GPU layers.
"""
def patch(path, pairs):
    s = open(path, encoding='utf-8').read()
    for old, new in pairs:
        assert s.count(old) == 1, (path, old[:80], s.count(old))
        s = s.replace(old, new)
    open(path, 'w', encoding='utf-8', newline='\n').write(s)
    print('patched', path)

# ---------------------------------------------------------------- config.cpp
P = 'src/config.cpp'
s = open(P, encoding='utf-8').read()
anchor = '''    {"prefill_rows_max", "ENGINE_PREFILL_ROWS_MAX", "prefill-rows-max", true, false, Type::Int,
     "4096", 1, 65536,
     "upper bound for the automatic prefill chunk growth (the chunk starts at "
     "prefill_rows and doubles while activations+KV still fit; larger chunks amortise "
     "the whole-model dequant pass)"},
'''
assert s.count(anchor) == 1
s = s.replace(anchor, anchor + '''    {"prefill_stream_gpu", "ENGINE_PREFILL_STREAM_GPU", "prefill-stream-gpu", true, false,
     Type::String, "auto", 0, 0,
     "prefill expert streaming (P/D split): auto|on|off.  Auto = MoE model whose experts "
     "do not fit VRAM (so some layers live on the CPU) and a prompt of at least "
     "prefill_stream_min_tokens tokens: the CPU layers' quantized experts are streamed "
     "through a VRAM staging arena so the prefill pass runs on the GPU.  Off never uses "
     "it; on uses it for every single-pass prefill.  Default auto."},
    {"prefill_stream_min_tokens", "ENGINE_PREFILL_STREAM_MIN_TOKENS",
     "prefill-stream-min-tokens", true, false, Type::Int, "1500", 0, 1 << 20,
     "auto mode: minimum prompt size (tokens) before streaming prefill is used; shorter "
     "prompts keep the existing chunked prefill path"},
    {"prefill_stream_reserve_mb", "ENGINE_PREFILL_STREAM_RESERVE_MB",
     "prefill-stream-reserve", true, false, Type::Int, "2200", 0, 1 << 20,
     "VRAM (MiB) the automatic placement keeps free for the streaming staging arena "
     "(two slots, one layer's experts each) when it has to split a MoE model.  Measured "
     "on the 35B: 2.2 GiB -> 7-8 GPU expert layers, which still leaves decode unchanged"},
''')
open(P, 'w', encoding='utf-8', newline='\n').write(s)
print('patched src/config.cpp')

# ---------------------------------------------------------------- runner.h
patch('include/engine/runner.h', [
('''  bool prefill_stream_gpu_ = false;''',
 '''  int prefill_stream_mode_ = 1;          // 0 off / 1 auto / 2 on (config prefill_stream_gpu)
  bool prefill_stream_gpu_ = false;      // mode != off (streaming code may be used)
  int prefill_stream_min_tokens_ = 1500; // auto mode threshold
  size_t prefill_stream_reserve_ = 0;    // bytes the auto placement keeps free
  bool prefill_stream_reserve_active_ = false;  // placement actually split + reserved
  int prefill_stream_planned_layers_ = -1;      // GPU expert layers after the reserve'''),
('''  void prefill_stream_activate();''', '''  bool prefill_stream_activate();'''),
('''  int prefill_chunk() const { return static_cast<int>(rows_); }''',
 '''  int prefill_chunk() const { return static_cast<int>(rows_); }
  // Streaming prefill state (P/D split): resolved mode (0 off / 1 auto / 2 on), the auto
  // threshold and the planned GPU expert layer count (for the serve startup banner).
  int prefill_stream_mode() const { return prefill_stream_mode_; }
  int prefill_stream_min_tokens() const { return prefill_stream_min_tokens_; }
  int planned_gpu_moe_layers() const { return gpu_moe_layers_; }'''),
])

# ---------------------------------------------------------------- runner.cpp
P = 'src/runner.cpp'
s = open(P, encoding='utf-8').read()

# 1) parse the streaming config right after the config snapshot
old = '''  auto& cfg = engine::config::Config::get();
  if (cfg.get_bool("no_graph")) use_graph_ = false;'''
assert s.count(old) == 1
s = s.replace(old, '''  auto& cfg = engine::config::Config::get();
  {
    // Prefill expert streaming (P/D split): auto = only for MoE models that have to offload
    // experts to the CPU and prompts of at least prefill_stream_min_tokens.  The config
    // layer already resolves CLI/env/config precedence, so the raw string is all we need.
    std::string mode = cfg.get_string("prefill_stream_gpu");
    for (char& c : mode) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (mode == "on" || mode == "1" || mode == "true" || mode == "yes") prefill_stream_mode_ = 2;
    else if (mode == "off" || mode == "0" || mode == "false" || mode == "no" || mode == "none")
      prefill_stream_mode_ = 0;
    else prefill_stream_mode_ = 1;  // "auto" (and any unknown value keeps the safe default)
    prefill_stream_min_tokens_ = static_cast<int>(cfg.get_int("prefill_stream_min_tokens"));
    if (prefill_stream_min_tokens_ < 0) prefill_stream_min_tokens_ = 0;
    const int res_mb = static_cast<int>(cfg.get_int("prefill_stream_reserve_mb"));
    prefill_stream_reserve_ = res_mb > 0 ? static_cast<size_t>(res_mb) << 20 : 0;
    prefill_stream_gpu_ = prefill_stream_mode_ != 0;
  }
  if (cfg.get_bool("no_graph")) use_graph_ = false;''')

# 2) replace the old env-only block (mode already parsed; keep the informational print)
old = '''  // Prefill expert streaming (prototype): single-pass prefill with the CPU-resident
  // experts streamed through a VRAM staging arena.  Env-only for now; the flag must
  // never change the default path.
  prefill_stream_gpu_ = ENGINE_ENV_ON("ENGINE_PREFILL_STREAM_GPU");
  if (prefill_stream_gpu_) {
    // The layer loop performs host-side copies/prefetch; a chunk graph would freeze that
    // sequence.  The dense f32 mirror is not needed by this path either.
    prefill_graph_ = false;
    prefill_f32_ = false;
    std::fprintf(stderr, "[pfstream] prefill expert streaming enabled\\n");
  }'''
assert s.count(old) == 1
s = s.replace(old, '''  if (prefill_stream_gpu_)
    std::fprintf(stderr,
                 "[pfstream] prefill expert streaming: %s (min_tokens=%d, reserve=%.0f MiB)\\n",
                 prefill_stream_mode_ == 2 ? "on" : "auto", prefill_stream_min_tokens_,
                 static_cast<double>(prefill_stream_reserve_) / 1048576.0);''')

# 3) prefill row cap: allow growing beyond prefill_rows when the streaming budget fits
old = '''    const int want_rows = static_cast<int>(rows_);
    // MoE expert bytes are NOT part of ir_.fixed_bytes() (they are placed later), yet on a
    // 35B they dominate VRAM (15 layers x 448 MiB).  Growing the prefill chunk against a
    // budget that ignores them is what pushed the 35B to "free=0 MiB" and 3-4 tok/s
    // (driver paging).  For MoE models keep the conservative default chunk.
    const bool has_experts = ir_.moe.n_expert > 0;
    const auto fits = [&](size_t rows) {
      if (has_experts && rows > static_cast<size_t>(want_rows)) return false;
      return (weights + kv_total + activation_bytes(static_cast<int>(rows)) + reserve) <=
             free_now;
    };'''
assert s.count(old) == 1
s = s.replace(old, '''    const int want_rows = static_cast<int>(rows_);
    // Streaming prefill needs the whole prompt in one pass (one upload per CPU layer);
    // pick the largest row cap for which the streaming VRAM budget still fits: fixed
    // weights + KV + activations + margins + the staging arena + at least three GPU
    // expert layers (fewer would make decode clearly worse).
    size_t stream_row_cap = 0;
    if (prefill_stream_mode_ != 0 && ir_.moe.n_expert > 0) {
      const size_t expert_bytes = static_cast<size_t>(ir_.expert_bytes());
      int n_moe = 0;
      for (const auto& ly : ir_.layers)
        if (ly.n_expert_tensors > 0) ++n_moe;
      const size_t per_layer = n_moe ? expert_bytes / static_cast<size_t>(n_moe) : 0;
      const size_t staging = std::min(
          prefill_stream_reserve_, 2 * per_layer + (256ull << 20));
      const size_t extra = static_cast<size_t>(cfg.get_int("vram_extra_reserve_mb")) << 20;
      const size_t margin = static_cast<size_t>(cfg.get_int("vram_margin_mb")) << 20;
      const size_t row_cap = std::min<size_t>(
          static_cast<size_t>(cfg.get_int("prefill_rows_max")), ctx_chunk_cap);
      for (size_t cand = row_cap; cand >= 64; cand /= 2) {
        const size_t need = weights + kv_total +
                            activation_bytes(static_cast<int>(cand)) + margin + extra +
                            staging;
        const size_t expert_budget = free_now > need ? free_now - need : 0;
        const size_t layers = per_layer ? expert_budget / per_layer : 0;
        if (layers >= 3) {
          stream_row_cap = cand;
          break;
        }
      }
      if (stream_row_cap > rows_) rows_ = stream_row_cap;
      if (stream_row_cap)
        std::fprintf(stderr,
                     "[ctx] prefill stream: rows=%zu (staging %.0f MiB, expert budget for "
                     "at least 3 GPU layers)\\n",
                     stream_row_cap, static_cast<double>(staging) / 1048576.0);
    }
    // MoE expert bytes are NOT part of ir_.fixed_bytes() (they are placed later), yet on a
    // 35B they dominate VRAM (15 layers x 448 MiB).  Growing the prefill chunk against a
    // budget that ignores them is what pushed the 35B to "free=0 MiB" and 3-4 tok/s
    // (driver paging).  For MoE models keep the conservative default chunk unless the
    // streaming budget above explicitly allows a single pass.
    const bool has_experts = ir_.moe.n_expert > 0;
    const auto fits = [&](size_t rows) {
      if (has_experts && rows > static_cast<size_t>(want_rows) && rows > stream_row_cap)
        return false;
      return (weights + kv_total + activation_bytes(static_cast<int>(rows)) + reserve) <=
             free_now;
    };''')

# 4) placement: keep the staging reserve free when the model has to split
old = '''    const size_t avail = budget > fixed + margin ? budget - fixed - margin : 0;'''
assert s.count(old) == 1
s = s.replace(old, '''    size_t avail = budget > fixed + margin ? budget - fixed - margin : 0;
    // P/D split: when this MoE model cannot keep all experts in VRAM the streaming
    // prefill path needs a staging arena; reserve it before deciding the layer count so
    // the two placements agree (and so a later request cannot run out of VRAM).
    if (prefill_stream_mode_ != 0 && expert_bytes > avail && prefill_stream_reserve_) {
      avail = avail > prefill_stream_reserve_ ? avail - prefill_stream_reserve_ : 0;
      prefill_stream_reserve_active_ = true;
    }''')
old = '''    gpu_moe_layers_ = layers_fit;
    planned_gpu_moe_layers_ = layers_fit;'''
assert s.count(old) == 1
s = s.replace(old, '''    gpu_moe_layers_ = layers_fit;
    planned_gpu_moe_layers_ = layers_fit;
    if (prefill_stream_reserve_active_) {
      prefill_stream_planned_layers_ = layers_fit;
      std::fprintf(stderr, "[placement] prefill_stream reserve=%.1f GiB -> gpu_layers=%d\\n",
                   static_cast<double>(prefill_stream_reserve_) / (1ull << 30), layers_fit);
    }''')

# 5) adaptive per-layer check keeps the same reserve free
old = '''  const size_t need = device_bytes + extra_bytes + residual + (96ull << 20) +
                      vram_extra_reserve_ +
                      (ir_.moe.n_expert > 0 ? serve_reserve_ : 0);'''
assert s.count(old) == 1
s = s.replace(old, '''  const size_t need = device_bytes + extra_bytes + residual + (96ull << 20) +
                      vram_extra_reserve_ +
                      (ir_.moe.n_expert > 0 ? serve_reserve_ : 0) +
                      (prefill_stream_reserve_active_ ? prefill_stream_reserve_ : 0);''')

# 6) auto-vram promotion keeps the reserve free too
old = '''    const size_t promo_reserve = std::max(vram_margin_floor_bytes_, vram_margin_bytes_) +
                                 vram_extra_reserve_ + serve_reserve_ + (1152ull << 20);'''
assert s.count(old) == 1
s = s.replace(old, '''    const size_t promo_reserve = std::max(vram_margin_floor_bytes_, vram_margin_bytes_) +
                                 vram_extra_reserve_ + serve_reserve_ + (1152ull << 20) +
                                 (prefill_stream_reserve_active_ ? prefill_stream_reserve_ : 0);''')

# 7) forward_impl: decide per prompt length, skip the prefill graph capture for stream runs
old = '''  const auto fwd_t_entry = std::chrono::steady_clock::now();'''
assert s.count(old) == 1
s = s.replace(old, '''  // Streaming prefill is a single-pass path: it needs the prompt to fit one chunk and
  // (in auto mode) the prompt to be long enough for the upload cost to be amortised.
  const bool stream_candidate =
      prefill_stream_gpu_ && n > 1 && n <= static_cast<int>(rows_) &&
      (prefill_stream_mode_ == 2 ||
       (prefill_stream_mode_ == 1 && n >= prefill_stream_min_tokens_));
  const auto fwd_t_entry = std::chrono::steady_clock::now();''')
old = '''  if (n > 1 && use_graph_ && pf_graph) {'''
assert s.count(old) == 1
s = s.replace(old, '''  if (n > 1 && use_graph_ && pf_graph && !stream_candidate) {''')
old = '''    const bool stream_here =
        prefill_stream_gpu_ && n > 1 && n <= static_cast<int>(rows_);
    if (stream_here) prefill_stream_activate();
    run_pipeline(n, start_pos, last_row_only);
    if (stream_here) prefill_stream_deactivate();'''
assert s.count(old) == 1
s = s.replace(old, '''    const bool stream_active = stream_candidate && prefill_stream_activate();
    if (stream_active) {
      try {
        run_pipeline(n, start_pos, last_row_only);
        prefill_stream_deactivate();
      } catch (const std::exception& e) {
        // Safety valve: a streaming problem must never fail the request.  Roll the
        // half-executed pipeline back to the start position and run the existing path.
        std::fprintf(stderr,
                     "[pfstream] WARN: streaming prefill failed (%s); falling back to the "
                     "existing path for this request\\n",
                     e.what());
        cuda::sync();
        prefill_stream_deactivate();
        if (start_pos == 0 && ir_.ssm.variant != "none") reset_kv_and_states();
        set_position(start_pos);
        run_pipeline(n, start_pos, last_row_only);
      }
    } else {
      run_pipeline(n, start_pos, last_row_only);
    }''')

open(P, 'w', encoding='utf-8', newline='\n').write(s)
print('patched src/runner.cpp')

# ---------------------------------------------------------------- activate -> bool + guard
s = open('src/runner.cpp', encoding='utf-8').read()
old = '''void DenseRunner::prefill_stream_activate() {
  if (prefill_stream_active_ || ir_.moe.n_expert <= 0) return;'''
assert s.count(old) == 1
s = s.replace(old, '''bool DenseRunner::prefill_stream_activate() {
  if (prefill_stream_active_ || prefill_stream_mode_ == 0 || ir_.moe.n_expert <= 0)
    return false;''')
# wrap the body in try/catch: find the end of activate (its final print + closing brace)
old = '''  prefill_stream_active_ = true;
  std::fprintf(stderr, "[pfstream] active: %zu CPU MoE layers, up to %zu MiB/layer staged\\n",
               prefill_stream_layers_.size(),
               static_cast<size_t>(ir_.moe.n_expert) *
                   (prefill_stream_max_bytes_[0] + prefill_stream_max_bytes_[1] +
                    prefill_stream_max_bytes_[2]) / 1048576);
}'''
assert s.count(old) == 1
s = s.replace(old, '''  prefill_stream_active_ = true;
  std::fprintf(stderr, "[pfstream] active: %zu CPU MoE layers, up to %zu MiB/layer staged\\n",
               prefill_stream_layers_.size(),
               static_cast<size_t>(ir_.moe.n_expert) *
                   (prefill_stream_max_bytes_[0] + prefill_stream_max_bytes_[1] +
                    prefill_stream_max_bytes_[2]) / 1048576);
  return true;
}''')
# the early "return;" statements inside activate (fallbacks) must return false
old = '''  if (prefill_stream_layers_.empty()) return;'''
assert s.count(old) == 1
s = s.replace(old, '''  if (prefill_stream_layers_.empty()) return false;''')
old = '''      std::fprintf(stderr, "[pfstream] layer %d has an unexpected expert layout; disabled\\n",
                   l);
      prefill_stream_layers_.clear();
      return;'''
assert s.count(old) == 1
s = s.replace(old, '''      std::fprintf(stderr, "[pfstream] layer %d has an unexpected expert layout; disabled\\n",
                   l);
      prefill_stream_layers_.clear();
      return false;''')
open('src/runner.cpp', 'w', encoding='utf-8', newline='\n').write(s)
print('patched activate() -> bool')

# ---------------------------------------------------------------- serve.cpp banner
patch('src/serve.cpp', [
('''  const double load_ms = ms_since(t_load0);
  std::printf("[serve] model ready: vocab=%d ctx=%d load=%.1f s\\n", st.model->vocab(), st.ctx,
              load_ms / 1000.0);''',
 '''  const double load_ms = ms_since(t_load0);
  std::printf("[serve] model ready: vocab=%d ctx=%d load=%.1f s\\n", st.model->vocab(), st.ctx,
              load_ms / 1000.0);
  if (st.model->prefill_stream_mode() != 0) {
    const int planned = st.model->planned_gpu_moe_layers();
    std::printf("[serve] prefill_stream: %s (min_tokens=%d, gpu_layers=%d)\\n",
                st.model->prefill_stream_mode() == 2 ? "on" : "auto",
                st.model->prefill_stream_min_tokens(),
                planned >= 0 ? planned : st.model->prefill_chunk());
  }'''),
])
