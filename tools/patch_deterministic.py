#!/usr/bin/env python3
"""Deterministic decode reductions (P1 verify-nondeterminism fix).

Root cause (docs/reports/VERIFY-DETERMINISM.md): two float atomicAdd reductions in the
shared decode path make greedy output non-reproducible:

1. MoE down-scatter (kernels.h moe_down_scatter / _dev) accumulates the top-k expert
   contributions of one token with atomicAdd while grid.y = slot, so the accumulation order
   depends on block scheduling.
2. split-K GEMV (gemv_*_x4_sk / gemv_q6k_dp4a_sk) combines K partials with atomicAdd.

Fix (config `deterministic = auto|on|off`, default auto = on):
* new `*_det` down-scatter kernels: one block per token, fixed slot order accumulated in
  registers, no atomics; launched with grid.y = tokens-in-chunk.
* split-K GEMV plans are remapped to their fixed-order non-atomic variants (x4 / dp4a).
"""
def patch(path, pairs):
    s = open(path, encoding='utf-8').read()
    for old, new in pairs:
        n = s.count(old)
        assert n == 1, (path, old[:80], n)
        s = s.replace(old, new)
    open(path, 'w', encoding='utf-8', newline='\n').write(s)
    print('patched', path)

# ---------------------------------------------------------------- kernels.h
s = open('include/engine/kernels.h', encoding='utf-8').read()
anchor = '''// Optional expert-routing histogram (ENGINE_EXPERT_TRACE): one atomicAdd per routed
// slot.  Only launched when the trace is enabled, so the default path never touches it.'''
assert s.count(anchor) == 1
det_kernels = '''// ---- deterministic down-scatter (config deterministic = auto|on) --------------
// One block per token; the top-k expert contributions are accumulated in a fixed slot
// order inside the block (no atomics).  Callers launch with grid.y = tokens-in-chunk and
// keep the chunk a multiple of topk, so slot = token*topk + i.
extern "C" __global__ void moe_down_scatter_det(const unsigned char* const* __restrict__ dptrs,
                                                const int* __restrict__ idx,
                                                const float* __restrict__ wts,
                                                const float* __restrict__ act,
                                                float* __restrict__ xout, int hidden, int inter,
                                                int type_d, int topk) {
  const int tok = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const long long row = blockIdx.x * 8 + warp;
  if (row >= hidden) return;
  float acc = 0.f;
  for (int i = 0; i < topk; ++i) {
    const int slot = tok * topk + i;
    const float* ar = act + (long long)slot * inter;
    const float v = warp_reduce(qrow_t(type_d, dptrs[slot], row, ar, inter, lane));
    if (lane == 0) acc += wts[slot] * v;
  }
  if (lane == 0) xout[(long long)idx[tok * topk] * hidden + row] += acc;
}

extern "C" __global__ void moe_down_scatter_dev_det(
    const unsigned char* const* __restrict__ dptrs, const int* __restrict__ slot_exp,
    const int* __restrict__ slot_tok, const float* __restrict__ slot_w,
    const float* __restrict__ act, float* __restrict__ xout, int hidden, int inter,
    int type_d, int topk) {
  const int tok = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const long long row0 = (long long)(blockIdx.x * (blockDim.x >> 5) + warp) * 4;
  if (row0 >= hidden) return;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int i = 0; i < topk; ++i) {
    const int slot = tok * topk + i;
    const int e = slot_exp[slot];
    const float* ar = act + (long long)slot * inter;
    float va[4] = {0.f, 0.f, 0.f, 0.f};
    qrows4_t(type_d, dptrs[e], row0, ar, inter, lane, hidden, va);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const float v = warp_reduce(va[r]);
      if (lane == 0) acc[r] += slot_w[slot] * v;
    }
  }
  if (lane == 0) {
    const int tok_row = slot_tok[tok * topk];
    for (int r = 0; r < 4; ++r)
      if (row0 + r < hidden) xout[(long long)tok_row * hidden + row0 + r] += acc[r];
  }
}
// ------------------------------------------------------------------------------
''' + anchor
s = s.replace(anchor, det_kernels)
open('include/engine/kernels.h', 'w', encoding='utf-8', newline='\n').write(s)
print('patched include/engine/kernels.h (det kernels)')

# ---------------------------------------------------------------- runner.h
patch('include/engine/runner.h', [
('''  void* k_modeowndev_ = nullptr;
  void* k_modeown_ = nullptr;''',
 '''  void* k_modeowndev_ = nullptr;
  void* k_modeown_ = nullptr;
  void* k_modeowndev_det_ = nullptr;
  void* k_modeown_det_ = nullptr;
  // deterministic decode reductions (config deterministic = auto|on|off): fixed-order
  // MoE down-scatter + split-K GEMV fallbacks instead of float atomicAdd reductions.
  bool deterministic_ = true;'''),
])

# ---------------------------------------------------------------- config.cpp entry
s = open('src/config.cpp', encoding='utf-8').read()
anchor = '''    {"dp4a", "ENGINE_DP4A", "dp4a", false, false, Type::Bool, "false",'''
assert s.count(anchor) == 1
s = s.replace(anchor, '''    {"deterministic", "ENGINE_DETERMINISTIC", "deterministic", false, false, Type::String,
     "auto", 0, 0,
     "bit-reproducible greedy decode: auto|on|off.  auto (default) and on replace the two "
     "float atomicAdd reductions of the decode path (MoE down-scatter over the top-k "
     "experts, split-K GEMV) with fixed-order reductions so the same prompt always emits "
     "the same tokens across runs; off restores the previous fastest kernels, which can "
     "flip near-tie arg-maxes between runs (see docs/reports/VERIFY-DETERMINISM.md)."},
''' + anchor)
# helper before the config namespace close
idx = s.rindex('}  // namespace config')
s = s[:idx] + '''
bool deterministic_mode() {
  std::string v = Config::get().get_string("deterministic");
  for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (v == "0" || v == "off" || v == "false" || v == "no" || v == "none") return false;
  return true;  // "auto" and "on"
}''' + s[idx:]
open('src/config.cpp', 'w', encoding='utf-8', newline='\n').write(s)
print('patched src/config.cpp (deterministic entry + helper)')

# ---------------------------------------------------------------- config.h declaration
patch('include/engine/config.h', [
('''MtpMode mtp_mode();''',
 '''MtpMode mtp_mode();
// `deterministic` = auto|on|off: auto/on fix the float atomicAdd reductions of the decode
// path (bit-reproducible greedy output); off restores the fastest kernels.
bool deterministic_mode();'''),
])

# ---------------------------------------------------------------- runner.cpp
s = open('src/runner.cpp', encoding='utf-8').read()

# register the det kernels
old = '''  k_moegateupdev_ = mod_->kernel("moe_gateup_silu_dev");
  k_modeowndev_ = mod_->kernel("moe_down_scatter_dev");'''
assert s.count(old) == 1
s = s.replace(old, '''  k_moegateupdev_ = mod_->kernel("moe_gateup_silu_dev");
  k_modeowndev_ = mod_->kernel("moe_down_scatter_dev");
  k_modeowndet_ = mod_->kernel("moe_down_scatter_det");
  k_modeowndevdet_ = mod_->kernel("moe_down_scatter_dev_det");''')

# read the config early (next to the streaming mode parsing block)
old = '''  auto& cfg = engine::config::Config::get();
  {'''
assert s.count(old) == 1
s = s.replace(old, '''  auto& cfg = engine::config::Config::get();
  deterministic_ = engine::config::deterministic_mode();
  if (deterministic_)
    std::fprintf(stderr,
                 "[deterministic] fixed-order decode reductions on (MoE down-scatter + "
                 "split-K GEMV); pass --deterministic=off for the fastest kernels\\n");
  {''')

# host-route fused block: chunk a multiple of topk for the deterministic kernel
old = '''        const int slots_per_launch = moe_slots_per_launch(1);'''
assert s.count(old) == 1
s = s.replace(old, '''        const int topk = ir_.moe.n_expert_used;
        const bool det_down = deterministic_ && k_modeowndet_ != nullptr;
        const int slots_per_launch =
            det_down ? std::max(topk, (moe_slots_per_launch(topk) / topk) * topk)
                     : moe_slots_per_launch(1);''')
old = '''            void* args[] = {&pdp, &pi, &pw, &pa, &po, &hid, &inter, &td};
            cuda::launch(k_modeown_, (hidden_ + 7) / 8, chunk, 1, 256, 1, 1, 0, args);'''
assert s.count(old) == 1
s = s.replace(old, '''            if (det_down) {
              int tk = topk;
              void* dargs[] = {&pdp, &pi, &pw, &pa, &po, &hid, &inter, &td, &tk};
              cuda::launch(k_modeowndet_, (hidden_ + 7) / 8, chunk / topk, 1, 256, 1, 1, 0,
                           dargs);
            } else {
              void* args[] = {&pdp, &pi, &pw, &pa, &po, &hid, &inter, &td};
              cuda::launch(k_modeown_, (hidden_ + 7) / 8, chunk, 1, 256, 1, 1, 0, args);
            }''')

# dev-route fused block
old = '''        const int slots_per_launch = moe_slots_per_launch(topk);'''
assert s.count(old) == 1
s = s.replace(old, '''        const bool det_down = deterministic_ && k_modeowndevdet_ != nullptr;
        const int slots_per_launch =
            det_down ? std::max(topk, (moe_slots_per_launch(topk) / topk) * topk)
                     : moe_slots_per_launch(topk);''')
old = '''            void* args[] = {&pd, &pe, &pt, &pw, &pa, &po, &hid, &inter, &t3};
            cuda::launch(k_modeowndev_, (hidden_ + 31) / 32, chunk, 1, 256, 1, 1, 0, args);'''
assert s.count(old) == 1
s = s.replace(old, '''            if (det_down) {
              int tk = topk;
              void* dargs[] = {&pd, &pe, &pt, &pw, &pa, &po, &hid, &inter, &t3, &tk};
              cuda::launch(k_modeowndevdet_, (hidden_ + 31) / 32, chunk / topk, 1, 256, 1,
                           1, 0, dargs);
            } else {
              void* args[] = {&pd, &pe, &pt, &pw, &pa, &po, &hid, &inter, &t3};
              cuda::launch(k_modeowndev_, (hidden_ + 31) / 32, chunk, 1, 256, 1, 1, 0, args);
            }''')

# split-K GEMV: remap to fixed-order variants in deterministic mode
old = '''  void* args[] = {&pw, &px, &py, &nin, &nout};
  switch (c.plan) {'''
assert s.count(old) == 1
s = s.replace(old, '''  void* args[] = {&pw, &px, &py, &nin, &nout};
  // Deterministic mode: the split-K plans combine their partials with float atomicAdd, so
  // the sum order (and therefore the last bits) depends on block scheduling.  Remap them
  // to the fixed-order non-atomic variants for bit-reproducible greedy output.
  GemvPlan plan = c.plan;
  if (deterministic_) {
    switch (plan) {
      case GemvPlan::Q5K_SK: plan = GemvPlan::Q5K_X4; break;
      case GemvPlan::Q6K_SK: plan = GemvPlan::Q6K_X4; break;
      case GemvPlan::Q6K_DP4A_SK: plan = GemvPlan::Q6K_DP4A; break;
      case GemvPlan::Q80_TINY_SK: plan = GemvPlan::Q80; break;
      default: break;
    }
  }
  switch (plan) {''')
old = '''      if (c.plan == GemvPlan::Q5K_DP4A_S) {'''
assert s.count(old) == 1
s = s.replace(old, '''      if (plan == GemvPlan::Q5K_DP4A_S) {''')
old = '''      } else if (c.plan == GemvPlan::Q5K_DP4A) {'''
assert s.count(old) == 1
s = s.replace(old, '''      } else if (plan == GemvPlan::Q5K_DP4A) {''')
old = '''      } else if (c.plan == GemvPlan::Q6K_DP4A) {'''
assert s.count(old) == 1
s = s.replace(old, '''      } else if (plan == GemvPlan::Q6K_DP4A) {''')

open('src/runner.cpp', 'w', encoding='utf-8', newline='\n').write(s)
print('patched src/runner.cpp (det kernels + launches + GEMV remap)')
