// Property test I13: streaming (chunked) prefill equivalence, component level.
//
// Property: for a random chunk split {c_i} of T prompt tokens
//   (a) the K cache and V cache produced chunk-by-chunk by kv_write / kv_write_q are
//       each byte-identical to a single n_tokens=T write of the whole prompt, and
//   (b) attention for each chunk (launched with pstart = chunk_start on the cache built
//       so far) is bit-identical to one whole-prompt prefill launch.
//
// K and V live in separate buffers, mirroring runner.cpp:1492-1493 (L.kc / L.vc).
// To make (b) sensitive to the real streaming bug class, the cache is NaN-poisoned
// beyond the rows written so far: if a chunk's attention kernel reads past its own
// causal horizon (absolute qpos, which is what pstart encodes), it would consume poison
// and the output would differ.  The one-shot reference writes all T rows first.
//
// Coverage boundary (do not overstate): this covers the KV-write and prefill-attention
// components with synthetic weights for kv_type f32 / Q8_0 / Q4_0.  It does NOT cover
//   - kv_type 3 (f16, a different kv_write_f16 + attention dispatch at runner.cpp:1577),
//   - DenseRunner::forward()'s chunk loop (rows_/prefill_chunk, runner.h:98-102),
//   - the MoE expert prefetch scheduler (ced293c), or
//   - "subsequent tokens" (which needs a real model + sampler).
// The runner-level 4096-token streaming-vs-whole A/B remains I13's integration gap
// (docs/PROPERTY-TEST-BACKLOG.md:103-108).
//
// Seeds: <exe> [seed]; T, split lengths and all matrices derive from one LCG, and a
// failure prints seed + kv_type + rep + T + split.  Exit code 1 == failure.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "engine/cuda.h"
#include "engine/kernels.h"

namespace {

int g_fail = 0, g_checks = 0;

void check(bool ok, const std::string& what, const std::string& detail = "") {
  ++g_checks;
  if (!ok) {
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s%s%s\n", what.c_str(), detail.empty() ? "" : " ",
                 detail.c_str());
  }
}

void fill_random(std::vector<float>& v, uint32_t& s) {
  for (auto& x : v) {
    s = s * 1664525u + 1013904223u;
    x = (static_cast<float>((s >> 8) & 0xFFFFu) / 65535.f) * 2.f - 1.f;
  }
}

int row_bytes(int kv_type, int D) {
  if (kv_type == 0) return D * 4;
  const int qb = (kv_type == 1) ? 34 : 18;  // Q8_0 / Q4_0 block byte size
  return (D / 32) * qb;
}

size_t cache_bytes(int kv_type, int n_kv, int max_seq, int D) {
  return static_cast<size_t>(n_kv) * max_seq * row_bytes(kv_type, D);
}

std::vector<std::vector<int>> make_splits(int T, uint32_t& rng) {
  std::vector<std::vector<int>> out;
  out.push_back(std::vector<int>{T});  // one chunk
  {                                    // ~4 uniform chunks
    std::vector<int> uni;
    const int c = (T + 3) / 4;
    for (int s = 0; s < T; s += c) uni.push_back(std::min(c, T - s));
    out.push_back(uni);
  }
  out.push_back(T >= 2 ? std::vector<int>{1, T - 1} : std::vector<int>{T});  // 1 + rest
  {                                                                          // random
    std::vector<int> rnd;
    int rem = T;
    while (rem > 0) {
      const int c = 1 + static_cast<int>(rng % static_cast<uint32_t>(std::min(rem, 5)));
      rnd.push_back(c);
      rem -= c;
    }
    out.push_back(rnd);
  }
  return out;
}

std::string split_tag(const std::vector<int>& split) {
  std::string s;
  for (size_t i = 0; i < split.size(); ++i) {
    if (i) s += "+";
    s += std::to_string(split[i]);
  }
  return s;
}

// Launch kv_write (f32) / kv_write_q (Q8_0/Q4_0) exactly like runner.cpp:1495-1506.
void launch_kv(void* fn, void* k, void* v, void* Kc, void* Vc, int n_tok, int start,
               int n_kv, int D, int max_seq, int kv_type) {
  cuda::Buffer dpos(4);
  int p = start;
  dpos.upload(&p, 4);
  void* pp = dpos.data();
  int nkv = n_kv, d = D, ms = max_seq;
  if (kv_type == 0) {
    void* args[] = {&k, &v, &Kc, &Vc, &pp, &nkv, &d, &ms};
    cuda::launch(fn, n_tok * n_kv, 1, 1, 32, 1, 1, 0, args);
  } else {
    int kt = kv_type;
    void* args[] = {&k, &v, &Kc, &Vc, &pp, &nkv, &d, &ms, &kt};
    cuda::launch(fn, n_tok * n_kv, 1, 1, 128, 1, 1, 0, args);
  }
  cuda::sync();
}

// attn_tiled_pre_gqa2x4: (q,Kf,Vf,out,pstart,nt,nh,nkv,D,ms,rep), 2 warps per row.
void launch_attn_2x4(void* fn, void* q, void* K, void* V, void* out, int n_tok, int start,
                     int n_head, int n_kv, int D, int max_seq, int rep) {
  cuda::Buffer dpos(4);
  int p = start;
  dpos.upload(&p, 4);
  void* pq = q;
  void* pK = K;
  void* pV = V;
  void* po = out;
  void* pp = dpos.data();
  int nt = n_tok, nh = n_head, nkv = n_kv, d = D, ms = max_seq, r = rep;
  void* args[] = {&pq, &pK, &pV, &po, &pp, &nt, &nh, &nkv, &d, &ms, &r};
  const int rpb = 4;
  cuda::launch(fn, (n_tok + rpb - 1) / rpb, n_kv, 1, 64 * rpb, 1, 1, 0, args);
  cuda::sync();
}

// attn_tiled_pre_gqa (rep <= 4): one warp per row.
void launch_attn_gqa(void* fn, void* q, void* K, void* V, void* out, int n_tok, int start,
                     int n_head, int n_kv, int D, int max_seq, int rep) {
  cuda::Buffer dpos(4);
  int p = start;
  dpos.upload(&p, 4);
  void* pq = q;
  void* pK = K;
  void* pV = V;
  void* po = out;
  void* pp = dpos.data();
  int nt = n_tok, nh = n_head, nkv = n_kv, d = D, ms = max_seq, r = rep;
  void* args[] = {&pq, &pK, &pV, &po, &pp, &nt, &nh, &nkv, &d, &ms, &r};
  const int rpb = 8;
  cuda::launch(fn, (n_tok + rpb - 1) / rpb, n_kv, 1, 32 * rpb, 1, 1, 0, args);
  cuda::sync();
}

// attn_tiled_pre_gqa2x4_q: same layout, quantized KV (D must be 256).
void launch_attn_quant(void* fn, void* q, void* Kq, void* Vq, void* out, int n_tok,
                       int start, int n_head, int n_kv, int D, int max_seq, int rep,
                       int kv_type) {
  cuda::Buffer dpos(4);
  int p = start;
  dpos.upload(&p, 4);
  void* pq = q;
  void* pK = Kq;
  void* pV = Vq;
  void* po = out;
  void* pp = dpos.data();
  int nt = n_tok, nh = n_head, nkv = n_kv, d = D, ms = max_seq, r = rep, kt = kv_type;
  void* args[] = {&pq, &pK, &pV, &po, &pp, &nt, &nh, &nkv, &d, &ms, &r, &kt};
  const int rpb = 4;
  cuda::launch(fn, (n_tok + rpb - 1) / rpb, n_kv, 1, 64 * rpb, 1, 1, 0, args);
  cuda::sync();
}

void cmp_cache(cuda::Buffer& whole, cuda::Buffer& chunked, size_t cbytes, const char* which,
               const std::string& tag) {
  std::vector<unsigned char> wh(cbytes), ch(cbytes);
  whole.download(wh.data(), cbytes);
  chunked.download(ch.data(), cbytes);
  const bool eq = std::memcmp(wh.data(), ch.data(), cbytes) == 0;
  size_t diff_at = cbytes;
  if (!eq) {
    for (size_t i = 0; i < cbytes; ++i) {
      if (wh[i] != ch[i]) {
        diff_at = i;
        break;
      }
    }
  }
  check(eq, std::string("chunked ") + which + " cache is byte-identical to one-shot",
        tag + (eq ? "" : " first_diff_byte=" + std::to_string(diff_at)));
}

void run_trial(void* k_kv, void* k_attn, int kv_type, int rep, int T,
               const std::vector<int>& split, uint32_t& rng, uint32_t seed) {
  const int D = 256, n_kv = 2, n_head = n_kv * rep, max_seq = 64;
  const size_t kbytes = static_cast<size_t>(T) * n_kv * D * 4;
  const size_t obytes = static_cast<size_t>(T) * n_head * D * 4;
  const size_t cbytes = cache_bytes(kv_type, n_kv, max_seq, D);
  const std::string tag = "kv_type=" + std::to_string(kv_type) +
                          " rep=" + std::to_string(rep) + " T=" + std::to_string(T) +
                          " split=" + split_tag(split);

  std::vector<float> kh(kbytes / 4), vh(kbytes / 4), qh(obytes / 4);
  fill_random(kh, rng);
  fill_random(vh, rng);
  fill_random(qh, rng);

  cuda::Buffer dk(kbytes), dv(kbytes), dq(obytes);
  dk.upload(kh.data(), kbytes);
  dv.upload(vh.data(), kbytes);
  dq.upload(qh.data(), obytes);

  // Separate K/V caches for one-shot and for streaming; K and V never alias, so a
  // missing V write cannot hide behind the K write.
  cuda::Buffer kw(cbytes), vw(cbytes), kc(cbytes), vc(cbytes);
  std::vector<unsigned char> cv(cbytes);
  if (kv_type == 0) {
    uint32_t nan_bits = 0x7fc00000u;
    float nan = 0.f;
    std::memcpy(&nan, &nan_bits, 4);
    std::fill(reinterpret_cast<float*>(cv.data()),
              reinterpret_cast<float*>(cv.data()) + cbytes / 4, nan);
  } else {
    std::fill(cv.begin(), cv.end(), 0xFF);
  }
  kw.upload(cv.data(), cbytes);
  vw.upload(cv.data(), cbytes);
  kc.upload(cv.data(), cbytes);
  vc.upload(cv.data(), cbytes);

  // one-shot: whole prompt KV + whole-prompt attention.
  launch_kv(k_kv, dk.data(), dv.data(), kw.data(), vw.data(), T, 0, n_kv, D, max_seq,
            kv_type);
  // Poison the attention outputs too: a silent no-op attention launch would leave both
  // outputs identical and the bit-identity check would pass vacuously.
  std::vector<float> out_poison(obytes / 4);
  {
    uint32_t nan_bits = 0x7fc00000u;
    float nan = 0.f;
    std::memcpy(&nan, &nan_bits, 4);
    std::fill(out_poison.begin(), out_poison.end(), nan);
  }
  cuda::Buffer dout_w(obytes), dout_c(obytes);
  dout_w.upload(out_poison.data(), obytes);
  dout_c.upload(out_poison.data(), obytes);
  if (kv_type == 0 && rep <= 4) {
    launch_attn_gqa(k_attn, dq.data(), kw.data(), vw.data(), dout_w.data(), T, 0, n_head,
                    n_kv, D, max_seq, rep);
  } else if (kv_type == 0) {
    launch_attn_2x4(k_attn, dq.data(), kw.data(), vw.data(), dout_w.data(), T, 0, n_head,
                    n_kv, D, max_seq, rep);
  } else {
    launch_attn_quant(k_attn, dq.data(), kw.data(), vw.data(), dout_w.data(), T, 0, n_head,
                      n_kv, D, max_seq, rep, kv_type);
  }

  // streaming: write chunk i, then attend chunk i on the cache built so far (poison
  // beyond it).  Both the write and the attention use absolute positions via pstart.
  int s = 0;
  for (int c : split) {
    launch_kv(k_kv,
              static_cast<unsigned char*>(dk.data()) + static_cast<size_t>(s) * n_kv * D * 4,
              static_cast<unsigned char*>(dv.data()) + static_cast<size_t>(s) * n_kv * D * 4,
              kc.data(), vc.data(), c, s, n_kv, D, max_seq, kv_type);
    void* q_c = static_cast<unsigned char*>(dq.data()) + static_cast<size_t>(s) * n_head * D * 4;
    void* o_c =
        static_cast<unsigned char*>(dout_c.data()) + static_cast<size_t>(s) * n_head * D * 4;
    if (kv_type == 0 && rep <= 4) {
      launch_attn_gqa(k_attn, q_c, kc.data(), vc.data(), o_c, c, s, n_head, n_kv, D, max_seq,
                      rep);
    } else if (kv_type == 0) {
      launch_attn_2x4(k_attn, q_c, kc.data(), vc.data(), o_c, c, s, n_head, n_kv, D, max_seq,
                      rep);
    } else {
      launch_attn_quant(k_attn, q_c, kc.data(), vc.data(), o_c, c, s, n_head, n_kv, D,
                        max_seq, rep, kv_type);
    }
    s += c;
  }
  check(s == T, "chunk split covers exactly T tokens", tag);

  // (a) K and V caches byte-identical.
  cmp_cache(kw, kc, cbytes, "K", tag);
  cmp_cache(vw, vc, cbytes, "V", tag);

  // (b) attention output bit-identical (memcmp: no tolerance hides a streaming bug).
  std::vector<float> ow(obytes / 4), oc(obytes / 4);
  dout_w.download(ow.data(), obytes);
  dout_c.download(oc.data(), obytes);
  const bool out_eq = std::memcmp(ow.data(), oc.data(), obytes) == 0;
  size_t first_bad = ow.size();
  std::string bad_detail;
  if (!out_eq) {
    for (size_t i = 0; i < ow.size(); ++i) {
      if (std::memcmp(&ow[i], &oc[i], 4) != 0) {
        first_bad = i;
        break;
      }
    }
    char buf[160];
    std::snprintf(buf, sizeof(buf), " first_bad_idx=%zu whole=%.9g chunked=%.9g", first_bad,
                  static_cast<double>(ow[first_bad]), static_cast<double>(oc[first_bad]));
    bad_detail = buf;
  }
  check(out_eq, "chunked prefill attention is bit-identical to whole prefill",
        tag + bad_detail);
  if (!out_eq) std::fprintf(stderr, "  [seed=0x%08x %s]\n", seed, tag.c_str());

  // (c) anti-vacuity: (a)/(b) also pass if the KV write and the attention launch were
  // silent no-ops (both copies would remain poisoned).  Assert each kernel really wrote.
  {
    std::vector<unsigned char> kbuf(cbytes);
    kw.download(kbuf.data(), cbytes);
    // f32 kv_write copies K verbatim, so head 0 / position 0 must equal the input row;
    // quantized KV must at least differ from the 0xFF poison pattern.
    const bool kv_wrote =
        kv_type == 0 ? std::memcmp(kbuf.data(), kh.data(), static_cast<size_t>(D) * 4) == 0
                     : std::memcmp(kbuf.data(), cv.data(), cbytes) != 0;
    check(kv_wrote, "KV write landed in the cache (not a no-op)", tag);
    bool out_wrote = false;
    for (size_t i = 0; i < ow.size(); ++i) {
      if (std::memcmp(&ow[i], &out_poison[i], 4) != 0) {
        out_wrote = true;
        break;
      }
    }
    check(out_wrote, "attention wrote a real output (not a no-op)", tag);
  }
}

}  // namespace

int main(int argc, char** argv) {
  uint32_t seed = 0x5EA11u;
  if (argc > 1) seed = static_cast<uint32_t>(std::strtoul(argv[1], nullptr, 0));
  uint32_t rng = seed;
  std::printf("test_prop_prefill_stream seed=0x%08x\n", seed);

  void *k_kv = nullptr, *k_kvq = nullptr, *k_2x4 = nullptr, *k_gqa = nullptr,
       *k_q = nullptr;
  try {
    cuda::init();
  } catch (const std::exception& e) {
    std::printf("test_prop_prefill_stream: SKIPPED (no CUDA device: %s)\n", e.what());
    return 0;
  }
  // The module must outlive this block: unloading it invalidates the CUfunction
  // handles (cuLaunchKernel then fails with CUresult=400).
  std::unique_ptr<cuda::Module> mod_keep;
  try {
    const std::string src = kernels::kQuantCommon + kernels::kKvQuantCommon +
                            kernels::kKvWrite + kernels::kKvWriteQ +
                            kernels::kAttnTiledPreGqa + kernels::kAttnTiledPreGqa2x4 +
                            kernels::kAttnTiledPreGqa2x4Q;
    mod_keep = std::make_unique<cuda::Module>(cuda::compile_ptx(src, "prefill_stream_prop"));
    k_kv = mod_keep->kernel("kv_write");
    k_kvq = mod_keep->kernel("kv_write_q");
    k_2x4 = mod_keep->kernel("attn_tiled_pre_gqa2x4");
    k_gqa = mod_keep->kernel("attn_tiled_pre_gqa");
    k_q = mod_keep->kernel("attn_tiled_pre_gqa2x4_q");
  } catch (const std::exception& e) {
    std::printf("test_prop_prefill_stream: FAILED to compile kernels: %s\n", e.what());
    return 1;
  }
  if (!k_kv || !k_kvq || !k_2x4 || !k_gqa || !k_q) {
    std::printf("test_prop_prefill_stream: FAILED (kernel symbol missing)\n");
    return 1;
  }

  struct Cfg {
    int kv_type;
    int rep;
  };
  const Cfg cfgs[] = {{0, 8}, {0, 4}, {0, 1}, {1, 8}, {2, 8}};
  const int Ts[] = {1, 2, 7, 19, 37, 64};
  int trials = 0;
  for (const Cfg& cfg : cfgs) {
    void* k_attn = cfg.kv_type == 0 ? (cfg.rep == 8 ? k_2x4 : k_gqa) : k_q;
    for (int T : Ts) {
      const std::vector<std::vector<int>> splits = make_splits(T, rng);
      for (const std::vector<int>& split : splits) {
        ++trials;
        run_trial(cfg.kv_type == 0 ? k_kv : k_kvq, k_attn, cfg.kv_type, cfg.rep, T, split,
                  rng, seed);
      }
    }
  }
  std::printf(
      "  trials=%d (f32 rep=8/4/1, q8_0 rep=8, q4_0 rep=8; splits: 1, uniform, 1+rest, random)\n",
      trials);

  if (g_fail != 0) {
    std::fprintf(stderr, "PROP PREFILL STREAM: FAILED (%d/%d checks, seed=0x%08x)\n", g_fail,
                 g_checks, seed);
    return 1;
  }
  std::printf("PROP PREFILL STREAM: GREEN (%d checks, seed=0x%08x)\n", g_checks, seed);
  return 0;
}
