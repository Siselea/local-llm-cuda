// qwen4exp (Qwen4-35B-A3B): hyper-connection mixers, per-layer embedding (PLE)
// gated conv, GatedDeltaNet linear layers, QSA full attention with the block
// indexer, and a shared-expert MoE stack (reuses load_q35_ffn / run_moe).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/config.h"
#include "engine/cublas.h"
#include "engine/kernels.h"
#include "engine/runner.h"
#include "engine/runner_internal.h"

namespace runner {

namespace {
constexpr float kQ4Eps = 1e-6f;

bool q4_cfg_on(const char* key) {
  static std::unordered_map<std::string, bool> cache;
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  const bool on = engine::config::get_bool(key);
  cache.emplace(key, on);
  return on;
}
inline bool gd_smem_on() { return q4_cfg_on("gd_smem"); }
inline bool gd_reg_on() { return q4_cfg_on("gd_reg"); }
}  // namespace

namespace {

bool q4_has_tensor(const ir::Model& ir, const std::string& name) {
  for (const auto& t : ir.tensors)
    if (t.name == name) return true;
  return false;
}

// Debug-only activation statistics (ENGINE_Q4_DBG=1): mean/std/max/first values of a
// device buffer.  Never active in a normal run.
void q4_dbg_buf(const char* tag, int layer, cuda::Buffer& b, long long n) {
  static const bool on = std::getenv("ENGINE_Q4_DBG") != nullptr;
  if (!on || n <= 0) return;
  std::vector<float> h(static_cast<size_t>(n));
  b.download(h.data(), static_cast<size_t>(n) * 4);
  if (std::getenv("ENGINE_Q4_DUMP")) {
    char nm[128];
    std::snprintf(nm, sizeof nm, "q4dump_%d_%s.bin", layer, tag);
    if (FILE* fp = std::fopen(nm, "wb")) {
      std::fwrite(h.data(), 4, h.size(), fp);
      std::fclose(fp);
    }
  }
  double s = 0, ss = 0, mx = 0;
  long long nan = 0, zero = 0;
  for (long long i = 0; i < n; ++i) {
    const float v = h[static_cast<size_t>(i)];
    if (!(v == v)) { ++nan; continue; }
    if (v == 0.f) ++zero;
    s += v;
    ss += static_cast<double>(v) * v;
    if (std::fabs(v) > mx) mx = std::fabs(v);
  }
  const double mean = s / n;
  const double var = ss / n - mean * mean;
  std::fprintf(stderr,
               "[q4dbg] L%-2d %-9s n=%lld mean=%.5g std=%.5g maxabs=%.5g nan=%lld zero=%lld "
               "first=[%.5g %.5g %.5g %.5g]\n",
               layer, tag, n, mean, std::sqrt(std::max(0.0, var)), mx, nan, zero,
               h[0], h.size() > 1 ? h[1] : 0.f, h.size() > 2 ? h[2] : 0.f,
               h.size() > 3 ? h[3] : 0.f);
}
}  // namespace

// ---------------------------------------------------------------- load ------
void DenseRunner::load_qwen4exp() {
  if (container_ != Container::Gguf)
    throw std::runtime_error("qwen4exp: only GGUF containers are supported");
  if (ir_.hidden <= 0 || ir_.n_layer <= 0 || ir_.vocab == 0)
    throw std::runtime_error("qwen4exp: incomplete metadata (hidden/layer/vocab)");
  if (ir_.ssm.variant != "gated_delta")
    throw std::runtime_error("qwen4exp: ssm metadata missing (expected gated_delta GDN layers)");
  if (ir_.hc.count <= 0 || ir_.hc.low_rank <= 0)
    throw std::runtime_error("qwen4exp: hyper_connection.{count,low_rank} metadata missing");
  if (ir_.ple.layers.empty() || ir_.ple.head_offsets.empty())
    throw std::runtime_error("qwen4exp: ple.* metadata missing");

  // The dedicated pipeline is eager (no layer / prefill / decode graph capture) and
  // the KV cache is plain f32 like the qwen35 hybrid stack.
  use_graph_ = false;
  layer_graph_ = false;
  layer_graph_auto_ = false;
  prefill_graph_ = false;
  kv_type_ = 0;

  q4_hc_ = ir_.hc.count;
  q4_lr_ = ir_.hc.low_rank;
  q4_hcw_ = q4_hc_ * hidden_;
  q4_idx_nhead_ = ir_.indexer.n_head;
  q4_idx_klen_ = ir_.indexer.key_length;
  q4_idx_topk_ = ir_.indexer.top_k;
  q4_sparse_min_ = static_cast<int>(engine::config::get_int("q4_sparse_min_ctx"));
  if (q4_sparse_min_ < 2) q4_sparse_min_ = 2;

  q4_ple_layers_.clear();
  for (int l : ir_.ple.layers) q4_ple_layers_.push_back(l);
  q4_ple_ngram_ = ir_.ple.ngram;
  q4_ple_heads_ = ir_.ple.heads_per_ngram;
  q4_ple_k_ = ir_.ple.conv_kernel;
  q4_ple_eos_ = ir_.ple.eos_id;
  q4_ple_row_dim_ = ir_.ple.row_dim;
  q4_ple_rows_ = ir_.ple.table_rows;
  q4_ple_row_bytes_ = q4_ple_row_dim_ / 32 * 18;
  q4_ple_mult_ = ir_.ple.layer_multipliers;
  q4_ple_head_off_.clear();
  for (int64_t v : ir_.ple.head_offsets) q4_ple_head_off_.push_back(static_cast<int>(v));
  q4_ple_head_vocab_ = ir_.ple.head_vocab_sizes;
  q4_ple_conv_dim_ = q4_hcw_;
  q4_ple_prev_.assign(2, q4_ple_eos_);

  if ((q4_ple_ngram_ - 1) * q4_ple_heads_ != static_cast<int>(q4_ple_head_off_.size()) ||
      q4_ple_row_dim_ != 128 || q4_ple_heads_ != 8 || q4_ple_ngram_ != 3)
    throw std::runtime_error("qwen4exp: unsupported PLE geometry (expected ngram=3, heads_per_ngram=8,"
                             " rows of 128 dims)");
  if ((q4_hcw_ % 256) != 0 || q4_ple_k_ != 4 || q4_ple_conv_dim_ != q4_hcw_)
    throw std::runtime_error("qwen4exp: unsupported PLE conv geometry");
  if ((q4_ple_ngram_ - 1) * q4_ple_heads_ * q4_ple_row_dim_ != hidden_)
    throw std::runtime_error("qwen4exp: PLE head rows do not sum to hidden");

  q4_init_scratch();
  layers_.resize(static_cast<size_t>(ir_.n_layer));

  for (int i = 0; i < ir_.n_layer; ++i) {
    LayerW& w = layers_[i];
    const std::string p = "blk." + std::to_string(i) + ".";
    w.is_moe = ir_.moe.n_expert > 0;
    w.is_linear = ir_.layers[i].kind == "linear";
    // Hyper-connection mixers (both branches, every layer).
    w.q4.hc_attn_norm = upload(tensor_f32(p + "hc_attn_norm.weight"));
    if (!load_qtensor(p + "hc_attn_down.weight", w.q4.hc_attn_down) ||
        !load_qtensor(p + "hc_attn_up.weight", w.q4.hc_attn_up) ||
        !load_qtensor(p + "hc_attn_inject.weight", w.q4.hc_attn_inject))
      throw std::runtime_error("qwen4exp: failed to load hc_attn_* tensors in block " +
                               std::to_string(i));
    // hc_ffn_norm is an f32 norm vector, loaded like the attn one.
    w.q4.hc_ffn_norm = upload(tensor_f32(p + "hc_ffn_norm.weight"));
    if (!load_qtensor(p + "hc_ffn_down.weight", w.q4.hc_ffn_down) ||
        !load_qtensor(p + "hc_ffn_up.weight", w.q4.hc_ffn_up) ||
        !load_qtensor(p + "hc_ffn_inject.weight", w.q4.hc_ffn_inject))
      throw std::runtime_error("qwen4exp: failed to load hc_ffn_* tensors in block " +
                               std::to_string(i));

    if (w.is_linear) {
      const auto& S = ir_.ssm;
      const int C = S.conv_dim;
      w.q35.conv_w = upload(tensor_f32(p + "ssm_conv1d.weight"));
      if (!load_qtensor(p + "attn_qkv.weight", w.q35.qkv) ||
          !load_qtensor(p + "attn_gate.weight", w.q35.z) ||
          !load_qtensor(p + "ssm_alpha.weight", w.q35.alpha) ||
          !load_qtensor(p + "ssm_beta.weight", w.q35.beta) ||
          !load_qtensor(p + "ssm_out.weight", w.q35.out))
        throw std::runtime_error("qwen4exp: failed to load GDN weights in block " +
                                 std::to_string(i));
      w.q35.a_log = upload(tensor_f32(p + "ssm_a"));
      w.q35.dt_bias = upload(tensor_f32(p + "ssm_dt.bias"));
      w.q35.norm_w = upload(tensor_f32(p + "ssm_norm.weight"));
      w.q35.conv_state = cuda::Buffer(static_cast<size_t>(S.conv_kernel - 1) * C * 4);
      std::vector<float> zeros(static_cast<size_t>(S.conv_kernel - 1) * C, 0.f);
      w.q35.conv_state.upload(zeros.data(), zeros.size() * 4);
      const size_t rec = static_cast<size_t>(S.n_value_head) * S.value_head_dim * S.key_head_dim;
      w.q35.rec_state = cuda::Buffer(rec * 4);
      std::vector<float> zrec(rec, 0.f);
      w.q35.rec_state.upload(zrec.data(), zrec.size() * 4);
      w.q35.attn_kind = false;
    } else {
      if (!load_qtensor(p + "attn_q.weight", w.q35.qp) ||
          !load_qtensor(p + "attn_k.weight", w.q35.kp) ||
          !load_qtensor(p + "attn_v.weight", w.q35.vp) ||
          !load_qtensor(p + "attn_output.weight", w.q35.op))
        throw std::runtime_error("qwen4exp: failed to load full-attention weights in block " +
                                 std::to_string(i));
      w.q35.q_norm = upload(tensor_f32(p + "attn_q_norm.weight"));
      w.q35.k_norm = upload(tensor_f32(p + "attn_k_norm.weight"));
      w.q35.attn_kind = true;
      alloc_kv_cache(w);
      w.q4.has_idx = true;
      w.q4.idx_qp = upload(tensor_f32(p + "indexer.q_proj.weight"));
      w.q4.idx_kp = upload(tensor_f32(p + "indexer.k_proj.weight"));
      w.q4.idx_q_norm = upload(tensor_f32(p + "indexer.q_norm.weight"));
      w.q4.idx_k_norm = upload(tensor_f32(p + "indexer.k_norm.weight"));
      w.q4.idx_kc = cuda::Buffer(static_cast<size_t>(max_seq_) * q4_idx_klen_ * 4);
      std::vector<float> zidx(static_cast<size_t>(max_seq_) * q4_idx_klen_, 0.f);
      w.q4.idx_kc.upload(zidx.data(), zidx.size() * 4);
    }

    if (std::find(q4_ple_layers_.begin(), q4_ple_layers_.end(), i) != q4_ple_layers_.end()) {
      w.q4.has_ple = true;
      w.q4.ple_key = upload(tensor_f32(p + "ple_key.weight"));
      w.q4.ple_value = upload(tensor_f32(p + "ple_value.weight"));
      w.q4.ple_conv = upload(tensor_f32(p + "ple_conv1d.weight"));
      w.q4.ple_norm_key = upload(tensor_f32(p + "ple_norm_key.weight"));
      w.q4.ple_norm_query = upload(tensor_f32(p + "ple_norm_query.weight"));
      w.q4.ple_norm_conv = upload(tensor_f32(p + "ple_norm_conv.weight"));
      if (!w.q4.ple_key.data() || !w.q4.ple_value.data() || !w.q4.ple_conv.data())
        throw std::runtime_error("qwen4exp: PLE weights missing in block " + std::to_string(i));
    }

    load_q35_ffn(i, w);
  }

  // Global hyper-connection head: norm/down/up (no inject, no final RMSNorm).
  q4_out_hc_norm_ = upload(tensor_f32("output_hc_norm.weight"));
  if (!load_qtensor("output_hc_down.weight", q4_out_hc_down_) ||
      !load_qtensor("output_hc_up.weight", q4_out_hc_up_))
    throw std::runtime_error("qwen4exp: failed to load output_hc_{down,up}.weight");
  if (!q4_out_hc_norm_.data())
    throw std::runtime_error("qwen4exp: output_hc_norm.weight missing");

  // PLE table lives in a separate shard: resolve it now so a missing shard fails
  // during load instead of at the first token of block 1.
  q4_ensule_table_file();
  std::fprintf(stderr, "[qwen4exp] loaded: hc=%d lr=%d hcw=%d idx(h=%d,k=%d,topk=%d) ple(layers=%zu,"
               "rows=%d) sparse_min=%d\n",
               q4_hc_, q4_lr_, q4_hcw_, q4_idx_nhead_, q4_idx_klen_, q4_idx_topk_,
               q4_ple_layers_.size(), q4_ple_rows_, q4_sparse_min_);
}

// Resolve + open the PLE shard and remember where per_layer_token_embd lives.
void DenseRunner::q4_ensule_table_file() {
  if (q4_ple_file_open_) return;
  std::string path = engine::config::get_string("ple_table_file");
  if (path.empty()) {
    if (const char* e = std::getenv("ENGINE_PLE_TABLE_FILE"))
      if (*e) path = e;
  }
  if (path.empty()) {
    namespace fs = std::filesystem;
    const fs::path mp(ir_.path);
    const fs::path dir = mp.parent_path();
    std::error_code ec;
    fs::path best;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
      if (!it->is_regular_file(ec)) continue;
      const std::string fn = it->path().filename().string();
      if (fn.size() < 5 || fn.substr(fn.size() - 5) != ".gguf") continue;
      if (fn.find("shard2") == std::string::npos) continue;
      if (it->path() == mp) continue;
      if (best.empty() || fn.find("Q4_K_XL") != std::string::npos) best = it->path();
    }
    if (!best.empty()) path = best.string();
  }
  if (path.empty())
    throw std::runtime_error("qwen4exp: PLE table shard not found next to the model; set "
                             "config key ple_table_file or env ENGINE_PLE_TABLE_FILE to the "
                             "*shard2*.gguf containing per_layer_token_embd.weight");
  const gguf::Model tm = gguf::read(path);
  const gguf::TensorInfo* want = nullptr;
  for (const auto& t : tm.tensors)
    if (t.name == "per_layer_token_embd.weight") want = &t;
  if (!want)
    throw std::runtime_error("qwen4exp: PLE table " + path + " has no per_layer_token_embd.weight");
  if (want->shape.size() != 2 || want->shape[1] != static_cast<uint64_t>(q4_ple_row_dim_))
    throw std::runtime_error("qwen4exp: unexpected per_layer_token_embd shape in " + path);
  q4_ple_rows_ = static_cast<int>(want->shape[0]);
  if (want->type_name != "IQ4_NL")
    throw std::runtime_error("qwen4exp: PLE table must be IQ4_NL (got " + want->type_name + ")");
  q4_ple_data_off_ = static_cast<long long>(tm.data_offset + want->offset);
  q4_ple_row_bytes_ = q4_ple_row_dim_ / 32 * 18;  // 4 blocks * 18 bytes = 72
  q4_ple_file_.open(path, std::ios::binary);
  if (!q4_ple_file_) throw std::runtime_error("qwen4exp: cannot open PLE table " + path);
  q4_ple_file_open_ = true;
  std::fprintf(stderr, "[qwen4exp] PLE table %s: offset %lld rows %d row_bytes %d\n",
               path.c_str(), q4_ple_data_off_, q4_ple_rows_, q4_ple_row_bytes_);
}

// ------------------------------------------------------------- scratch ------
void DenseRunner::q4_init_scratch() {
  const size_t R = static_cast<size_t>(rows_);
  const size_t H = static_cast<size_t>(hidden_);
  const size_t HCW = static_cast<size_t>(q4_hcw_);
  q4_h_ = cuda::Buffer(R * HCW * 4);
  q4_hn_ = cuda::Buffer(R * HCW * 4);
  q4_u_ = cuda::Buffer(R * static_cast<size_t>(std::max(q4_lr_, q4_hc_)) * 4);
  q4_a_ = cuda::Buffer(R * static_cast<size_t>(q4_lr_) * 4);
  q4_m_ = cuda::Buffer(R * HCW * 4);
  q4_inj_ = cuda::Buffer(R * static_cast<size_t>(q4_hc_) * 4);
  q4_mixed_ = cuda::Buffer(R * H * 4);
  q4_ple_e_ = cuda::Buffer(R * H * 4);
  q4_ple_key_ = cuda::Buffer(R * HCW * 4);
  q4_ple_qn_ = cuda::Buffer(R * HCW * 4);
  q4_ple_G_ = cuda::Buffer(R * HCW * 4);
  q4_ple_Gn_ = cuda::Buffer(R * HCW * 4);
  q4_ple_out_ = cuda::Buffer(R * HCW * 4);
  q4_ple_raw_ = cuda::Buffer(R * 16 * 72);
  q4_ple_conv_state_ = cuda::Buffer(9 * HCW * 4);
  q4_ple_raw_host_.resize(R * 16 * 72);
  q4_idx_q_ = cuda::Buffer(R * q4_idx_nhead_ * q4_idx_klen_ * 4);
  q4_idx_k_ = cuda::Buffer(R * q4_idx_klen_ * 4);
  const int max_nb = (max_seq_ + 3) / 4 + 1;
  q4_idx_kb_ = cuda::Buffer(static_cast<size_t>(max_nb) * q4_idx_klen_ * 4);
  q4_idx_scores_ = cuda::Buffer(static_cast<size_t>(max_nb) * 4);
  q4_sel_ = cuda::Buffer(R * 2052 * 4);
  q4_cnt_ = cuda::Buffer(R * 4);
  q4_scores_host_.resize(max_nb);
  q4_sel_host_.resize(R * 2052);
  q4_cnt_host_.resize(R);
}

void DenseRunner::q4_reset_state() {
  // PLE conv state is zero at the start of a sequence; n-gram ring restarts at eos.
  if (q4_ple_conv_state_.data())
    zero_device_buffer(q4_ple_conv_state_, 9LL * q4_hcw_);
  if (!q4_ple_prev_.empty()) {
    q4_ple_prev_[0] = q4_ple_eos_;
    if (q4_ple_prev_.size() > 1) q4_ple_prev_[1] = q4_ple_eos_;
  }
}

// ------------------------------------------------------------------ PLE -----
void DenseRunner::q4_ensure_ple_table(int) { q4_ensule_table_file(); }

void DenseRunner::run_q4_ple(int layer, int n_tokens) {
  auto& L = layers_[layer];
  if (!q4_ple_file_open_) q4_ensule_table_file();
  const int n = n_tokens;
  const size_t H = static_cast<size_t>(hidden_);
  const size_t HCW = static_cast<size_t>(q4_hcw_);
  if (static_cast<int>(q4_tok_cur_.size()) < n)
    throw std::runtime_error("qwen4exp: PLE token buffer not set");
  if (q4_ple_raw_host_.size() < static_cast<size_t>(n) * 16 * 72)
    q4_ple_raw_host_.resize(static_cast<size_t>(n) * 16 * 72);

  int h1 = q4_ple_prev_.size() > 0 ? q4_ple_prev_[0] : q4_ple_eos_;
  int h2 = q4_ple_prev_.size() > 1 ? q4_ple_prev_[1] : q4_ple_eos_;
  const uint64_t M[3] = {
      static_cast<uint64_t>(q4_ple_mult_.size() > 0 ? q4_ple_mult_[0] : 0),
      static_cast<uint64_t>(q4_ple_mult_.size() > 1 ? q4_ple_mult_[1] : 0),
      static_cast<uint64_t>(q4_ple_mult_.size() > 2 ? q4_ple_mult_[2] : 0)};
  const int nheads = 16;
  for (int t = 0; t < n; ++t) {
    const int s0 = q4_tok_cur_[t];
    unsigned char* dst = q4_ple_raw_host_.data() + static_cast<size_t>(t) * 16 * 72;
    for (int h = 0; h < nheads; ++h) {
      const bool tri = h >= 8;
      uint64_t mix = static_cast<uint64_t>(s0) * M[0] ^ static_cast<uint64_t>(h1) * M[1];
      if (tri) mix ^= static_cast<uint64_t>(h2) * M[2];
      const uint64_t vsz = static_cast<uint64_t>(q4_ple_head_vocab_[h]);
      const long long row = static_cast<long long>(mix % vsz) + q4_ple_head_off_[h];
      if (row < 0 || row >= q4_ple_rows_)
        throw std::runtime_error("qwen4exp: PLE table row out of range (garbled shard?)");
      q4_ple_file_.seekg(q4_ple_data_off_ + row * static_cast<long long>(q4_ple_row_bytes_));
      q4_ple_file_.read(reinterpret_cast<char*>(dst) + h * q4_ple_row_bytes_,
                        q4_ple_row_bytes_);
      if (!q4_ple_file_)
        throw std::runtime_error("qwen4exp: short read from PLE table (truncated shard?)");
    }
    if (s0 == q4_ple_eos_) {
      h1 = q4_ple_eos_;
      h2 = q4_ple_eos_;
    } else {
      h2 = h1;
      h1 = s0;
    }
  }
  if (!q4_ple_prev_.empty()) {
    q4_ple_prev_[0] = h1;
    if (q4_ple_prev_.size() > 1) q4_ple_prev_[1] = h2;
  }
  q4_ple_raw_.upload_async(q4_ple_raw_host_.data(), static_cast<size_t>(n) * 16 * 72);
  {
    void* praw = q4_ple_raw_.data();
    void* pe = q4_ple_e_.data();
    int rows = n;
    void* args[] = {&praw, &pe, &rows};
    cuda::launch(mod_->kernel("q4_ple_dequant"), n, 1, 1, 256, 1, 1, 0, args);
  }
  const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
  if (layer == 1) q4_dbg_buf("ple_e", layer, q4_ple_e_, (long long)n * q4_hcw_);
  // key = e @ ple_key^T (ple_key is [4H][H] f32), then group RMSNorm with ple_norm_key.
  matvec_f32(L.q4.ple_key, q4_hcw_, hidden_, q4_ple_e_, q4_ple_key_);
  if (layer == 1) q4_dbg_buf("ple_key", layer, q4_ple_key_, (long long)n * q4_hcw_);
  q4_grms(q4_ple_key_.data(), L.q4.ple_norm_key.data(), q4_ple_key_.data(), n, q4_hcw_);
  if (layer == 1) q4_dbg_buf("ple_kn", layer, q4_ple_key_, (long long)n * q4_hcw_);
  // value = e @ ple_value^T ([H][H] f32).
  matvec_f32(L.q4.ple_value, hidden_, hidden_, q4_ple_e_, proj_);
  if (layer == 1) q4_dbg_buf("ple_val", layer, proj_, (long long)n * hidden_);
  // qn = GRMS(h) with ple_norm_query.
  q4_grms(q4_h_.data(), L.q4.ple_norm_query.data(), q4_ple_qn_.data(), n, q4_hcw_);
  {
    void* pkn = q4_ple_key_.data();
    void* pqn = q4_ple_qn_.data();
    void* pval = proj_.data();
    void* pG = q4_ple_G_.data();
    int rows = n, hc = q4_hc_;
    float ish = inv_sqrt_h;
    void* args[] = {&pkn, &pqn, &pval, &pG, &rows, &hidden_, &hc, &ish};
    cuda::launch(mod_->kernel("q4_ple_gate"), n, 1, 1, 256, 1, 1, 0, args);
  }
  if (layer == 1) q4_dbg_buf("ple_G", layer, q4_ple_G_, (long long)n * q4_hcw_);
  q4_grms(q4_ple_G_.data(), L.q4.ple_norm_conv.data(), q4_ple_Gn_.data(), n, q4_hcw_);
  if (layer == 1) q4_dbg_buf("ple_Gn", layer, q4_ple_Gn_, (long long)n * q4_hcw_);
  {
    void* pgn = q4_ple_Gn_.data();
    void* pG = q4_ple_G_.data();
    void* pw = L.q4.ple_conv.data();
    void* pst = q4_ple_conv_state_.data();
    void* py = q4_ple_out_.data();
    int rows = n, C = q4_hcw_;
    void* args[] = {&pgn, &pG, &pw, &pst, &py, &rows, &C};
    cuda::launch(mod_->kernel("q4_ple_conv"), q4_hcw_ / 256, n, 1, 256, 1, 1, 0, args);
  }
  {
    void* pgn = q4_ple_Gn_.data();
    void* pst = q4_ple_conv_state_.data();
    int rows = n, C = q4_hcw_;
    void* args[] = {&pgn, &pst, &rows, &C};
    cuda::launch(mod_->kernel("q4_ple_conv_state"), q4_hcw_ / 256, 1, 1, 256, 1, 1, 0, args);
  }
  {
    if (layer == 1) q4_dbg_buf("ple_out", layer, q4_ple_out_, (long long)n * q4_hcw_);
    void* py = q4_ple_out_.data();
    void* ph = q4_h_.data();
    int rows = n, hc = q4_hc_;
    void* args[] = {&py, &ph, &rows, &hidden_, &hc};
    const long long total = static_cast<long long>(n) * q4_hc_ * hidden_;
    cuda::launch(mod_->kernel("q4_ple_add"),
                 static_cast<int>((total + 255) / 256), 1, 1, 256, 1, 1, 0, args);
  }
  (void)HCW;
}

// Run group RMSNorm over [rows, 4H] with groups of H (4 groups per row).
void DenseRunner::q4_grms(void* x, void* w, void* y, int rows, int n) {
  if (n != q4_hcw_)
    throw std::runtime_error("qwen4exp: q4_grms dimension mismatch");
  const int ng = n / hidden_;
  void* px = x;
  void* pw = w;
  void* py = y;
  int rr = rows, nn = n, grp = hidden_;
  float eps = kQ4Eps;
  void* args[] = {&px, &pw, &py, &rr, &nn, &grp, &eps};
  cuda::launch(mod_->kernel("q4_grms"), rows * ng, 1, 1, 256, 1, 1, 0, args);
}

// ------------------------------------------------------- hyper-connection ---
void DenseRunner::q4_hc_mixer(LayerW& w, bool ffn, int n_tokens) {
  auto& W = w.q4;
  cuda::Buffer& norm = ffn ? W.hc_ffn_norm : W.hc_attn_norm;
  QTensor& down = ffn ? W.hc_ffn_down : W.hc_attn_down;
  QTensor& up = ffn ? W.hc_ffn_up : W.hc_attn_up;
  QTensor& inject = ffn ? W.hc_ffn_inject : W.hc_attn_inject;
  // hn = GRMS(h, norm) over [n, 4H] (4 groups of H).
  q4_grms(q4_h_.data(), norm.data(), q4_hn_.data(), n_tokens, q4_hcw_);
  // u = hn @ down^T  ([n, lr] = [n, 4H] @ [4H, lr]^T ... down is [4H, lr] GGUF ne0=4H).
  matmul(down, n_tokens, q4_hn_, q4_u_);
  // a = silu(u / 4)
  {
    void* pu = q4_u_.data();
    void* pa = q4_a_.data();
    long long total = static_cast<long long>(n_tokens) * q4_lr_;
    void* args[] = {&pu, &pa, &total};
    cuda::launch(mod_->kernel("q4_silu_quarter"), static_cast<int>((total + 255) / 256), 1, 1,
                 256, 1, 1, 0, args);
  }
  // m = a @ up^T  ([n, 4H])
  matmul(up, n_tokens, q4_a_, q4_m_);
  // inj_raw = hn @ inject^T  ([n, hc])
  matmul(inject, n_tokens, q4_hn_, q4_u_);
  {
    void* phn = q4_hn_.data();
    void* pm = q4_m_.data();
    void* pmixed = hn_.data();
    void* pinjraw = q4_u_.data();
    void* pinj = q4_inj_.data();
    int rows = n_tokens, H = hidden_, hc = q4_hc_;
    void* args[] = {&phn, &pm, &pmixed, &pinjraw, &pinj, &rows, &H, &hc};
    cuda::launch(mod_->kernel("q4_hc_combine"), n_tokens, 1, 1, 256, 1, 1, 0, args);
  }
}

// ------------------------------------------------------------- GDN layer ----
void DenseRunner::run_q4_linear_attn(int layer, int n_tokens, int start_pos) {
  (void)start_pos;
  auto& L = layers_[layer];
  const auto& w = L.q35;
  const int C = ir_.ssm.conv_dim;          // 8192
  const int key_dim = ir_.ssm.key_dim;     // 2048
  const int value_dim = ir_.ssm.value_dim; // 4096
  const int kd = ir_.ssm.key_head_dim;     // 128
  const int vd = ir_.ssm.value_head_dim;   // 128
  const int nvh = ir_.ssm.n_value_head;    // 32
  const int nkh = ir_.ssm.n_key_head;      // 16
  const int K = ir_.ssm.conv_kernel;       // 4
  const int T = n_tokens;
  const void* kern = mod_->kernel("q4_grms");
  (void)kern;

  matmul(w.qkv, n_tokens, hn_, q35_mixed_);
  matmul(w.z, n_tokens, hn_, q35_z_);
  matmul(w.alpha, n_tokens, hn_, q35_a_);
  matmul(w.beta, n_tokens, hn_, q35_beta_b_);

  const bool fused_ssm = ssm_fuse_ && gd_delta_128_ && n_tokens == 1 && k_gdprep_ &&
                         k_gddelta128f_ && kd == 128 && vd == 128 && K <= 8;
  if (fused_ssm) {
    void* px = q35_mixed_.data();
    void* pw = w.conv_w.data();
    void* ps = w.conv_state.data();
    void* pq = q35_q_.data();
    void* pk = q35_k_.data();
    void* pv = q35_v_.data();
    void* pbeta = q35_beta_b_.data();
    void* pa = q35_a_.data();
    void* palog = w.a_log.data();
    void* pdt = w.dt_bias.data();
    void* pbet = q35_beta_.data();
    void* pg = q35_g_.data();
    int t = T, c = C, k = K, kdd = key_dim, vdd = value_dim, nv = nvh;
    int raw = 1;
    void* args[] = {&px,   &pw, &ps,   &pq, &pk, &pv, &t,     &c,    &k,
                    &kdd,  &vdd, &pbeta, &pa, &palog, &pdt, &pbet, &pg, &nv,
                    &raw};
    cuda::launch(k_gdprep_, nvh + 1, 1, 1, 256, 1, 1, 0, args);
  } else {
    {
      void* px = q35_mixed_.data();
      void* pw = w.conv_w.data();
      void* ps = w.conv_state.data();
      void* py = q35_conv_.data();
      int t = T, c = C, k = K;
      void* args[] = {&px, &pw, &ps, &py, &t, &c, &k};
      cuda::launch(k_gdconv_, T, 1, 1, 256, 1, 1, 0, args);
    }
    {
      void* px = q35_mixed_.data();
      void* ps = w.conv_state.data();
      int t = T, c = C, k = K;
      void* args[] = {&px, &ps, &t, &c, &k};
      cuda::launch(k_gdstate_, 64, 1, 1, 256, 1, 1, 0, args);
    }
  }
  if (!fused_ssm) {
    void* ps = q35_conv_.data();
    void* pq = q35_q_.data();
    void* pk = q35_k_.data();
    void* pv = q35_v_.data();
    int t = T, kd_ = key_dim, vd_ = value_dim, c = C;
    void* args[] = {&ps, &pq, &pk, &pv, &t, &kd_, &vd_, &c};
    cuda::launch(k_q35split3_, T, 1, 1, 256, 1, 1, 0, args);
  }
  q4_dbg_buf("lin_mix", layer, q35_mixed_, (long long)T * C);
  q4_dbg_buf("lin_q", layer, q35_q_, (long long)T * key_dim);
  q4_dbg_buf("lin_k", layer, q35_k_, (long long)T * key_dim);
  q4_dbg_buf("lin_v", layer, q35_v_, (long long)T * value_dim);
  {
    void* pb = q35_beta_b_.data();
    void* pa = q35_a_.data();
    void* palog = w.a_log.data();
    void* pdt = w.dt_bias.data();
    void* pbeta = q35_beta_.data();
    void* pg = q35_g_.data();
    int total = T * nvh, nv = nvh;
    void* args[] = {&pb, &pa, &palog, &pdt, &pbeta, &pg, &total, &nv};
    cuda::launch(k_q35beta_raw_, (total + 255) / 256, 1, 1, 256, 1, 1, 0, args);
  }
  {
    void* pq = q35_q_.data();
    void* pk = q35_k_.data();
    int rows = T, D = kd;
    float scale = 1.0f / std::sqrt(static_cast<float>(kd));
    void* args[] = {&pq, &pk, &rows, &D, &scale};
    cuda::launch(k_gdqw_, T * nkh, 1, 1, 128, 1, 1, 8 * 4, args);
  }
  {
    void* pq = q35_q_.data();
    void* pk = q35_k_.data();
    void* pv = q35_v_.data();
    void* pg = q35_g_.data();
    void* pbeta = q35_beta_.data();
    void* pS = w.rec_state.data();
    void* po = q35_o_.data();
    // Value-head layout: a GGUF written by the upstream converter stores the value heads in
    // tiled order (GGUF head h serves key head h % 16), so that is the default.  Set
    // ENGINE_Q4_GROUPED_HEADS=1 to read the same bytes with the HF grouped pairing (h / 2).
    static const bool q4_grouped = ENGINE_ENV_ON("ENGINE_Q4_GROUPED_HEADS");
    int t = T, nh = nvh, nk = nkh, kdd = kd, vdd = vd, khm = q4_grouped ? 0 : 1;
    float qscale = 1.0f / std::sqrt(static_cast<float>(kd));
    float eps = kQ4Eps;
    if (fused_ssm) {
      void* pz = q35_z_.data();
      void* pnw = w.norm_w.data();
      void* args[] = {&pq, &pk, &pv, &pg, &pbeta, &pS, &po, &pz, &pnw, &qscale,
                      &eps, &t, &nh, &nk, &kdd, &vdd, &khm};
      cuda::launch(k_gddelta128f_, nh, 1, 1, 512, 1, 1, 0, args);
    } else if (gd_smem_on() && k_gddelta128smem_ &&
               cuda::max_dynamic_shared_mem(k_gddelta128smem_) >= 69120) {
      void* args[] = {&pq, &pk, &pv, &pg, &pbeta, &pS, &po, &t, &nh, &nk,
                      &kdd, &vdd, &khm, &qscale};
      cuda::launch(k_gddelta128smem_, nh, 1, 1, 512, 1, 1, 69120, args);
    } else if (gd_reg_on() && k_gddelta128reg_) {
      void* args[] = {&pq, &pk, &pv, &pg, &pbeta, &pS, &po, &t, &nh, &nk,
                      &kdd, &vdd, &khm, &qscale};
      cuda::launch(k_gddelta128reg_, nh, 1, 1, 512, 1, 1, 0, args);
    } else if (k_gddelta128_) {
      void* args[] = {&pq, &pk, &pv, &pg, &pbeta, &pS, &po, &t, &nh, &nk,
                      &kdd, &vdd, &khm, &qscale};
      cuda::launch(k_gddelta128_, nh, 1, 1, 512, 1, 1, 0, args);
    } else {
      void* args[] = {&pq, &pk, &pv, &pg, &pbeta, &pS, &po, &t, &nh, &nk,
                      &kdd, &vdd, &khm, &qscale};
      cuda::launch(k_gddelta_, nh, 1, 1, vd, 1, 1, 2 * kd * 4, args);
    }
  }
  q4_dbg_buf("lin_beta", layer, q35_beta_, (long long)T * nvh);
  q4_dbg_buf("lin_g", layer, q35_g_, (long long)T * nvh);
  q4_dbg_buf("lin_S_pre", layer, const_cast<cuda::Buffer&>(w.rec_state), 2048);
  q4_dbg_buf("lin_qn", layer, q35_q_, (long long)T * key_dim);
  q4_dbg_buf("lin_o_raw", layer, q35_o_, (long long)T * value_dim);
  q4_dbg_buf("lin_S_post", layer, const_cast<cuda::Buffer&>(w.rec_state), 2048);
  if (std::getenv("ENGINE_Q4_DBG") && layer == 0)
    std::fprintf(stderr, "[q4lin] T=%d fused=%d nvh=%d nkh=%d kd=%d vd=%d\n", T,
                 (int)fused_ssm, nvh, nkh, kd, vd);
  // Gated RMSNorm over values (plain ssm_norm weight), then output projection.
  q4_dbg_buf("lin_z", layer, q35_z_, (long long)T * value_dim);
  // k_gddelta128f_ already applies the gated RMSNorm epilogue; only the split
  // (non-fused) path needs the separate norm launch.
  if (!fused_ssm) {
    void* po = q35_o_.data();
    void* pz = q35_z_.data();
    void* pw = w.norm_w.data();
    int rows = T, D = vd;
    float eps = kQ4Eps;
    void* args[] = {&po, &pz, &pw, &rows, &D, &eps};
    cuda::launch(k_gdnorm_, T * nvh, 1, 1, 128, 1, 1, 128 * 4, args);
  }
  q4_dbg_buf("lin_o", layer, q35_o_, (long long)T * value_dim);
  matmul(w.out, n_tokens, q35_o_, proj_);
  // No residual add: proj_ is the branch output consumed by the HC inject kernel.
}

// -------------------------------------------------- QSA full attention ------
namespace {
// Radix/insertion hybrid top-k over host scores: returns indices of the k largest.
void q4_topk(const float* s, int n, int k, std::vector<int>& out) {
  out.resize(n);
  for (int i = 0; i < n; ++i) out[i] = i;
  auto cmp = [s](int a, int b) { return s[a] > s[b]; };
  if (k < n) {
    std::partial_sort(out.begin(), out.begin() + k, out.end(), cmp);
    out.resize(k);
  } else {
    std::sort(out.begin(), out.end(), cmp);
  }
}
}  // namespace

void DenseRunner::run_q4_full_attn(int layer, int n_tokens, int start_pos) {
  auto& L = layers_[layer];
  auto& w = L.q35;
  const int T = n_tokens;
  const int H = n_head_;
  const int KV = n_kv_;
  const int D = head_dim_;  // 256
  const int rd = ir_.attn.rope_dim;
  const int K = q4_idx_klen_;  // 128

  // qfull = mixed @ attn_q^T ([T, H*2D]), k/v projections.
  matmul(w.qp, T, hn_, q35_qfull_);
  matmul(w.kp, T, hn_, q35_attn_k_);
  matmul(w.vp, T, hn_, q35_attn_v_);
  q4_dbg_buf("qfull", layer, q35_qfull_, static_cast<long long>(T) * H * 2 * D);
  q4_dbg_buf("kraw", layer, q35_attn_k_, static_cast<long long>(T) * KV * D);
  q4_dbg_buf("vraw", layer, q35_attn_v_, static_cast<long long>(T) * KV * D);
  // Split [q | gate] per head.
  {
    void* ps = q35_qfull_.data();
    void* pq = q35_attn_q_.data();
    void* pg = q35_gate_.data();
    int t = T, nh = H, d = D;
    void* args[] = {&ps, &pq, &pg, &t, &nh, &d};
    cuda::launch(k_q35split_, T, H, 1, 128, 1, 1, 0, args);
  }
  q4_dbg_buf("q_pre", layer, q35_attn_q_, static_cast<long long>(T) * H * D);
  q4_dbg_buf("gate", layer, q35_gate_, static_cast<long long>(T) * H * D);
  // Per-head QK RMSNorm (over the 256-wide head dim).
  {
    void* px = q35_attn_q_.data();
    void* pw = w.q_norm.data();
    void* py = q35_attn_q_.data();
    int d = D;
    float eps = kQ4Eps;
    void* args[] = {&px, &pw, &py, &d, &eps};
    cuda::launch(k_rms_, T * H, 1, 1, 256, 1, 1, 256 * 4, args);
  }
  {
    void* px = q35_attn_k_.data();
    void* pw = w.k_norm.data();
    void* py = q35_attn_k_.data();
    int d = D;
    float eps = kQ4Eps;
    void* args[] = {&px, &pw, &py, &d, &eps};
    cuda::launch(k_rms_, T * KV, 1, 1, 256, 1, 1, 256 * 4, args);
  }
  // Partial RoPE on the first `rd` dims at absolute positions.
  if (rd > 0 && k_ropestrided_) {
    void* pb = q35_attn_q_.data();
    void* pp = pos_dev_.data();
    int nh = H, stride = D, rdd = rd, off = 0;
    void* pf = rope_freqs_dev_.data();
    float ms = rope_mscale_;
    void* args[] = {&pb, &pp, &nh, &stride, &rdd, &off, &pf, &ms};
    cuda::launch(k_ropestrided_, T, H, 1, rd / 2, 1, 1, 0, args);
  }
  if (rd > 0 && k_ropestrided_) {
    void* pb = q35_attn_k_.data();
    void* pp = pos_dev_.data();
    int nh = KV, stride = D, rdd = rd, off = 0;
    void* pf = rope_freqs_dev_.data();
    float ms = rope_mscale_;
    void* args[] = {&pb, &pp, &nh, &stride, &rdd, &off, &pf, &ms};
    cuda::launch(k_ropestrided_, T, KV, 1, rd / 2, 1, 1, 0, args);
  }
  kv_write_layer(L, T, q35_attn_k_, q35_attn_v_);
  q4_dbg_buf("q_post", layer, q35_attn_q_, static_cast<long long>(T) * H * D);
  q4_dbg_buf("k_post", layer, q35_attn_k_, static_cast<long long>(T) * KV * D);

  const int ctx_end = start_pos + T;
  // Long-context path: block-sparse attention with the QSA indexer.
  if (ctx_end > q4_sparse_min_ && L.q4.has_idx) {
    // Indexer q: raw = mixed @ idx_qp^T  ([T, 4*K]); k: raw = mixed @ idx_kp^T ([T, K]).
    const int IH = q4_idx_nhead_;
    std::vector<float> qraw(static_cast<size_t>(T) * IH * K, 0.f);
    std::vector<float> kraw(static_cast<size_t>(T) * K, 0.f);
    cublas::gemm_f32_nt(T, IH * K, hidden_, static_cast<const float*>(hn_.data()),
                        static_cast<const float*>(L.q4.idx_qp.data()), qraw.data());
    cublas::gemm_f32_nt(T, K, hidden_, static_cast<const float*>(hn_.data()),
                        static_cast<const float*>(L.q4.idx_kp.data()), kraw.data());
    q4_idx_q_.upload_async(qraw.data(), qraw.size() * 4);
    q4_idx_k_.upload_async(kraw.data(), kraw.size() * 4);
    {
      // Append raw indexer keys to the per-layer indexer cache (positions start_pos..).
      cuda::copy_d2d_async(static_cast<float*>(L.q4.idx_kc.data()) +
                               static_cast<size_t>(start_pos) * K,
                           q4_idx_k_.data(), static_cast<size_t>(T) * K * 4);
    }
    {
      void* pqraw = q4_idx_q_.data();
      void* pqn = L.q4.idx_q_norm.data();
      void* pf = rope_freqs_dev_.data();
      void* pqo = q4_idx_q_.data();
      int rows = T, sp = start_pos, d = K;
      float eps = kQ4Eps;
      void* args[] = {&pqraw, &pqn, &pf, &pqo, &rows, &sp, &d, &eps};
      cuda::launch(mod_->kernel("q4_idx_q_norm_rope"), T * IH, 1, 1, 128, 1, 1, 0, args);
    }
    const int nbmax = (ctx_end + 3) / 4;
    {
      void* pkraw = L.q4.idx_kc.data();
      void* pkn = L.q4.idx_k_norm.data();
      void* pf = rope_freqs_dev_.data();
      void* pkb = q4_idx_kb_.data();
      int nb = nbmax, d = K;
      float eps = kQ4Eps;
      void* args[] = {&pkraw, &pkn, &pf, &pkb, &nb, &d, &eps};
      cuda::launch(mod_->kernel("q4_idx_block_keys"), nbmax, 1, 1, 128, 1, 1, 0, args);
    }
    {
      void* pq = q4_idx_q_.data();
      void* pkb = q4_idx_kb_.data();
      void* ps = q4_idx_scores_.data();
      int t = T, nbm = nbmax, ih = IH, d = K, sp = start_pos;
      float isd = 1.0f / std::sqrt(static_cast<float>(K));
      void* args[] = {&pq, &pkb, &ps, &t, &nbm, &ih, &d, &sp, &isd};
      cuda::launch(mod_->kernel("q4_idx_scores"), T, 1, 1, 128, 1, 1, 0, args);
    }
    cuda::stream_sync();
    q4_idx_scores_.download(q4_scores_host_.data(), static_cast<size_t>(T) * nbmax * 4);
    int kk = std::min(q4_idx_topk_, nbmax);
    std::vector<int> top;
    for (int t = 0; t < T; ++t) {
      const int p = start_pos + t;
      const int nb = (p + 1) / 4;
      int* sel = q4_sel_host_.data() + static_cast<size_t>(t) * 2052;
      int cnt = 0;
      int kb = std::min(kk, nb);
      q4_topk(q4_scores_host_.data() + static_cast<size_t>(t) * nbmax, nb, kb, top);
      // Selected blocks: all 4 tokens of each chosen block.
      for (int j : top) {
        for (int q = 0; q < 4; ++q) sel[cnt++] = j * 4 + q;
        if (cnt >= 2048) break;
      }
      // Tail tokens not covered by whole blocks (partial block + context window edge).
      const int tail0 = (nb - kb) * 4;
      for (int j = tail0; j <= p && cnt < 2052; ++j) {
        if (j >= 0) sel[cnt++] = j;
      }
      q4_cnt_host_[t] = cnt;
      (void)tail0;
    }
    q4_sel_.upload(q4_sel_host_.data(), static_cast<size_t>(T) * 2052 * 4);
    q4_cnt_.upload(q4_cnt_host_.data(), static_cast<size_t>(T) * 4);
    {
      void* pq = q35_attn_q_.data();
      void* pk = L.kc.data();
      void* pv = L.vc.data();
      void* psel = q4_sel_.data();
      void* pcnt = q4_cnt_.data();
      void* po = attn_.data();
      int t = T, nh = H, nkv = KV, d = D, ms = max_seq_;
      float sc = 1.0f / std::sqrt(static_cast<float>(D));
      void* args[] = {&pq, &pk, &pv, &psel, &pcnt, &po, &t, &nh, &nkv, &d, &ms, &sc};
      cuda::launch(mod_->kernel("q4_sparse_attn"), T, H, 1, D, 1, 1, 0, args);
    }
  } else {
    run_attn(L, T, start_pos, q35_attn_q_, attn_);
  }
  // Output gate: attn_ *= sigmoid(gate).
  q4_dbg_buf("attn_raw", layer, attn_, static_cast<long long>(T) * H * D);
  {
    void* pa = attn_.data();
    void* pg = q35_gate_.data();
    int n = T * H * D;
    void* args[] = {&pa, &pg, &n};
    cuda::launch(k_q35gate_, (n + 255) / 256, 1, 1, 256, 1, 1, 0, args);
  }
  q4_dbg_buf("attn_g", layer, attn_, static_cast<long long>(T) * H * D);
  matmul(w.op, T, attn_, proj_);
  // No residual add: proj_ is the branch output consumed by the HC inject kernel.
}

// -------------------------------------------------------------- layer -------
void DenseRunner::run_q4_layer(int layer, int n_tokens, int start_pos) {
  auto& L = layers_[layer];
  const int T = n_tokens;
  const long long total_h = static_cast<long long>(T) * hidden_;
  const long long total_hcw = static_cast<long long>(T) * q4_hcw_;
  q4_dbg_buf("h_in", layer, q4_h_, total_hcw);
  if (L.q4.has_ple) run_q4_ple(layer, T);
  q4_dbg_buf("h_ple", layer, q4_h_, total_hcw);
  // ---- attention branch ----
  q4_hc_mixer(L, /*ffn=*/false, T);  // hn_ = mixed, q4_inj_ = inj
  q4_dbg_buf("hnA", layer, q4_hn_, total_hcw);
  q4_dbg_buf("aA", layer, q4_a_, static_cast<long long>(T) * q4_lr_);
  q4_dbg_buf("mixA", layer, hn_, total_h);
  q4_dbg_buf("injA", layer, q4_inj_, static_cast<long long>(T) * q4_hc_);
  q4_dbg_buf("uA", layer, q4_u_, static_cast<long long>(T) * q4_lr_);
  q4_dbg_buf("mA", layer, q4_m_, total_hcw);
  if (L.is_linear)
    run_q4_linear_attn(layer, T, start_pos);
  else
    run_q4_full_attn(layer, T, start_pos);
  q4_dbg_buf("branchA", layer, proj_, total_h);
  {
    void* ph = q4_h_.data();
    void* pinj = q4_inj_.data();
    void* py = proj_.data();
    int rows = T, H = hidden_, hc = q4_hc_;
    void* args[] = {&ph, &pinj, &py, &rows, &H, &hc};
    cuda::launch(mod_->kernel("q4_hc_inject"), T, 1, 1, 256, 1, 1, 0, args);
  }
  q4_dbg_buf("h_attn", layer, q4_h_, total_hcw);
  // ---- FFN branch (MoE) ----
  q4_hc_mixer(L, /*ffn=*/true, T);  // hn_ = mixed
  q4_dbg_buf("mixF", layer, hn_, total_h);
  // run_moe computes y = MoE(hn_) and adds it into x_; zero x_ first so x_ == y.
  zero_device_buffer(x_, total_h);
  run_moe(layer, T);
  q4_dbg_buf("moeOut", layer, x_, total_h);
  {
    void* ph = q4_h_.data();
    void* pinj = q4_inj_.data();
    void* py = x_.data();
    int rows = T, H = hidden_, hc = q4_hc_;
    void* args[] = {&ph, &pinj, &py, &rows, &H, &hc};
    cuda::launch(mod_->kernel("q4_hc_inject"), T, 1, 1, 256, 1, 1, 0, args);
  }
  q4_dbg_buf("h_out", layer, q4_h_, total_hcw);
}

// -------------------------------------------------------------- pipeline ----
void DenseRunner::run_qwen4exp_pipeline(int n_tokens, int start_pos, bool last_row_only,
                                        int logit_row) {
  const int n = n_tokens;
  const int T = n;
  const long long total_h = static_cast<long long>(T) * hidden_;
  if (start_pos == 0) {
    q4_reset_state();
    void* px = x_.data();
    void* ph = q4_h_.data();
    int rows = n, H = hidden_, hc = q4_hc_;
    void* args[] = {&px, &ph, &rows, &H, &hc};
    cuda::launch(mod_->kernel("q4_broadcast_h"), static_cast<int>((total_h + 255) / 256), 1, 1,
                 256, 1, 1, 0, args);
  }
  q4_dbg_buf("h_init", -1, q4_h_, total_h * q4_hc_);
  for (int l = 0; l < ir_.n_layer; ++l) run_q4_layer(l, n, start_pos);
  q4_dbg_buf("h_final", 99, q4_h_, total_h * q4_hc_);
  // Final hyper-connection mixer (no inject) with the global output_hc_* weights.
  q4_grms(q4_h_.data(), q4_out_hc_norm_.data(), q4_hn_.data(), n, q4_hcw_);
  q4_dbg_buf("fhn", 99, q4_hn_, static_cast<long long>(n) * q4_hcw_);
  matmul(q4_out_hc_down_, n, q4_hn_, q4_u_);
  q4_dbg_buf("fu", 99, q4_u_, static_cast<long long>(n) * q4_lr_);
  {
    void* pu = q4_u_.data();
    void* pa = q4_a_.data();
    long long total = static_cast<long long>(n) * q4_lr_;
    void* args[] = {&pu, &pa, &total};
    cuda::launch(mod_->kernel("q4_silu_quarter"), static_cast<int>((total + 255) / 256), 1, 1,
                 256, 1, 1, 0, args);
  }
  q4_dbg_buf("fa", 99, q4_a_, static_cast<long long>(n) * q4_lr_);
  matmul(q4_out_hc_up_, n, q4_a_, q4_m_);
  q4_dbg_buf("fm", 99, q4_m_, static_cast<long long>(n) * q4_hcw_);
  {
    void* phn = q4_hn_.data();
    void* pm = q4_m_.data();
    void* pmixed = hn_.data();
    void* pnull = nullptr;
    int rows = n, H = hidden_, hc = q4_hc_;
    void* args[] = {&phn, &pm, &pmixed, &pnull, &pnull, &rows, &H, &hc};
    cuda::launch(mod_->kernel("q4_hc_combine"), n, 1, 1, 256, 1, 1, 0, args);
  }
  // Logits: plain lm_head, no final RMSNorm.
  const int rows = last_row_only ? 1 : n;
  ensure_logits_rows(rows);
  cuda::Buffer* head_in = &hn_;
  if (rows == 1 && last_row_only && n > 1) {
    cuda::copy_d2d_async(q4_mixed_.data(),
                         static_cast<const float*>(hn_.data()) +
                             static_cast<size_t>(n - 1) * hidden_,
                         static_cast<size_t>(hidden_) * 4);
    head_in = &q4_mixed_;
  }
  if (lm_head_qt_.valid) {
    matmul(lm_head_qt_, rows, *head_in, logits_);
  } else {
    if (w_lm_.data() == nullptr) w_lm_ = upload(lm_head_f32());
    cublas::gemm_f32_nt(rows, vocab_, hidden_, static_cast<const float*>(head_in->data()),
                        static_cast<const float*>(w_lm_.data()),
                        static_cast<float*>(logits_.data()));
  }
  q4_dbg_buf("mixed", 99, hn_, total_h);
  q4_dbg_buf("logits", 99, logits_, static_cast<long long>(rows) * vocab_);
  if (ext_logit_softcap_ > 0.0 && logits_.data()) {
    long long total = static_cast<long long>(rows) * vocab_;
    void* px = logits_.data();
    float sc = static_cast<float>(ext_logit_softcap_);
    void* args[] = {&px, &sc, &total};
    cuda::launch(k_softcap_, static_cast<int>((total + 255) / 256), 1, 1, 256, 1, 1, 0, args);
  }
  if (head_topk_ && rows == 1 && k_topkpart_ && k_topkfinal_ && topk_nblk_ > 0) {
    int kk = head_topk_max_;
    void* px = logits_.data();
    void* ppv = topk_pv_.data();
    void* ppi = topk_pi_.data();
    int nv = vocab_, nb = topk_nblk_;
    void* a1[] = {&px, &ppv, &ppi, &nv, &nb, &kk};
    cuda::launch(k_topkpart_, nb, 1, 1, 256, 1, 1, 0, a1);
    void* pov = topk_ov_.data();
    void* poi = topk_oi_.data();
    int nc = nb * kk;
    void* a2[] = {&ppv, &ppi, &nc, &kk, &poi, &pov};
    cuda::launch(k_topkfinal_, 1, 1, 1, 256, 1, 1, 0, a2);
  }
  (void)logit_row;
}

}  // namespace runner
