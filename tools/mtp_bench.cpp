// P1 MTP measurement tool: loads the model ONCE and compares the plain greedy decode
// against MTP speculative decoding for k = 1,2,3 on natural-language and negative-control
// (highly repetitive) prompts.
//
//   mtp_bench --model M.gguf [--n 200] [--neg-n 120] [--ctx 4096] [--plain-only]
//
// For every prompt it prints:
//   [plain] prompt=.. n=.. decode_ms=.. tok/s=.. p50=.. p95=.. max=..
//   [spec ] prompt=.. k=.. gen_match=.. alpha=.. drafted=.. accepted=.. decode_ms=.. tok/s=..
//           draft_ms/round=.. verify_ms/round=.. verify_batch_ms=..
// `gen_match` compares the emitted ids with the plain greedy sequence (must be "yes").
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "engine/config.h"
#include "engine/cuda.h"
#include "engine/runner.h"
#include "engine/tokenizer.h"

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

runner::Container detect_container(const std::string& path) {
  std::error_code ec;
  if (std::filesystem::is_directory(path, ec)) return runner::Container::Safetensors;
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (f) {
    char magic[4] = {0, 0, 0, 0};
    const size_t got = std::fread(magic, 1, 4, f);
    std::fclose(f);
    if (got == 4 && std::memcmp(magic, "GGUF", 4) == 0) return runner::Container::Gguf;
    return runner::Container::Safetensors;
  }
  return path.find(".gguf") != std::string::npos ? runner::Container::Gguf
                                                 : runner::Container::Safetensors;
}

struct Prompt {
  const char* name;
  const char* text;
};

const Prompt kPrompts[] = {
    {"zh_natural",
     "请用中文写一篇关于春天与城市生活的短散文，要求语言优美、细节丰富、结构完整，"
     "字数大约三百字，并且自然地分段。"},
    {"en_natural",
     "Write a detailed, well-structured explanation of how photosynthesis works and why it "
     "matters for life on Earth. Use about 300 words and organize it into clear paragraphs."},
    {"zh_repeat",
     "请把下面这句话连续重复一百遍，每遍之间用分号隔开，不要添加任何其它内容："
     "天空是蓝色的。"},
};

}  // namespace

int main(int argc, char** argv) {
  engine::config::Config& cfg = engine::config::Config::get();
  std::string model;
  int n_nat = 200, n_neg = 120, ctx = 4096;
  bool plain_only = false;
  int repeat_spec = 1;   // run each spec config N times and compare ids (determinism test)
  std::string only;      // --only <substr>: restrict to matching prompt names
  std::vector<std::string> filtered;
  filtered.push_back(argv[0]);
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&](const char* what) -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + what);
      return argv[++i];
    };
    if (a == "--model") model = need("--model");
    else if (a == "--n") n_nat = std::atoi(need("--n").c_str());
    else if (a == "--neg-n") n_neg = std::atoi(need("--neg-n").c_str());
    else if (a == "--ctx") ctx = std::atoi(need("--ctx").c_str());
    else if (a == "--plain-only") plain_only = true;
    else if (a == "--repeat-spec") repeat_spec = std::atoi(need("--repeat-spec").c_str());
    else if (a == "--only") only = need("--only");
    else filtered.push_back(a);
  }
  std::vector<char*> cargv;
  for (auto& s : filtered) cargv.push_back(const_cast<char*>(s.c_str()));
  std::vector<std::string> positional, unparsed;
  std::string cfg_err;
  if (!cfg.parse_command_line(static_cast<int>(cargv.size()), cargv.data(), 1, &positional,
                              &unparsed, &cfg_err)) {
    std::fprintf(stderr, "config error: %s\n", cfg_err.c_str());
    return 2;
  }
  if (model.empty() && !positional.empty()) model = positional[0];
  if (model.empty()) {
    std::fprintf(stderr, "missing --model\n");
    return 2;
  }
  try {
    engine::tokenizer::Tokenizer tk = engine::tokenizer::Tokenizer::load(model);
    runner::DenseRunner r(model, ctx, detect_container(model));
    const int vocab = r.vocab();
    const bool mtp_ok = r.mtp_available();
    std::printf("[bench] model=%s ctx=%d vocab=%d mtp_available=%d\n", model.c_str(), ctx, vocab,
                static_cast<int>(mtp_ok));
    auto argmax = [&](const std::vector<float>& row) {
      int best = 0;
      for (int i = 1; i < vocab; ++i)
        if (row[i] > row[best]) best = i;
      return best;
    };
    auto plain_greedy = [&](const std::vector<int>& ids, int n_gen, std::vector<int>* out,
                            std::vector<double>* times) {
      auto logits = r.forward(ids, 0, true);
      std::vector<float> last(logits.end() - vocab, logits.end());
      int pos = static_cast<int>(ids.size());
      int next = argmax(last);
      out->clear();
      times->clear();
      for (int i = 0; i < n_gen; ++i) {
        out->push_back(next);
        if (i + 1 == n_gen) break;
        const auto s0 = Clock::now();
        runner::DenseRunner::TopKResult tkr;
        auto o = r.forward_topk({next}, pos++, 5, &tkr);
        times->push_back(ms_since(s0));
        if (!o.empty()) {
          last.assign(o.end() - vocab, o.end());
          next = argmax(last);
        } else {
          next = tkr.idx[0];
        }
      }
    };
    for (const Prompt& p : kPrompts) {
      if (!only.empty() && std::string(p.name).find(only) == std::string::npos) continue;
      const std::vector<int> ids = tk.encode(p.text, false, true);
      const bool is_neg = std::strstr(p.name, "repeat") != nullptr;
      const int n_gen = is_neg ? n_neg : n_nat;
      std::vector<int> gref;
      std::vector<double> times;
      const auto t0 = Clock::now();
      plain_greedy(ids, n_gen, &gref, &times);
      const double plain_ms = ms_since(t0);
      std::vector<double> sorted = times;
      std::sort(sorted.begin(), sorted.end());
      const auto pct = [&](double q) {
        if (sorted.empty()) return 0.0;
        size_t i = static_cast<size_t>(q * (sorted.size() - 1));
        return sorted[i];
      };
      double sum = 0;
      for (double t : times) sum += t;
      std::printf(
          "[plain] prompt=%s n=%d decode_ms=%.1f tok/s=%.2f mean=%.2f p50=%.2f p95=%.2f "
          "max=%.2f\n",
          p.name, n_gen, plain_ms, (n_gen - 1) * 1000.0 / std::max(plain_ms, 1e-9),
          sum / std::max<size_t>(times.size(), 1), pct(0.50), pct(0.95),
          sorted.empty() ? 0.0 : sorted.back());
      std::fflush(stdout);
      if (plain_only || !mtp_ok) continue;
      for (int k = 1; k <= 3; ++k) {
        engine::config::Config::get().set("mtp", "1", engine::config::Source::Cli, nullptr);
        engine::config::Config::get().set("mtp_k", std::to_string(k),
                                          engine::config::Source::Cli, nullptr);
        runner::DenseRunner::SpecStats st;
        const auto s0 = Clock::now();
        std::vector<int> gen = r.spec_generate(ids, n_gen, &st);
        const double wall = ms_since(s0);
        const double alpha = st.drafted ? static_cast<double>(st.accepted) / st.drafted : 0.0;
        int first_bad = -1;
        const int cmp = std::min(static_cast<int>(gen.size()), static_cast<int>(gref.size()));
        for (int i = 0; i < cmp; ++i)
          if (gen[i] != gref[i]) { first_bad = i; break; }
        const bool match = first_bad < 0 && gen.size() == gref.size();
        const double dec_ms = st.decode_tokens > 0 ? st.decode_ms / st.decode_tokens : 0.0;
        // Repeatability: rerun the same config N times; ids must be identical.
        int repeat_mismatch = 0;
        int repeat_first_bad = -1;
        for (int rep = 1; rep < repeat_spec; ++rep) {
          runner::DenseRunner::SpecStats st2;
          std::vector<int> g2 = r.spec_generate(ids, n_gen, &st2);
          if (g2 != gen && repeat_first_bad < 0) {
            repeat_first_bad = 0;
            const int c = std::min(static_cast<int>(g2.size()), static_cast<int>(gen.size()));
            for (int i = 0; i < c; ++i)
              if (g2[i] != gen[i]) { repeat_first_bad = i; break; }
          }
          ++repeat_mismatch;
        }
        std::printf(
            "[spec ] prompt=%s k=%d gen_match=%s first_bad=%d alpha=%.4f drafted=%d "
            "accepted=%d rounds=%d decode_ms=%.1f tok/s=%.2f wall_ms=%.1f "
            "draft_ms_round=%.2f verify_ms_round=%.2f verify_batch_ms=%.2f "
            "emitted=%d repeats=%d repeat_stable=%s repeat_first_bad=%d\n",
            p.name, k, match ? "yes" : "NO", first_bad, alpha, st.drafted, st.accepted,
            st.rounds, dec_ms, dec_ms > 0 ? 1000.0 / dec_ms : 0.0, wall,
            st.rounds ? st.draft_ms / st.rounds : 0.0,
            st.rounds ? st.verify_ms / st.rounds : 0.0,
            st.verify_fwd ? st.verify_ms / st.verify_fwd : 0.0,
            static_cast<int>(gen.size()), repeat_spec,
            repeat_first_bad < 0 ? "yes" : "NO", repeat_first_bad);
        std::fflush(stdout);
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
  }
}
