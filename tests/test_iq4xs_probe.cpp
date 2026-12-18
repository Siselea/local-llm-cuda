// Debug probe: run the CPU IQ4_XS / Q4_K matvec on raw GGUF tensor bytes.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include "engine/cpu_matvec.h"

static std::vector<unsigned char> rd(const char* p, size_t n) {
  std::vector<unsigned char> b(n);
  FILE* f = std::fopen(p, "rb");
  if (!f || std::fread(b.data(), 1, n, f) != n) { std::fprintf(stderr, "read fail %s\n", p); std::exit(1); }
  std::fclose(f);
  return b;
}
int main() {
  auto xb = rd("build/q4dump_0_mixF.bin", 2048 * 4);
  const float* x = reinterpret_cast<const float*>(xb.data());
  auto raw = rd("build/xs_gate40.raw", 557056);
  std::vector<float> out(512);
  cpu::matvec_mt("IQ4_XS", raw.data(), 512, 2048, x, out.data());
  FILE* f = std::fopen("build/xs_gate40_out.f32", "wb");
  std::fwrite(out.data(), 4, out.size(), f);
  std::fclose(f);
  std::printf("gate first %g %g %g\n", out[0], out[1], out[2]);

  auto ab = rd("build/q4moe_a40.f32", 512 * 4);
  const float* a = reinterpret_cast<const float*>(ab.data());
  auto kd = rd("build/k_down40.raw", 589824);
  std::vector<float> d(2048);
  cpu::matvec_mt("Q4_K", kd.data(), 2048, 512, a, d.data());
  std::printf("down(mt) first %g %g %g %g\n", d[0], d[1], d[2], d[3]);
  std::vector<float> d2(2048);
  cpu::matvec("Q4_K", kd.data(), 2048, 512, a, d2.data());
  std::printf("down(mv) first %g %g %g %g\n", d2[0], d2[1], d2[2], d2[3]);
  FILE* f2 = std::fopen("build/k_down40_out.f32", "wb");
  std::fwrite(d.data(), 4, d.size(), f2);
  std::fclose(f2);
  return 0;
}
