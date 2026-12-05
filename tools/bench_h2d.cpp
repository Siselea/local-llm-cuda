// PD-split spike: host<->device transfer bandwidth for the "stream experts through VRAM
// during prefill" idea.  Measures pinned / pageable H2D, queued async copies, D2H (KV
// offload), and file->pinned read bandwidth (page-cache warm).
//
// usage: bench_h2d [--chunk-mb 512] [--iters 8] [--file <path>]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "engine/cuda.h"

namespace {

double now_ms() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

double gbps(size_t bytes, double ms) {
  if (ms <= 0) return 0.0;
  return static_cast<double>(bytes) / 1e9 / (ms / 1e3);
}

}  // namespace

int main(int argc, char** argv) {
  size_t chunk_mb = 512;
  int iters = 8;
  std::string file;
  for (int i = 1; i + 1 < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--chunk-mb") chunk_mb = static_cast<size_t>(std::stoul(argv[++i]));
    else if (a == "--iters") iters = std::stoi(argv[++i]);
    else if (a == "--file") file = argv[++i];
  }
  try {
    cuda::init();
  } catch (const std::exception& e) {
    std::printf("no CUDA device: %s\n", e.what());
    return 1;
  }
  const auto mi = cuda::mem_info();
  std::printf("device free: %.0f MiB / %.0f MiB\n", mi.free_bytes / 1048576.0,
              mi.total_bytes / 1048576.0);
  std::printf("=== host->VRAM bandwidth (chunk sweep, best of %d) ===\n", iters);
  std::printf("%10s %14s %16s %16s\n", "chunk", "pinned sync", "pageable sync", "pinned queued x2");
  for (size_t mb : {2u, 8u, 64u, 256u, 512u, 1024u}) {
    if (mb > chunk_mb * 2) continue;
    const size_t bytes = mb << 20;
    cuda::PinnedBuffer pin(bytes);
    std::memset(pin.data(), 0x5a, bytes);
    cuda::Buffer dev(bytes);
    std::vector<unsigned char> page(bytes, 0x3c);

    auto bench_sync = [&](const void* src) {
      dev.upload(src, bytes);  // warmup (kernel/module + first-touch)
      double best = 1e9;
      for (int i = 0; i < iters; ++i) {
        const double t0 = now_ms();
        dev.upload(src, bytes);
        cuda::sync();
        const double dt = now_ms() - t0;
        if (dt < best) best = dt;
      }
      return gbps(bytes, best);
    };
    const double pin_gbps = bench_sync(pin.data());
    const double page_gbps = bench_sync(page.data());

    // queued double-buffered uploads: two device buffers, issue async copies back to back
    // (one stream), sync once; this is the best case the prefill streamer can reach.
    cuda::Buffer dev2(bytes);
    std::vector<cuda::PinnedBuffer> pins;
    for (int i = 0; i < 2; ++i) {
      pins.emplace_back(bytes);
      std::memset(pins.back().data(), 0x11 * static_cast<unsigned char>(i + 1), bytes);
    }
    dev.upload(pins[0].data(), bytes);
    const int queued = std::max(2, iters);
    const double t0 = now_ms();
    for (int i = 0; i < queued; ++i) {
      (i % 2 == 0 ? dev : dev2).upload_async(pins[i % 2].data(), bytes);
    }
    cuda::sync();
    const double queued_gbps = gbps(bytes * static_cast<size_t>(queued), now_ms() - t0);

    std::printf("%7zu MB %12.1f GB/s %13.1f GB/s %13.1f GB/s\n", mb, pin_gbps, page_gbps,
                queued_gbps);
  }

  // D2H: KV/SSM migration cost at prefill->decode switch (335 MB KV for ctx 8192).
  {
    const size_t bytes = 335u << 20;
    cuda::Buffer dev(bytes);
    cuda::PinnedBuffer pin(bytes);
    cuda::Buffer src(bytes);
    const double t0 = now_ms();
    dev.download(pin.data(), bytes);
    cuda::sync();
    const double dt = now_ms() - t0;
    std::printf("=== D2H (KV/SSM switch estimate, 335 MB): %.1f GB/s, %.1f ms ===\n", gbps(bytes, dt), dt);
  }

  // File -> pinned (page cache warm): the streamer must read the layer from disk before it
  // can upload it, so the real lower bound is max(disk-read, H2D).
  if (!file.empty()) {
    const size_t bytes = 512u << 20;
    std::ifstream f(file, std::ios::binary);
    if (!f) {
      std::printf("file open failed: %s\n", file.c_str());
    } else {
      cuda::PinnedBuffer pin(bytes);
      double best = 1e9;
      for (int i = 0; i < 3; ++i) {
        f.clear();
        f.seekg(0, std::ios::beg);
        const double t0 = now_ms();
        f.read(reinterpret_cast<char*>(pin.data()), static_cast<std::streamsize>(bytes));
        const double dt = now_ms() - t0;
        if (dt < best) best = dt;
      }
      std::printf("=== file read -> pinned (512 MB, page cache): %.1f GB/s ===\n", gbps(bytes, best));
    }
  }
  std::printf("done\n");
  return 0;
}
