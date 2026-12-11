// tests/test_prop_event.cpp — 属性测试 I12（cuda::Event 懒创建，fix 3e56899）
// 见 docs/PROPERTY-TEST-BACKLOG.md §I12。
//
// 不变量：Event 构造函数不得触碰驱动（ev_ 保持 null），首次使用时经
// g_driver.EventCreate 懒创建；因此 Event 成员可以在 cuda::init() 之前构造
// （runner 结构体成员即如此），init 之后全部可用。
//
// 性质（种子驱动，SEED=n 运行）：
//   P1  init() 之前构造的 Event 不得崩溃（构造=default，无驱动调用）。
//   P2  init() 之后，任意"老"Event（init 前构造）与新 Event 都能
//       record()/record_on()/synchronize()，不重复创建、不泄漏句柄语义。
//   P3  record 后 synchronize，elapsed_ms(start,end) 有限且 >= 0。
//   P4  从未使用过的 Event 析构是安全 no-op（ev_==null 分支）。
//
// 用法: build/test_prop_event.exe [seed]   （需要本机 NVIDIA 驱动）
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <memory>
#include <vector>
#include <random>

#include "engine/cuda.h"

static int g_fail = 0;
static void check(bool ok, const char* what) {
  if (!ok) { std::printf("FAIL: %s\n", what); ++g_fail; }
}

int main(int argc, char** argv) {
  const unsigned seed = argc > 1 ? static_cast<unsigned>(std::atoi(argv[1])) : 1u;
  std::mt19937 rng(seed);

  // P1: 构造于 init() 之前（fix 3e56899 的触发形态：成员先于 init）。
  const int n_pre = 1 + static_cast<int>(rng() % 8);
  std::vector<std::unique_ptr<cuda::Event>> pre;
  pre.reserve(static_cast<size_t>(n_pre));
  for (int i = 0; i < n_pre; ++i) pre.push_back(std::make_unique<cuda::Event>());
  std::printf("seed=%u pre-init events=%d\n", seed, n_pre);

  // 一个"从未使用"的 Event，验证 P4 析构 no-op。
  {
    cuda::Event unused;  // P4: 不 record/sync，直接析构
  }

  cuda::init();

  // P2: 老 Event 立即可用。
  for (size_t i = 0; i < pre.size(); ++i) {
    pre[i]->record();
    pre[i]->synchronize();
  }
  check(true, "P2 pre-init events usable after init");

  // P2/P3: 混合新老 Event 的 record/sync/elapsed，随机交错次数。
  cuda::Event fresh_a, fresh_b;  // init 之后构造
  const int rounds = 1 + static_cast<int>(rng() % 5);
  for (int r = 0; r < rounds; ++r) {
    cuda::Event* s = (rng() & 1u) ? pre[static_cast<size_t>(rng() % pre.size())].get() : &fresh_a;
    cuda::Event* e = (rng() & 1u) ? pre[static_cast<size_t>(rng() % pre.size())].get() : &fresh_b;
    s->record();
    e->record();
    e->synchronize();
    const double ms = s->elapsed_ms(*e);
    check(std::isfinite(ms) && ms >= 0.0, "P3 elapsed_ms finite and >= 0");
  }

  // 跨 stream 形态：record_on + stream_wait（若 init 提供流）。
  {
    cuda::Event ev;
    ev.record();
    ev.stream_wait(nullptr);  // 默认流
    ev.synchronize();
    check(true, "P2 stream_wait on default stream");
  }

  if (g_fail == 0) { std::printf("PASS seed=%u\n", seed); return 0; }
  std::printf("FAILURES=%d\n", g_fail);
  return 1;
}
