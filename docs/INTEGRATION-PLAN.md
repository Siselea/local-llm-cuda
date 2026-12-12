# 代码整合方案（INTEGRATION PLAN）

生成：2026-12-11，领导层会话（静态分析，未运行任何构建/测试）。
目标（m00623）：在不影响现有功能的前提下整合代码，目标体量减半；性能另行诚实测量。

## 现状基线（tracked，git ls-files 实测）
- C/C++/CUDA/头文件：56,025 行（tracked，2026-12-11 复测）；Python 工具脚本：24,914 行。
- 最大文件：src/runner.cpp 6,401；src/launcher.cpp 5,224；include/engine/kernels.h 5,058；src/serve.cpp 2,822；include/engine/unicode_tables.h 2,358；src/cpu_matvec.cpp 1,786；src/main.cpp 1,516。
- 测试：tests/ 40 个 .cpp，各自带 int main。

## 杠杆清单（按 风险↑ / 收益↓ 排序）
### L1 删除盘上未跟踪快照副本（已执行）
src/{config,cuda,qwen35,runner}.cpp.v1/.v2/.v3 共 7 文件 13,045 行。
依据：全仓 grep 无任何引用（build.sh SRC 列表、tools/、docs/ 均不引用）；不参与编译；
且**不在 git 跟踪内**（gitignored 盘上快照）。已按「全部清理」授权从磁盘删除；
**对 tracked 基线无影响**——这是磁盘垃圾清理，不是仓库代码缩减。

### L2 测试骨架归一（计划，风险低）
40 个测试各自重复 main/断言宏/小型 GGUF 构造。抽 tests/test_harness.h
（main 骨架 + CHECK 宏 + tiny-gguf builder），预计 -1,500～2,500 行。
仅测试代码，不影响产品行为；验证 = tools/verify.sh 全绿。

### L3 一次性补丁脚本归档（计划，风险低）
tools/ 下 9 个 tracked 的 patch_*.py（patch_deterministic.py 等）为已合并修复的一次性脚本。
移入 tools/archive/ 或删除：预计 -2,000～3,000 行 Python（不计入 C++ 基线）。

### L4 死代码退役（已逐项核实，风险中）
`docs/DEAD-CODE-INVENTORY.md` 用"构建图 + 全仓符号出现次数 + 配置注册表读取点"三种证据核实，
取代了原先按 "TODO/FIXME 标记数" 的估算：
- 可明确坐实：**210 行（0.36%）**（13 个不可达 static/inline 定义 79 行 + 零引用测试 61 行 + 零引用工具 70 行）；
- 把 5 个"文档化的一次性工具"归档：**1,138 行（1.94%）**（含 998 行 tools/*.cpp）；
- 再加 L2 测试 helper 去重：1,509 行（2.57%）；
- 配置/CLI 弃用类别为 **0**（142 个配置键全部有读取点，无死键）。

因此 L4 的真实上限约 **1.1K 行**（其中 82% 是开发工具，不是产品死代码），原先"1–3K"的上界无证据。

### L5 kernels.h 内嵌核函数库（暂缓，风险高）
include/engine/kernels.h 5,058 行内嵌 116 个 NVRTC 核函数源码字符串；src/q4km_kernels.cu（276 行，
3 个 __global__）为 t4 新增独立核，非重复。内嵌字符串是运行时编译的固有成本，
合并为 .cu + 生成器可减 ~3K 行但改动核加载路径，与"不影响现有功能"冲突，暂缓。

### L6 launcher.cpp Win32 UI 重复绘制代码（暂缓，风险高）
5,224 行中大量 paint/布局重复；重构收益 ~1-2K 行但 UI 行为面大，暂缓。

## 诚实核算（基线 = tracked 56,025 行，2026-12-11 实测）
- L1 为磁盘清理，不计入 tracked 基线缩减。
- 安全杠杆合计：L2(~2,000) + L4(~1,100 实测上限) ≈ -3,100 行 ≈ **-5.5%**；L3 另归档 ~2,000–3,000 行 Python 工具（Python 基线 24,914 独立计算）。先前 -7% 的估算高估了 L4 约 900 行，以 DEAD-CODE-INVENTORY 的逐项证据为准。
- tracked C++ 达到 -50%（≈28,000 行）需要 L5/L6 级别的行为面重构，与「不影响现有功能」前提冲突。
- 结论：安全整合上限约 -7%（C++）+ Python 工具归档；-50% 目标在行为不变前提下不可达。
  如需推进必须显式放开行为面、逐条验证并接受回归风险——由用户决策。

## 验证约定（用户执行）
- 每步整合后：bash tools/verify.sh（用户手动运行，本会话一律不运行）。
- 属性测试：engine/tests/test_prop_*.cpp（build.sh 已挂 test_prop_event 目标）。
