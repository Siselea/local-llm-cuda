# 死代码与冗余清单（DEAD-CODE-INVENTORY）

> 只读分析产物；本文件不包含任何代码改动。所有结论均给出 file:line 与可复现命令，未能坐实的条目标注 **待验证**。

- **基线**：HEAD `a6b48e1`（2026-12-12，v0.1.14）。工作区另有未提交改动，本清单以工作区为准并单独标注：
  - `build.sh` 新增 `tests/test_prop_moe_router.cpp`、`tests/test_prop_prefill_stream.cpp`、`tests/test_norm_resolve.cpp` 三个目标（test_norm_resolve 在 build.sh:80）；
  - `src/runner.cpp` 修改；`include/engine/norm_resolve.h` 为新增未跟踪文件。
- **统计口径**：`git ls-files '*.cpp' '*.h' '*.cu' '*.c' '*.hpp' '*.cc' '*.cuh'` → **132 个文件 / 58,780 行**。
  - src 29,203；include/engine 11,627；tests 10,166（其中 44 个 test_*.cpp = 9,503）；tools 6,972；rust-probe 812。
- **方法**：
  1. 构建图 = `build.sh` 的 SRC 行（19 个 .cpp）+ 所有 `build`/`build_gui` 目标行；
  2. 对 src/、include/、tests/、tools/ 全量抽取函数定义（正则 + 花括号跨度），统计每个符号在全仓文本中的出现次数，==1 判为不可达；
  3. 用 `git grep -w` 逐条复核（只命中定义行）；
  4. `src/config.cpp` 注册表（kDefs，142 键）与全部读取点比对，找"注册但从未读取"的死配置键。

---

## 1. 摘要表

| 类别 | 候选数 | 估计可删行数 | 风险 | 验证方式 |
|---|---|---|---|---|
| A1 未被任何构建目标引用的开发工具（tools/*.cpp） | 6 | 998（其中 70 行零文档引用） | 低（probe_i8blas）/ 中（其余 5 个被 tools/README.md 与 docs/reports 引用） | `bash build.sh` 无影响；归档后清理 6 处 md 引用 |
| A2 零引用测试文件（tests/test_t6_integration.cpp） | 1 | 61 | 低 | `bash build.sh` |
| B 不可达符号（static / 全仓仅定义一次） | 13 个定义 | 79 | 低 | `bash build.sh` + `tools/verify.sh` / `verify_serve.sh` |
| B2 头文件 inline 仅定义未调用 | 6 | 约 25（未计入） | 中（公开 API 面，**待验证**） | 需先确认无外部 consumer |
| C 产品代码重复实现 | 8 组 | 约 150（合并收益，非删除） | 中（需共享头 + 改签名） | `bash build.sh` + `tools/verify*.sh` |
| C2 测试 helper 重复（L2 素材） | 13 组 | 371（去重收益） | 低 | 合并到 tests/test_util.h 后 `bash build.sh` |
| D 被 CLI/config 弃用的旧路径 | **0** | 0 | — | 注册表/读取点比对（负结论） |
| E 未跟踪回滚快照（.gitignore，不计入 %） | 5 | 7,050 | 低（仅工作区清理） | 不进 git，删前确认实验已结束 |

**可低风险删除占比（明确坐实）**：79 + 61 + 70 = **210 行 = 0.36%**（相对 58,780 行）。
**若把 5 个"文档化的一次性工具"一并归档**：998 + 61 + 79 = **1,138 行 = 1.94%**（需同步改 6 处文档，风险中低）。
**再加 L2 测试 helper 去重**：1,509 行 = **2.57%**。

> 结论先行：`docs/INTEGRATION-PLAN.md` 对 L4 的"1–3K 行"估算**只有下界成立、上界无证据**。可验证的 L4 上限约 1.1K 行，其中 82% 是开发工具而不是产品死代码；剩余体积是可达的产品代码（多模型/多量化类型、默认关闭但可开启的实验 flag、NVRTC 内核字符串）。要把总缩减做到 ~7%，缺口必须由 L2（44 个测试二进制/骨架合并）与 L5/L6（kernels.h、launcher UI）承担。

---

## 2. 明细表

### 2.1 A1：未被任何构建目标引用的 tools/*.cpp（998 行）

证据命令（`engine/` 下执行；计数排除自身）：

```bash
for f in bench_q6k_dp4a dbg_i8b probe_i8big probe_i8blas probe_mma validate_topk_candidates; do
  echo "$f refs=$(git grep -l "$f" -- . ":!tools/$f.cpp" | wc -l)"
done
# 输出：bench_q6k_dp4a refs=3  dbg_i8b refs=1  probe_i8big refs=1
#       probe_i8blas refs=0  probe_mma refs=1  validate_topk_candidates refs=3
grep -n 'tools/' build.sh   # 无命中：SRC 与所有 build 目标均不含 tools/
```

| 路径 | 行数 | 证据 | 删除/归档后的验证 |
|---|---|---|---|
| tools/bench_q6k_dp4a.cpp | 309 | 被 tools/README.md:199 与 docs/reports/Q6K-DP4A-RESULTS.md:8 引用；无构建目标 | 归档到 tools/archive/ 并改上述 2 处引用；build 不受影响 |
| tools/dbg_i8b.cpp | 177 | tools/README.md:181、:197 引用 | 同上 |
| tools/probe_i8big.cpp | 61 | docs/reports/PRE-FILL-REPORT.md:67、:286 引用 | 同上 |
| tools/probe_i8blas.cpp | 70 | **全仓 0 引用**（含 docs / 脚本 / yml） | 可直接删除，无需改文档 |
| tools/probe_mma.cpp | 199 | docs/reports/PRE-FILL-REPORT.md:67 引用 | 归档 + 改文档 |
| tools/validate_topk_candidates.cpp | 182 | tools/README.md:20、docs/SERVE.md:341、docs/reports/SERVE-PREFILL-CACHE.md:265 引用；文件头写明构建命令 | 归档 + 改 3 处文档 |

⚠️ 这 6 个文件**不是"从未用过的死代码"**：tools/README.md:20 明确"构建命令见文件头"，它们是手工一次性的实验/验证工具，只是不进产品构建。删除会打断历史实验的可复现性，所以风险定"中"，建议整体归档（`tools/archive/`）而不是直接删。
⚠️ tools/q6k_dp4a_kernels.h 只被 bench_q6k_dp4a.cpp include（`git grep -n q6k_dp4a_kernels` 唯一命中就是该 cpp:45），归档工具时必须一起归档，否则留下孤儿头。

### 2.2 A2：零引用测试文件

| 路径 | 行数 | 证据 | 验证 |
|---|---|---|---|
| tests/test_t6_integration.cpp | 61 | `git grep -n test_t6_integration` **唯一命中是该文件第 1 行注释自身**；build.sh 无对应 target | `bash build.sh` 全量编译通过即可删 |

对照（**不可删**，见 §3）：
- tests/test_http.cpp（129 行）：不在 build.sh，但 `tools/verify_http.sh:17` 用 zig c++ 编译它；
- tests/test_q4km_kernels.cpp（372 行）：唯一引用是 CHANGELOG.md:36；只能 nvcc 手工构建（CONTRIBUTING.md:91 明确不新增 .cu/nvcc 依赖）→ **待验证**其保留形式（建议保留 + 文件头注明手工构建，不计入可删行数）；
- tests/test_norm_resolve.cpp（211 行）：工作区新增，build.sh:80 有 target。

### 2.3 B：不可达符号（13 个定义 / 79 行）

判据：该标识符在全仓 cpp/h/cu 中出现次数 == 1，且唯一出现即定义行（`git grep -w <name> -- '*.cpp' '*.h' '*.cu' | wc -l` 输出 1）。

| 路径:行号 | 行数 | 证据 / 说明 |
|---|---|---|
| src/cpu_matvec.cpp:374-382 `q4k_fma8` | 9 | static inline __m256（8 nibble 的 fma 展开），被 hsum 版实现取代后遗留 |
| src/launcher.cpp:98 `wnum_u` | 1 | 单行 wstring 数字格式化，无调用 |
| src/launcher.cpp:110 `fmt_gib2` | 1 | 无调用 |
| src/launcher.cpp:629 `fill_rect_bg` | 1 | 无调用 |
| src/launcher.cpp:631-635 `frame_rect` | 5 | 无调用 |
| src/launcher.cpp:668-683 `ellipsize` | 16 | 无调用 |
| src/launcher.cpp:685-691 `text_width` | 7 | 无调用 |
| src/launcher.cpp:1055-1063 `opt_double` | 9 | 旧 opt 解析 helper；现由 cfg 读取取代 |
| src/launcher.cpp:1075-1078 `opt_dirty` | 4 | 同上 |
| src/launcher.cpp:2106 `is_curated_key_pub` | 1 | 仅转发 `is_curated_key`，无调用 |
| src/launcher.cpp:2157-2169 `update_adv_visibility` | 13 | 旧"高级选项可见性"逻辑，无调用 |
| src/serve.cpp:146-151 `num_or` | 6 | JSON body 数字取值 helper，无调用 |
| src/serve.cpp:153-158 `int_or` | 6 | 同上 |

合计 **79 行**。补充负结论：
- `src/launcher.cpp:5085-5224 WinMain` 是 GUI 入口（build.sh:35 `build_gui src/launcher.cpp launcher.exe`），**不可删**；
- `src/` 下 `#if 0` 计数 0、`ENGINE_DEBUG` 计数 0 → "仅调试宏下代码"这一类为空；
- 多行定义扫描未发现其他"仅定义一次"的函数；未发现死静态表。

### 2.4 B2：头文件 inline 仅定义未调用（6 处，**待验证**）

| 路径:行 | 符号 | 出现次数 | 备注 |
|---|---|---|---|
| include/engine/config.h:151 | `mtp_on` | 1 | 可能是给调用方的便捷 inline |
| include/engine/dll_search.h:184 | `find_in_dirs` | 1 | |
| include/engine/q4km_kernels.h:325 | `full_src` | 1 | |
| include/engine/text_util.h:79 | `count_utf8_codepoints` | 1 | |
| include/engine/unicode_tables.h:2316 | `is_punct_or_symbol` | 1 | |
| include/engine/unicode_tables.h:2321 | `is_mark` | 1 | |

头文件属于公开 API 面（可能被仓库外的使用方 include），**不计入可删行数**；要删必须先确认无外部 consumer。

### 2.5 C：产品代码重复实现（8 组，合并收益约 150 行）

| 功能 | 位置 A | 位置 B | 差异摘要 |
|---|---|---|---|
| `append_utf8` | include/engine/text_util.h:94 | src/json_parse.cpp:161 / src/launcher.cpp:326 | 三份：`string&` 两份，`string*` 一份（launcher 用于拼接） |
| `exe_dir` | src/launcher.cpp:159（wstring） | src/model_scan.cpp:68（string） | 同一逻辑的宽/窄字符版本 |
| `lower_ascii` | src/http_server.cpp:157（按值传参） | src/model_scan.cpp:47（const&） | 仅签名不同 |
| `trim` | src/config.cpp:577（string） | src/launcher.cpp:112（wstring） | 宽/窄字符版本 |
| `trim_copy` | src/serve.cpp:2265 | src/tokenizer.cpp:340 | 同名同逻辑，两 TU 各一份 |
| `parse_ll` | src/launcher.cpp:126（wstring） | src/main.cpp:628（string） | 宽/窄字符版本 |
| `host_reserve_bytes` | src/launcher.cpp:1242 | src/main.cpp:686（声明 main.cpp:55） | 同一显存预留估算 |
| `detect_container` | src/runner.cpp:223（namespace runner） | src/serve.cpp:2346（namespace engine::serve，返回 runner::Container） | 两份完整实现，逻辑相同 |

合并收益约 150 行，但需要新增共享头并统一签名（wstring↔string），风险中；不是"死代码"，属"冗余实现"。
排除的误报：`activation_bytes` 只有 planner.cpp:275 一份定义（runner.cpp:497/522/539 是调用）；cublas/cuda 的 init/shutdown/set_stream 是两个后端各自实现；http_server 与 serve 各有一个 `send`，语义不同。

### 2.6 C2：测试 helper 重复（L2 素材，371 行）

44 个 tests/*.cpp，44 个独立 `int main`，0 个 `#define CHECK`（各测试自写断言）。同名 helper 在多文件重复定义（定义行跨度合计）：

| helper | 文件数 | 重复行数 | | helper | 文件数 | 重复行数 |
|---|---|---|---|---|---|---|
| `check` | 23 | 131 | | `write_file` | 3 | 11 |
| `rel_l2` | 10 | 76 | | `parse_ids` | 2 | 11 |
| `read_f32` | 6 | 42 | | `read_bytes` | 2 | 10 |
| `read_i32` | 4 | 30 | | `parses` | 2 | 8 |
| `fill_random` | 5 | 24 | | `timeit` | 2 | 8 |
| `fill_q4k` | 2 | 6 | | `read_file` | 2 | 6 |
| `run` | 2 | 8 | | **合计** | | **371** |

合并目标：`tests/test_util.h`。这是 L2 的输入数据，不是 L4 的删除项。

### 2.7 D：config / CLI 弃用路径（0，负结论）

| 检查项 | 结果 | 复现 |
|---|---|---|
| 注册但从未读取的配置键 | **0**（kDefs 142 键，读取点 144 处；确定性读取在 src/config.cpp:1233） | 见 §5 脚本 |
| engine.cfg.example 中出现但注册表没有的键 | 0 | 逐键比对 |
| docs/CONFIG.md 中"没有对应注册键"的 flag | `--n-cpu-moe`、`--n-gpu-layers` 仅作为 llama.cpp 类比出现在 CONFIG.md:104、:511，真实键是 `gpu_layers`；`--config/--help/--ids/--mode/--verbose` 是通用 CLI，不进注册表 | `git grep -n "n-cpu-moe\|n-gpu-layers" -- src include` → 0 命中 |
| 默认关闭但文档化的实验 flag | layer_graph / gemm / dp4a / half / half_t / arch_ext / kv_type=f32 共 7 个，均可由 CLI/config 打开 → 不是死路径 | CONFIG.md 对应条目 |

结论：**本类别没有可删项**。记录在此，避免下一轮重复挖掘。

### 2.8 E：未跟踪回滚快照（7,050 行，不计入 %）

| 路径 | 行数 | 说明 |
|---|---|---|
| include/engine/kernels.h.v1 | 2,833 | .gitignore:39-40 忽略 `*.v1`/`*.v2`；docs/reports/EDGE-KERNELS-REPORT.md:227 记录为内核实验回滚快照 |
| include/engine/kernels.h.v2 | 2,999 | 同上 |
| include/engine/runner.h.v1 | 403 | 同上 |
| include/engine/runner.h.v2 | 405 | 同上 |
| include/engine/runner.h.v3 | 410 | 同上 |

不进 git、不影响仓库体积；建议实验结束后直接删除（工作区清理）。

---

## 3. 不可删清单（看起来像死代码，实际不能删）

1. **include/engine/kernels.h（5,058 行 / 116 个 NVRTC 内核源码字符串）**——运行时编译的产品行为，不是普通字符串常量。
2. **src/launcher.cpp:5085-5224 `WinMain`**——GUI 入口，build.sh:35 的 `build_gui` 目标。
3. **tests/test_http.cpp**——不在 build.sh，但 tools/verify_http.sh:17 手工编译并运行。
4. **tests/test_q4km_kernels.cpp**——CHANGELOG.md:36 记录的 25/25 对拍测试；需 nvcc 手工构建。CONTRIBUTING.md:91 "不新增 .cu/nvcc 依赖"约束的是产品构建，不等于该测试可删。
5. **§2.4 的 6 个头文件 inline**——公开头文件的 API 面，可能被仓库外代码 include。
6. **tools/q6k_dp4a_kernels.h**——仅被 bench_q6k_dp4a.cpp include；归档工具时须同步归档，否则成为孤儿头。
7. **src/cpu_matvec.cpp 全量量化内核**——按 kernel_select/planner 的模型与量化类型选择路径引用，支持多模型；不是"当前模型用不到"就能删。
8. **tools/rust-probe/*.cpp（812 行）**——独立 build.sh 的性能对照项目，不在主构建里但仍是活代码。
9. **src/qwen35.cpp:22 `gd_smem_on`**——定义 + 调用都在（:588 调用），是"出现次数==2"的典型误报，不要按单次出现规则误删。
10. **src/config.cpp 的 142 个键**——全部有读取点（§2.7），没有"注册未用"的死键。

---

## 4. 量化与结论

| 口径 | 行数 | 占 58,780 行 |
|---|---|---|
| 低风险、证据完整可删（13 个死符号 + test_t6 + probe_i8blas） | 210 | **0.36%** |
| 加 5 个文档化工具（归档，需同步 6 处文档） | 1,138 | **1.94%** |
| 加 L2 测试 helper 去重 | 1,509 | **2.57%** |
| 工作区回滚快照（未跟踪，不计入） | 7,050 | — |

与 INTEGRATION-PLAN.md 的对照：
- L4 "死代码 1–3K 行"：**下界成立（≈1.1K），上界无证据**；且 82% 来自 tools/ 的开发工具，产品 src/ 只有 79 行不可达符号。
- L2 "测试骨架 1.5–2.5K 行"：本清单只坐实 371 行 helper 重复；剩余空间来自 44 个独立 main/二进制的合并（属 L2 实施范围，未在本任务量化）。
- 因此"总缩减约 -7%"不能靠 L4 单独达成；若坚持该目标，L4 实际只能贡献 ~2%，其余需 L2/L5/L6。

---

## 5. 复现命令汇总

```bash
cd engine

# 总量
git ls-files '*.cpp' '*.h' '*.cu' '*.c' '*.hpp' '*.cc' '*.cuh' | xargs wc -l | tail -1
# 58,780 total

# 构建图：19 个 SRC + 所有 build/build_gui 目标
grep -n '^SRC=\|^build \|^build_gui ' build.sh

# 死符号复核（每个应输出 1，即只有定义行）
for n in q4k_fma8 wnum_u fmt_gib2 fill_rect_bg frame_rect ellipsize text_width \
         opt_double opt_dirty is_curated_key_pub update_adv_visibility num_or int_or; do
  printf '%s %s\n' "$n" "$(git grep -w "$n" -- '*.cpp' '*.h' '*.cu' | wc -l)"
done

# 工具引用计数（排除自身）
for f in bench_q6k_dp4a dbg_i8b probe_i8big probe_i8blas probe_mma validate_topk_candidates; do
  echo "$f $(git grep -l "$f" -- . ":!tools/$f.cpp" | wc -l)"
done

# 测试引用
git grep -n test_t6_integration

# config 死键（注册表键 vs 读取键）
grep -oE '\{"[a-z0-9_.]+"' src/config.cpp | sed 's/{"//' | sort -u > /tmp/def_keys
grep -ohE 'get_(bool|int|string|double)\("[^"]+"' src/*.cpp | sed -E 's/.*\("//' | sort -u > /tmp/read_keys
comm -23 /tmp/def_keys /tmp/read_keys   # 应为空
```

删除后的验证矩阵：

| 删除内容 | 编译 | 测试 |
|---|---|---|
| 任意 src/ 死符号 | `bash build.sh`（全量 19 SRC + 全部 target） | `bash tools/verify.sh`；serve 相关加 `tools/verify_serve.sh`，tokenizer 加 `tools/verify_tokenizer.sh` |
| tests/test_t6_integration.cpp | `bash build.sh` | 无对应 target，编译通过即证明无引用 |
| tools 归档 | 无影响（不在构建图） | `grep -rn "tools/<name>" docs tools/README.md` 确认引用已清理 |
| 重复实现合并 | `bash build.sh` | `tools/verify.sh` + `tools/verify_http.sh`（http_server 改动时） |
| 头文件 inline（仅确认后） | `bash build.sh` | 需先证明无外部 consumer，否则不动 |
