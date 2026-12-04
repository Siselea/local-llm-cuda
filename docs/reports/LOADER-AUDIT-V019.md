# 外部审计 v0.1.9 · 加载组（safetensors + GGUF + st.cpp）

> 执行：prefill-fast｜日期：2026-12-04｜范围：`src/st.cpp`、`src/gguf.cpp`、`src/ir.cpp`、`include/engine/ir.h`、`tests/test_loader_bounds.cpp`
> 结论：lead 分派的 6 条**全部成立（REAL）并已修复**，每条都有合成样本或代码级证据；同时澄清审查报告中一条过时说法（>256 专家）。

## 0. 汇总

| # | 判定 | 修复 | 证据/测试 |
|---|---|---|---|
| 2 | **REAL（高）** 多分片 safetensors 被误判重叠 | `TensorDesc::file` 记录来源分片；`ir::validate` 按文件分组做重叠检查；`st::read_file` 增加**同文件内**重叠检查 | 合成双分片模型：修复前 `engine info` 报 `tensor overlap: lm_head.weight > model.embed_tokens.weight`；修复后无 overlap 且 `st::load_dir` 两个张量都载入；同文件真重叠仍被拒 |
| 4 | **REAL（中）** 分片路径可逃逸模型目录 | 拒绝绝对路径；`weakly_canonical` 规范化后**逐路径分量**校验包含关系（Windows 大小写不敏感，不做字符串前缀比较） | `../outside`、绝对路径、`sub/../../outside` 全部拒绝；合法 `sub/ok.safetensors` 接受 |
| 3 | **REAL（高）** GGUF 字符串数组长度触发巨大分配 | 捕获的 tokenizer 字符串数组在 `reserve()` **之前**用"剩余文件字节数/8 + 实际上限（tokens 4M、merges 8M）"双重校验；数值数组 payload 也改为按**剩余**字节校验 | 小文件声明 1e8 字符串：修复前进入 `reserve(1e8)`（vector<string> ≈3.2 GB）后才在 EOF 抛错；修复后立即报 `exceeds the allowed limit (N: remaining file bytes / tokenizer cap)`，**峰值工作集增长 < 256 MB**（测试内用 `K32GetProcessMemoryInfo` 断言）；真实 9B tokenizer self-test 通过 |
| 6 | **REAL（低，防御）** `Tensor::n_elements()` 乘法溢出 | 改用 `checked_mul` | 形状 `2^32 x 2^32` 触发异常；正常 `2x3=6` 通过 |
| 7 | **REAL（低，构建）** `st.cpp` 用 `std::sort` 但缺 `<algorithm>` | 加 `#include <algorithm>` | 代码级：使用点 `std::sort`（同文件两处）与 include 列表对照；本机 zig/libc++ 因传递包含无法复现 GCC 报错，审查者的 GCC `'sort' is not a member of 'std'` 即该缺陷 |
| 8 | **REAL（低）** 错误信息称支持 FP8 但实际拒绝 | AWQ/GPTQ 错误改为 `use BF16/F16 safetensors`；HF 构建时对 `F8_*` 张量给出**明确**的 `FP8 ... not implemented; convert to BF16 or F16` | `/workspace` 下合成 F8_E4M3 模型；AWQ 模型消息不再含 FP8 |

**⚠ 审查报告澄清（不用处理，但值得记录）**：报告称"超过 256 个专家不受支持"是**过时的**。当前代码 `src/ir.cpp:636` 只拒绝 `n_expert > 4096`（"beyond the supported expert-table size"），v0.1.10 的 >256 专家支持（host 路由回退 `335dd4a` + device router 动态 smem 到 4096）已使 4096 以内专家可用；审查者测的应该是 v0.1.9 之前的二进制。

## 1. 逐条详情

### #2 多分片 safetensors 误判重叠（REAL，高）

**根因**：`st::Tensor.begin/end` 是**相对自己分片**的 data_offsets；`st::load_dir` 把各分片张量合并进一个 map；`ir::validate`（v0.1.9 前）把所有张量按 `file_offset`（= `t.data_start + t.begin`）**不分文件**排序查重叠。多分片模型每个分片的 data section 都从相近的绝对位置开始（8 + 该分片 header 长度），于是不同分片的张量被当成同区间的重叠。

**复现**（合成双分片，`build/audit_v19_demo/multi`）：修复前
```
VALIDATION : FAIL (4 errors)
  - ... layout errors (minimal fixture) ...
  - tensor overlap: lm_head.weight > model.embed_tokens.weight
```
（与审查者报告的 `errors=9 tensors=12` 现象一致。）

**修复**：
- `include/engine/ir.h`：`TensorDesc` 增加 `file`（safetensors 分片文件名；GGUF 为空，因为所有 offset 都在单一模型文件内）。
- `src/ir.cpp`：`build_ir_from_hf` 填 `d.file = t.file`；`validate` 用 `map<string, spans>` 按文件分组，组内排序查重叠；文件大小检查只对 GGUF（`file.empty()`）用 `m.file_size`——safetensors 每个分片已由 `st::read_file` 做边界校验。
- `src/st.cpp::read_file`：**同文件内**重叠检查（审查者 #1 建议）。这是准确的检查层级，因为 IR 层拿不到分片大小/偏移语义以外的信息。

**验收**：`test_multishard_overlap`：合法双分片模型 `st::load_dir` 载入 2 张量、`ir::validate` 无 `tensor overlap`；同文件重叠（`a[0,8)` 与 `b[4,8)`）仍被 `st::read_file` 拒绝。

### #4 分片路径逃逸模型目录（REAL，中）

**根因**：`load_dir` 直接 `(fs::path(dir) / shard.str)`，没有 containment 检查；恶意 `model.safetensors.index.json` 可写 `../another-model/x.safetensors` 或绝对路径。

**修复**（`src/st.cpp`）：
1. 拒绝绝对路径 / 带 root name/directory 的路径（`must be relative to the model directory`）；
2. `weakly_canonical` 规范化模型目录与候选路径；
3. **逐路径分量**比较包含关系（`path_within`，Windows 下分量大小写不敏感）。按 lead 要求不做字符串前缀比较——`path_within` 逐分量比较也能正确处理 `models-evil` vs `models` 的差异。

**验收**（`test_shard_path_escape`）：`../v019_outside/outside.safetensors` → `escapes`；`C:/Windows/win.ini`（Windows）→ `must be relative`；`sub/../../v019_outside/...` → `escapes`；`sub/ok.safetensors` → 正常载入。

### #3 GGUF 字符串数组长度 DoS（REAL，高）

**根因**：`read_array` 中 `array_len` 只有常量上限 1e8；捕获路径（tokenizer 的 `capture_keys`）在**确认文件里有这些字符串之前**就 `v.strs.reserve(array_len)`。`vector<std::string>` 每元素 ~32 B ⇒ 1e8 声明 ≈ 3.2 GB 分配；数值数组此前已按"文件大小"校验，但字符串没有。

**修复**（`src/gguf.cpp`）：
- `read_value`/`read_array` 增加 `max_strings` 参数；`read()` 按 key 给出上限：`tokenizer.ggml.tokens` → **4M**，其余捕获键（当前只有 `merges`）→ **8M**（常量 `kMaxCapturedTokens` / `kMaxCapturedStrings`，注释说明真实 tokenizer 远小于此，可按需调整）。
- 字符串数组捕获前：`limit = min(剩余文件字节 / 8, max_strings)`（每个字符串至少 8 B 长度前缀），`array_len > limit` 即抛错，**不 reserve**。
- 数值数组 payload 校验从"文件总大小"改为**剩余**字节（`r.size() - r.tell()`），并保留原有 `1e8` 常量上限作为第一道闸。

**验收**（`test_gguf_string_array_dos`）：
- 小文件声明 `tokenizer.ggml.tokens` 长度 1e8 → 报 `string array length 100000000 exceeds the allowed limit (...)`；`K32GetProcessMemoryInfo` 测得的峰值工作集增长 **< 256 MB**（修复前 reserve 就 >3 GB）；
- 声明 4M+1 个 tokens → 被 4M 上限拒绝（消息中 limit=4194304）；
- 声明 1e8 个 UINT64 数值数组 → 被"剩余文件字节"拒绝；
- **真实模型**：`test_tokenizer.exe <9B GGUF>` self-test PASSED（说明 4M/8M 上限不会误杀真实 tokenizer）。

### #6 `Tensor::n_elements()` 溢出（REAL，低，防御）

`src/st.cpp`：`for (auto d : shape) n *= d;` → 改为 `n = checked_mul(n, d, "shape")`（`read_file` 主路径已有检查，这是防御性修复，避免其他调用点用恶意 shape 构造 `Tensor` 时回绕）。验收：`2^32 x 2^32` 抛异常，`2x3` 正常。

### #7 `st.cpp` 缺 `<algorithm>`（REAL，低，构建）

`std::sort` 在 `st.cpp` 有两处使用（`load_dir` 的目录列表排序、`read_file` 的重叠检查），但 include 列表只有 `<cmath>/<cstring>/<filesystem>/<fstream>/<limits>/<stdexcept>`。MSVC/libc++ 通过其他头文件传递包含侥幸编译，GCC 会报 `'sort' is not a member of 'std'`（审查者实测）。已加 `#include <algorithm>`；本机 zig/libc++ 无法复现该失败（同样靠传递包含），因此证据为代码级（使用点 vs include 列表 + 审查者 GCC 输出）。

### #8 错误信息提到 FP8 但实际不支持（REAL，低）

`src/ir.cpp`：
- AWQ/GPTQ 分支的错误文案由 `use BF16/F16/FP8 safetensors` 改为 `use BF16/F16 safetensors`；
- `build_ir_from_hf` 对 `F8_E4M3/F8_E5M2` 张量给出明确错误：`FP8 (F8_E4M3) safetensors are not implemented in this build; convert the model to BF16 or F16`（而不是等到 runner 深处才失败）。

验收（`test_fp8_message`）：F8_E4M3 模型抛出的消息含 `FP8` + `not implemented`；AWQ 模型消息含 `AWQ/GPTQ` 且**不含** `FP8`。

## 2. 验证

| 项 | 结果 |
|---|---|
| `bash build.sh`（全目标） | ✅ 通过 |
| `test_loader_bounds.exe` | ✅ **44 checks PASS**（原 28 + 本次 16 项：多分片/路径逃逸/字符串数组 DoS/峰值内存/n_elements/FP8） |
| 真实模型回归 | ✅ 4 个发布模型 `engine info` 全部 `VALIDATION : PASS` |
| tokenizer 捕获路径 | ✅ `test_tokenizer.exe` 9B GGUF `TOKENIZER SELF-TEST PASSED` |
| Python 单测 | ✅ 21 tests OK |
| 修复前证据 | #2：`tensor overlap: lm_head.weight > model.embed_tokens.weight`（合成双分片）；#3：小文件 1e8 字符串触发 `reserve(1e8)` 后 EOF（修复前路径）；#4：无 containment 时的路径直接拼接（代码级）；#7：审查者 GCC 报错（代码级） |
| 私有路径扫描（CI 同款 8 pattern） | ✅ 本组文件 `GIT_GREP_FAIL=0` |

## 3. 残余 / 说明

- 字符串数组上限（tokens 4M / merges 8M）是**编译期常量**（`src/gguf.cpp` 顶部 `kMaxCapturedTokens`/`kMaxCapturedStrings`），如需支持超大词表可改常量；真实模型（含 9B/35B）远低于上限。
- HF（safetensors）的逐分片文件大小校验在 `st::read_file` 完成（每个分片 `data_start + end <= fsize`），IR 层只做同文件内 span 排序，这是有意的分层：IR 不持有各分片大小。
- GGUF 的 `TensorDesc::file` 为空（单文件偏移语义），重叠/文件大小检查保持原有行为。
- 审查报告"超过 256 个专家不受支持"已过时：当前 `src/ir.cpp:636` 上限为 4096，且 >256 专家支持已在 v0.1.10 落地（host 路由回退 `335dd4a`；device router 动态 smem 到 4096 在分支 `feat/large-experts-device`）。

## 4. 变更文件

```
src/st.cpp                     #2 同文件重叠检查 / #4 路径 containment / #6 checked_mul / #7 <algorithm>
src/gguf.cpp                   #3 捕获字符串数组的剩余字节+上限校验；数值数组剩余字节校验
src/ir.cpp                     #2 按文件分组重叠检查 + TensorDesc.file / #8 FP8 消息与显式拒绝
include/engine/ir.h            #2 TensorDesc::file
tests/test_loader_bounds.cpp   # 16 个新断言（多分片、路径逃逸、字符串数组 DoS+峰值内存、n_elements、FP8）
docs/reports/LOADER-AUDIT-V019.md (本文)
```
