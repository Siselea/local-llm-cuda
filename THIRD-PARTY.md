# Third-party notices / 第三方声明

The source repository contains original source code and documentation written
for this project, plus the unmodified upstream llama.cpp web UI bundle (MIT)
at `webui/index.html` with its license at `webui/LICENSE.llama.cpp.txt`
(noted in §1). It does **not** commit model weights or CUDA redistribution
binaries.

本仓库源码树包含本项目自研源码与文档，以及**原样保留的 llama.cpp 官方 webui
单文件前端（MIT）**`webui/index.html` 与其许可证 `webui/LICENSE.llama.cpp.txt`
（见 §1）。**不提交模型权重、CUDA 二进制分发**。

## 1. llama.cpp official web UI

- Project: **llama.cpp** (`ggml-org/llama.cpp`), MIT License.
- Component used: `tools/server/public/index.html.gz` from tag **b6000**
  (upstream commit `4762ad7316`, 2025-07-27).
- Our usage: `engine serve --webui llama` serves this single-file chat UI at `/`.
  The unmodified bundle is committed to this source repository at
  `webui/index.html` (4,413,949 bytes after gunzip; the only local edit is the
  documented `/webui/pyodide.js` URL rewrite made by `tools/fetch_webui.py`),
  together with `webui/LICENSE.llama.cpp.txt`. It is included in the source
  archive and in the release zip. `python tools/fetch_webui.py` (or
  `bash tools/fetch_webui.sh`) can re-download it into `build/webui/`
  (git-ignored) for updates.
- Upstream project: <https://github.com/ggml-org/llama.cpp>
- Upstream license: <https://github.com/ggml-org/llama.cpp/blob/master/LICENSE>

## 2. NVIDIA runtime libraries (not redistributed)

- The build loads **NVRTC** (NVIDIA Runtime Compilation) and **cuBLAS/cuBLASLt**
  from the CUDA runtime installed by the NVIDIA driver / CUDA Python wheels.
  No NVIDIA binaries are vendored in this repository.
- Your use of those libraries is governed by the NVIDIA CUDA Toolkit / driver
  license you obtained them under.

## 3. Build toolchain

- **ziglang** (`python -m ziglang c++`) is used as a portable C++17 compiler
  without requiring Visual Studio / administrator rights. Zig is MIT-licensed.
- Python is used only for build/verification scripts.

## 4. Model weights and model licenses

- **No model weights are included.** The engine is a model runtime: users bring
  their own GGUF files (or safetensors directories) and must comply with the
  license of each model they download.
- Mentioned test models (Qwen / Qwen3.5 / Qwen3.6, DeepSeek-Coder-V2, Gemma,
  gpt-oss, etc.) are property of their respective authors and are covered by
  their own licenses; this repository's MIT license does **not** apply to them.

## 5. Other open-source mentions

- The launcher uses standard Win32 APIs only (`user32`, `gdi32`, `dwmapi`,
  `uxtheme`, `winhttp`, `iphlpapi` loaded dynamically). No third-party GUI
  toolkit is bundled.
- JSON/tokenizer/GGUF parsing code in this repository is original code.

---

本项目以 **MIT License** 发布（见 `LICENSE`），版权行 `Copyright (c) 2026 Siselea`。
本声明不构成任何商业用途限制或授权扩张；请遵守上述第三方组件的各自许可证。
