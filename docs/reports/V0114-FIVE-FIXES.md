# v0.1.14 五项缺陷修复报告

日期：2026-12-18　｜　基线提交：`02e3f84`　｜　仓库：local-llm-cuda（`engine/`）

环境：Windows 11 (10.0.26300) x64；Python 3.12.10 (`D:\p0\py312\python.exe`)；ziglang C++17
工具链；GPU RTX 3060 12 GiB，驱动 621.47；真机模型 `qwen2.5-0.5b-instruct-q4_k_m.gguf`（ctx 1024）。

## 0. 结论一览

| 项 | 修复内容 | 验证结果 |
|---|---|---|
| 1 WebUI 文件与发行包一致性 | 提交官方 `webui/index.html`；新增纯逻辑选择器 + 无告警回落；归档前后强制校验 UI 文件 | `test_webui_select` 51 checks；`--webui ours/llama` 真机冒烟；`webui_e2e` 27 PASS；归档缺失检查 exit 2/3 |
| 2 Windows CUDA 依赖检测 | 新增 `engine cuda-check [--json]`；预检查与加载器共用候选序；缺/坏/错位给出 DLL 名 + Win32 错误码 + 安装建议 | `test_cuda_precheck` 81 checks；本机 live 全 ok；伪造 DLL 与缺失两套负向探针 exit 1 |
| 3 Thinking 状态恢复 | `thinkOpen` 持久化 + `thinkTouched` 手动选择；消息 ID 稳定/去重；去掉按下标回放的错位逻辑 | headless Edge `webui_state_race_check` 49/49（含 Task 3 的 reload/切换/编辑/删除/流式折叠） |
| 4 HTTP 请求取消竞态 | `requestSeq` + `activeRequest` 唯一请求 ID 生命周期；旧请求的 `finally` 不再清掉新请求的状态 | 同上 49/49（Task 4 的 stop+立刻重发、取消只作用于当前请求、错误后恢复等） |
| 5 测试与交付 | `build.sh` 接线新源文件与新测试；README/docs 更新；本报告 | 全量 `bash build.sh` exit 0；上述测试 + `webui_e2e` 全绿 |

## 1. WebUI 文件与发行包一致性

### 问题
- 仓库只有 `webui/app.html`，没有 `webui/index.html`；`--webui llama` 只能 WARN 后回落 builtin，
  和文档/参数描述不符；`tools/fetch_webui.py` 单独下载到被 `.gitignore` 忽略的 `build/webui`，
  干净检出/发行包中并不存在该文件。
- `tools/make_source_archive.py` 不校验 UI 文件，打出的源码包可能缺少 `webui/` 内容。

### 修复
- **提交官方 UI**：`webui/index.html`（llama.cpp 官方单文件 UI，tag b6000，4,413,949 字节，MIT；
  许可证 `webui/LICENSE.llama.cpp.txt` 原本已在库内）。`THIRD-PARTY.md`、`docs/WEBUI.md`、
  `webui/README-APP.md`、`README.md` 同步说明来源与用法。
- **新模块** `include/engine/webui_select.h` + `src/webui_select.cpp`：
  `select_ui(mode, override_file, search_dirs)` 纯文件逻辑、无 GPU/模型依赖；
  模式 `ours`（默认，`app.html`）/ `llama`（`index.html`）/ `builtin`（内置最小页，不碰文件系统），
  未知模式报错；`ENGINE_WEBUI_FILE` 仅对 ours/llama 生效。
  选中文件缺失、不可读或为空 → **启动错误（模型加载前 return 1）**，不再静默回落到内置页，
  避免“指定了 UI 却给另一个页面”。
- `src/serve.cpp`：删除旧的 `WebuiSelection`/只 WARN 回落逻辑，启动一开始调用 `init_webui()`，
  失败打印 `[serve] ERROR: ...` 并退出；成功保留 `[serve] webui : <label> [<file>, N bytes]` 日志。
- `src/config.cpp` `serve_webui` 描述、`src/main.cpp` usage 更新为“文件缺失即报错”。
- `tools/make_source_archive.py`：`REQUIRED_UI_FILES = [webui/app.html, webui/index.html,
  webui/LICENSE.llama.cpp.txt, webui/README-APP.md]`；打包前文件缺失/为空 → exit 2；
  生成 zip 后再用 zipfile 核对四件套确实在内，否则 exit 3。
- `tools/fetch_webui.py` 保持原样（下载到 `build/webui` 仍可用作刷新手段，文档已如实标注）。

### 验证
- 单测 `build\test_webui_select.exe` → **PASS (51 checks, 0 failures)**（每模式命中/缺失/空文件/不可读/
  override 优先级/未知模式/目录序；合成文件 + 临时目录，不依赖真模型）。
- 真机冒烟（`qwen2.5-0.5b-instruct-q4_k_m`, ctx 1024, `--no-interactive`）：
  `--webui ours` health OK、`/` 返回 app.html（63,036 字节）；
  `--webui llama` health OK、`/` 返回官方 index.html（4,413,949 字节）。
  （两次冒烟引擎分别监听 7045 / 7046，日志里 `[serve] webui` 行显示所选文件与字节数。）
  日志 `build/logs/serve_smoke_ours.log`、`build/logs/serve_smoke_llama.log`。
- `tools/webui_e2e.py`（headless Edge 真模型）→ **27 PASS / 0 FAIL，`[e2e] ALL GREEN`**，
  报告 `build/webui_e2e_v0114/e2e_report.json`，日志 `build/logs/webui_e2e_v0114.log`。
  期间顺手修正测试脚本自身两个问题：`--url` 与 `--port` 不一致时不能注错端口（本次以
  `--url http://127.0.0.1:7051` 运行），以及导出 Markdown 的下载目录必须传绝对路径
  （`out_dir = Path(args.out_dir).resolve()`；相对 `downloadPath` 在 CDP 中不生效，与页面无关）。

## 2. Windows CUDA 依赖检测

### 问题
旧行为是 `LoadLibraryA("nvrtc64_120_0.dll")` / `cublas64_12.dll` 失败才抛一句 “not found”：
不告知缺哪个文件、错误码、版本/位数不匹配还是导出符号缺失；32 位或错版本 DLL 可能先被载入、
稍后在 `GetProcAddress` 才失败；NVRTC 的 `nvrtc-builtins64_*.dll` 与 `cublasLt64_12.dll` 这类
伴随依赖也没有提示。

### 修复
- 新模块 `include/engine/cuda_precheck.h` + `src/cuda_precheck.cpp`（约 1000 行）：
  - 纯 PE 解析（`parse_pe_bytes` / `read_pe_file`：Machine=AMD64、PE32+ 魔数、导出表、导入表、
    版本资源文本 `parse_version_text`）；**不调用 cuInit、不分配显存、不执行被检 DLL 的代码**。
  - 组件：`driver`(nvcuda.dll，要求驱动版本 ≥ 527.41 / CUDA driver API ≥ 12.0)、
    `nvrtc`(nvrtc64_120_0.dll，CUDA 12 ABI + 引擎绑定的全部导出符号)、
    `nvrtc_builtins`(同目录 `nvrtc-builtins64_<maj><min>.dll` 且与 nvrtc 版本一致)、
    `cublas`(cublas64_12.dll，12 ABI + 导出符号)、`cublas_lt`(cublasLt64_12.dll，导入表要求)、
    `cudart`（可选，缺了只记 optional-missing）。
  - 状态 `ok | missing | incompatible | optional-missing`；缺失带 Win32 错误码
    （126 ERROR_MOD_NOT_FOUND、193 ERROR_BAD_EXE_FORMAT、127 ERROR_PROC_NOT_FOUND）与
    对每类问题的安装建议（pip 轮子 / CUDA Toolkit / 路径参数）。未知错误也有名称。
  - 候选序列 `nvrtc_candidates()` / `cublas_candidate_dirs()` / `cudart_candidates()` 移到本模块，
    `src/cuda.cpp` / `src/cublas.cpp` 改为共用同一份（config → exe 目录 → CUDA_PATH → pip 轮子），
    检查与加载不再漂移。
- 新 CLI：`engine cuda-check [--json]`（无需模型），文本报告 + JSON
  `{ok, platform, cuda_abi, components:[{id, category, dll, required, status, error, error_name,
  error_text, path, version, detail, suggestion}]}`；全部必需组件 ok → exit 0，否则 exit 1。
- `cuda::init()` / `cublas::init()` 先调用同一 `check()`，失败抛出 `fatal_message(report)`
  （逐项列明不可用组件、错误码、建议）；加载时只载入检查通过的路径，并用
  `LoadLibraryExW` + `LOAD_WITH_ALTERED_SEARCH_PATH`（路径转宽字符，兼容非 ASCII 目录）。
  CLI 顶层错误仍按原约定 `error: ...` 输出，main 返回 3。
- 文档：README “Windows CUDA 依赖检查” 小节；`docs/SERVE.md`、`CHANGELOG.md` 更新。

### 验证（日志在 `build/logs/`）
- `build\test_cuda_precheck.exe` → **81 checks, 0 failures**：合成 PE 镜像覆盖
  位数错误、缺导出、错版本文本、版本解析、驱动版本阈值、组件状态/JSON 字段、
  建议文案非空等（不依赖真实 NVIDIA DLL）。
- 本机 live：`build\engine.exe cuda-check` → 6 组件全 ok（driver 621.47 / API 13.5；
  nvrtc 12.9.86 + builtins 12.9.86；cublas 12.9.2 + cublasLt 12.9.2；cudart 12.9.79 可选），
  `RESULT: OK`，exit 0。`build\logs\cuda-check-live.txt`。
- 负向探针（清理 `LOCALAPPDATA/APPDATA/USERPROFILE`、`CUDA_PATH/CUDA_HOME` 与 PATH，
  以免回落命中真实 pip 轮子后变绿）：
  - `build/cuda_neg_probe`（notepad.exe 改名的 nvrtc64_120_0.dll / cublas64_12.dll，
    `DSH_NVRTC_PATH` + `DSH_CUBLAS_DIR` 指向它）→ exit 1：
    NVRTC / cuBLAS `incompatible`，builtins / cublasLt `missing`，cudart `optional-missing`，
    `RESULT: FAILED - unusable required component(s): nvrtc, nvrtc_builtins, cublas, cublas_lt`；
    日志 `build\logs\cuda-check-negative-fake.txt`。
  - `build/cuda_neg_probe_missing`（同名但为空目录）→ exit 1：四个必需组件全 `missing`；
    日志 `build\logs\cuda-check-negative-missing.txt`。
  - 通过加载路径触发的友好报错（先前探针）：`error: CUDA dependency pre-check failed: ...`
    进程退出码 3，文本中带组件名、Win32 错误码与建议；未因坏 DLL 触发崩溃。

## 3. Thinking 状态恢复与稳定消息 ID 关联

### 问题
- `normalizeSession()` 读回 localStorage 时丢弃 `thinkOpen`：刷新/切会话后打开的思考块被重置。
- `renderMessages()` 用 “details 序号 == assistant 序号” 回放 `open`：没有 reasoning 的助手
  或被过滤的消息会让下标错位，打开错误的思考块（甚至打开别人的）。
- 流式新推理不断到达时无法保持用户的手动折叠/展开选择；且 `streaming/thinkOpen` 存进状态后
  刷新会留下半开消息。

### 修复（`webui/app.html`）
- `normalizeSession()`：保留 `thinkOpen: !!m.thinkOpen`、`thinkTouched: !!m.thinkTouched`；
  用 `seen` Set 确保消息 ID 唯一，缺失或重复 ID 重新生成（`uid()`），
  旧存储没有 ID 的会话也能稳定关联。
- 渲染只按 `article[data-message-id]` 找消息（点击/复制/切换都已用 ID），**删除**按下标
  回放 open 的循环；打开状态由 `thinkHtml(m)` 的 `thinkOpen` 决定。
- `generate()`：新助手带 `thinkTouched:false`；收到 `reasoning_content` 时
  `if (!a.thinkTouched) a.thinkOpen = true`（自动展开只在用户没动过时生效），
  `<think>` 标签流同理。
- 用户手动 toggle：`m.thinkOpen = d.open; m.thinkTouched = true; persist();`。
- 停止/完成/错误后的状态清理统一走 `done()`（见第 4 节），
  刷新后流式中的消息不再保持 `streaming:true`。

### 验证
`python tools\webui_state_race_check.py` → **49 PASS / 0 FAIL，ALL PASS**
（headless Edge + 本地 mock 引擎 + `webui/app.html` 真页面；日志
`build\logs\webui_state_race_check.log`）。Task 3 覆盖：
带 reasoning 的 `a1`（存 `thinkOpen:true`）、无 reasoning 的 `a2`（不得有 .think）、
折叠的 `a3`；reload 后仅 `a1` 打开；会话 A↔B 切换各自恢复；toggle `a3` 只写它自己的
`thinkOpen`；reload 保持；编辑重发截断后的消息/思考块，存活 `a1` 仍开；
新助手拿到新 ID 且沿用新状态；流式自动展开，手动折叠后在更多 reasoning 到达时保持折叠；
stop 后 `streaming:false`、状态持久化；reload 后仍折叠；删除会话不影响幸存会话状态。
另 `webui_e2e` 的 fixture 部分（thinking block rendered / expands）在真模型回归中一并通过。

## 4. HTTP 请求取消竞态（唯一请求 ID 生命周期）

### 问题
`busy` 与 `controller` 是全局单例：`stopGen()` 先 `abort()` 旧请求并 `controller=null`，
若用户立刻发送新请求，新请求的 busy/controller 会被旧请求随后执行的 `finally{ done() }`
清掉 → 新回答还在流式但 UI 已显示可发送、Stop 按钮消失，旧请求的收尾还可能污染新状态。

### 修复（`webui/app.html`）
- 全局 `busy, requestSeq, activeRequest` 取代裸 `controller`；`generate()` 每次
  `const rid = ++requestSeq; const ctrl = new AbortController(); activeRequest = {id: rid,
  sessionId: s.id, controller: ctrl}; const isCurrent = () => activeRequest && activeRequest.id === rid;`。
- `done()` 总是写该消息自己的 `a.streaming=false`，**只有 `isCurrent()` 时才** 清
  `busy=false; activeRequest=null;` 并更新输入区/停止按钮 —— 旧请求的 `finally` 不会覆盖新请求状态。
- `stopGen()` 只中止 `activeRequest.controller` 并把 `activeRequest=null`；
  后续 `finally` 因 `isCurrent()==false` 不再动新请求。
- 流解析只往自己捕获的 `a` 写；请求带 `ctrl.signal`，abort 走 `AbortError` → `a.stopped=true`，
  错误走 `a.error` + 系统错误消息（含 HTTP 状态与服务器 detail）并恢复空闲可发送。

### 验证（同一脚本的 Task 4，15 项 PASS）
- 慢请求流式中，同一 JS turn 内先点 Stop 再发新请求：旧 `finally` 执行后
  `sendText=="生成中"`、`stopHidden==false`、光标可见、assistant 数为 2；
  新请求随后正常完成（“中速回答完成。”），旧助手 `stopped:true`、新助手完成。
- mock 只收到 `slow` + `mid` 两个新请求；Stop 后 0.6s 内容不再增长；
  此前完成的回答未被触碰。
- 再次发慢请求并点 Stop：取消的是当前请求，`stopped:true`、无光标、UI 回到“发送”；
  server 端观察到至少一次客户端 abort。
- HTTP 500：系统错误消息文本为 `请求没有完成 HTTP 500：模拟 500 故障`（带重试）；UI 空闲；
  错误后的新请求 SSE 正常（100 tok/s、16 tokens）。
- 竞态后 Stop 只取消新的活动请求；之后 UI 仍可正常完成新回答（“快速回答完成。”）。

## 5. 测试与交付

- `build.sh`：SRC 增加 `src/cuda_precheck.cpp`、`src/webui_select.cpp`，链接加 `-lversion`；
  新增 `test_webui_select`、`test_cuda_precheck` 编译目标；两个 Python 测试不进 build.sh
  （需 Edge + `websocket-client`，顶部有说明）。
- 全量 `bash build.sh` → exit 0（`build/logs/full_build.log`）。
- 测试结果汇总：
  | 测试 | 结果 |
  |---|---|
  | `build\test_webui_select.exe` | PASS (51 checks, 0 failures) |
  | `build\test_cuda_precheck.exe` | 81 checks, 0 failures |
  | `python tools\webui_state_race_check.py` | 49 PASS / 0 FAIL，ALL PASS |
  | `python tools\webui_e2e.py --url … --out-dir …`（真 0.5B） | 27 PASS / 0 FAIL，ALL GREEN |
  | `engine cuda-check` / `--json` | exit 0，六组件 ok |
  | `serve --webui ours` / `--webui llama`（真机） | 健康检查 OK，页面分别为 app.html / index.html |
  | 负向探针 fake / missing | exit 1（状态 incompatible/missing 与错误码、建议正确） |
- 文档：`CHANGELOG.md` 未发布段、`README.md`、`docs/WEBUI.md`、`docs/SERVE.md`、
  `webui/README-APP.md`、`THIRD-PARTY.md`、`tools/README.md`、`docs/reports/INDEX.md`
  均已同步。

### 已知边界 / 未纳入
- 预检查只认 Windows x64 + CUDA 12 ABI（与引擎现有加载器一致）；Linux/macOS 路径未改，
  非 Windows 下 `cuda_precheck` 不参与构建逻辑（原有平台分支未动）。
- 版本判定依赖 DLL 版本资源文本与导出表；没有真实 NVIDIA 的“错版本 DLL”可做 live 负向测试，
  该分支由合成 PE 单测 + 改名 notepad.exe 探针覆盖。
- `webui/index.html` 4.4 MB 进入仓库（任务要求发行包/仓库自带该文件）；这是预期体积增长。
- `docs/images/webui-{dark,light}.png` 被 e2e 重写但属于截图产物，未纳入本次提交；
  早前遗留的 `tools/retire_legacy_kv.py` 亦未提交。
- 本仓库没有 CUDA-free CPU 推理模式：`cuda-check` 的提示也如实说明 CPU 专家卸载仍需要
  NVIDIA 驱动本身。
