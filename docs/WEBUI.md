# 本地对话网页（Web UI）

`engine serve` 现在默认在 `http://127.0.0.1:<port>/` 提供**自研的中文优先聊天界面**
`webui/app.html`：单文件、零依赖、完全离线（HTML + CSS + JS 内联，不使用 CDN、构建工具或
第三方字体）。它直接对接本引擎的 `/props`、`/health` 和 `/v1/chat/completions`（SSE）。

![亮色界面](images/webui-light.png)

![暗色界面](images/webui-dark.png)

## 启动

```bash
# 默认就是自研 UI（ours）
./build/engine.exe serve model.gguf --port 7030 --ctx 4096

# 或使用启动器
./build/launcher.exe
```

打开 <http://127.0.0.1:7030/>。

### 三种界面选择

`engine serve --webui ours|llama|builtin`（环境变量 `ENGINE_WEBUI`，默认 `ours`）：

| 值 | 行为 |
|---|---|
| `ours`（默认） | 服务 `webui/app.html`（自研离线 UI） |
| `llama` | 服务 llama.cpp 官方单文件 UI `webui/index.html`（tag b6000，MIT，随仓库/发行包提供） |
| `builtin` | 只使用编译进 exe 的极简备用页（不需要任何文件） |

`ENGINE_WEBUI_FILE=<path>` 可覆盖 `ours`/`llama` 的文件路径（测试/开发用；`builtin` 忽略它）。
启动日志会明确打印实际加载的 UI 与字节数。

**文件查找顺序**：`<engine.exe 所在目录>/webui/` → 其上级目录的 `webui/`（仓库根）→
当前工作目录的 `webui/`。因此 `build/webui/` 中由 `tools/fetch_webui.py` 下载的文件
优先于仓库里的 `webui/`。

**缺文件 = 启动错误，不静默回退**（v0.1.14 修复）：

- `--webui` 传入 `ours|llama|builtin` 以外的值 → 报错退出（以前是 WARN + 改用 ours）；
- `--webui ours` 找不到/读不到 `webui/app.html`，`--webui llama` 找不到/读不到
  `webui/index.html` → 在加载模型**之前**打印 `[serve] ERROR: ...`（列出尝试过的路径和
  修复建议）并以退出码 1 结束；**不再**悄悄提供内置极简页；
- `ENGINE_WEBUI_FILE` 指向的文件不可读/为空 → 报错退出（以前是 WARN + 忽略）。

想用内置极简页必须显式 `--webui builtin`。

## 功能

- **流式对话**：SSE 逐 token 渲染；自动贴底滚动；用户上滚后暂停跟随并显示「回到底部」。
- **思考折叠**：兼容引擎写入 `content` 的 `<think>…</think>` 与 `reasoning_content`；
  默认折叠，流式时显示「思考中…（N 字）」，可展开。0.5B 等不支持思考的模型不会产生该块。
- **停止 / 重新生成 / 编辑重发**：停止用 `AbortController`，保留已生成内容；重新生成删除
  最后一条助手消息后重发；用户消息可原地编辑并重发。
- **多会话**：localStorage 持久化，最多保留 **80 个**会话（满足 ≥50 的要求）；
  支持新建、重命名、删除、导出 Markdown；标题由首条用户消息自动生成。
- **参数面板**：`temperature`、`top_p`、`top_k`、`max_tokens`、系统提示词、思考开关
  （`chat_template_kwargs.enable_thinking`）；修改立即保存并用于下一次请求。
- **状态显示**：从 `/props` 读取模型名、`n_ctx` / `n_ctx_actual`，显示上下文占用条；
  从 SSE 最终帧的 `usage` / `timings` 计算 **decode tok/s** 和 token 数。
- **API Key**：收到 401 时弹出输入框，保存到 localStorage，之后请求带
  `Authorization: Bearer <key>`；`/health` 探测运行状态。
- **输入体验**：Enter 发送、Shift+Enter 换行、中文 IME `compositionstart/end` 时不误发；
  输入框自动增高（最多 8 行）；生成中禁用发送。
- **零依赖 Markdown**：标题、粗斜体、行内码、代码块、有序/无序列表、引用、表格、链接。
  **先整体 HTML 转义再生成标签**；代码块与回答均带复制按钮，链接只允许 `http(s)` / `mailto`。
- **响应式**：≥1100px 显示会话栏 + 主区；<760px 单列 + 抽屉式会话栏。
- **主题**：跟随系统 `prefers-color-scheme`，也可手动切换亮/暗；选择持久化。
- **错误展示**：网络错误 / 400 / 401 / 500 显示为可重试的系统消息，不吞异常。

## 快捷键

| 操作 | 快捷键 |
|---|---|
| 发送 | Enter |
| 换行 | Shift+Enter |
| 新对话 | Ctrl/Cmd+K |
| 参数设置 | Ctrl/Cmd+, |
| 关闭弹层/抽屉 | Esc |
| 上滚后回到底部 | 点击「回到底部」/ 继续滚动至底部 |

## 参数与鉴权

参数面板字段直接映射到 `/v1/chat/completions` 请求体：

```json
{
  "model": "<props.model_alias 或 model_path>",
  "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}],
  "stream": true,
  "temperature": 0.7,
  "top_p": 0.95,
  "top_k": 40,
  "max_tokens": 1024,
  "chat_template_kwargs": {"enable_thinking": false}
}
```

- 如果服务端用 `--api-key`/`ENGINE_API_KEY` 启动，非 loopback 请求必须带
  `Authorization: Bearer <key>`（也接受 `X-API-Key`）；否则返回 401，网页弹出 Key 输入框。
- loopback 默认免鉴权；`--require-auth-for-loopback` 可强制 loopback 也鉴权。
- `/health` 始终公开。
- Key 只保存在浏览器 localStorage；不要在不信任的共享浏览器上使用。

## 本地调试

### 真实浏览器 e2e（推荐）

```bash
# 仓库根目录；脚本会自行启动 engine（若 7030 已有健康实例则复用）
python tools/webui_e2e.py \
  --engine build/engine.exe \
  --model "$MODEL_DIR/qwen2.5-0.5b-instruct-q4_k_m.gguf" \
  --port 7030
```

覆盖：中文输入、真实 SSE 流式、tok/s、上下文、主题、多轮、停止、重新生成、复制、回到底部、
会话持久化、新建/重命名/导出/删除，以及**思考块渲染（fixture）**。
截图输出到 `docs/images/webui-light.png` / `webui-dark.png`，报告在
`build/logs/webui-e2e/*/e2e_report.json`。

> 说明：`qwen2.5-0.5b` 不会输出 `<think>`/`reasoning_content`，所以思考块由已保存会话
> fixture 在真实浏览器中渲染验证；流式对话本身始终来自真实 engine。

### 状态与取消竞态回归（headless，无需模型/GPU）

```bash
python tools/webui_state_race_check.py
```

脚本自带本地 mock engine（实现 `/health`、`/props`、`/v1/chat/completions` 的 SSE、慢速推理流、
HTTP 500），用 headless Edge + CDP 打开 `webui/app.html` 并输出逐项 PASS/FAIL：

- **Task 3 思考状态**：每条消息 `thinkOpen`/`thinkTouched` 随会话持久化；message id 缺失或重复时
  迁移为稳定 id，DOM 用 `data-message-id` 关联，不再按助手消息下标匹配 `<details>`；覆盖
  刷新/会话切换/删除会话/编辑截断（删除后续消息）/重新生成/流式自动展开/手动收起后保持收起/
  Stop 后刷新（Task 3 共 34 项）。
- **Task 4 请求取消竞态**：`requestSeq` 单调递增，`activeRequest{id,sessionId,controller}` 记录
  当前请求；同一任务内 `stop+send` 后旧请求 `finally` 不清新请求的 `busy`/controller，新请求
  正常完成；HTTP 500 显示系统错误后 UI 恢复；Stop 只取消当前请求，之后可继续发送。

修改 `webui/app.html` 的 `normalizeSession`、`renderMessages`、`generate`、`stopGen` 或
details toggle 后应先跑此脚本，再跑上面的真实 engine e2e。

### 手动调 UI

1. 先构建：`bash build.sh`；
2. 起服务：`./build/engine.exe serve model.gguf --port 7030 --webui ours`；
3. 修改 `webui/app.html` 后刷新浏览器（服务对 `/` 使用 `no-store`，不会缓存旧页面）；
4. 若只想单独查看静态布局，也可用任意静态服务器打开 `webui/app.html`；此时 API 请求会失败，
   但布局与交互仍可检查。

## 文件与存储

| 文件 | 作用 |
|---|---|
| `webui/app.html` | 整个界面（单文件、零依赖、离线） |
| `webui/README-APP.md` | 本 UI 的简版开发说明 |
| `webui/index.html` | llama.cpp 官方单文件 UI（tag b6000，MIT，4.4MB，随仓库提供） |
| `webui/LICENSE.llama.cpp.txt` | 上述 llama.cpp UI 的 MIT 许可记录 |
| `tools/fetch_webui.sh/.py` | 重新下载/更新官方 UI 到 `build/webui/`（可选） |
| `tools/webui_e2e.py` | headless Edge/CDP 真实浏览器 e2e |

localStorage key：

| key | 内容 |
|---|---|
| `local-llm-webui.sessions.v1` | 会话数组（最多 80 个） |
| `local-llm-webui.active.v1` | 当前会话 id |
| `local-llm-webui.settings.v1` | 采样参数/系统提示词/思考开关 |
| `local-llm-webui.theme.v1` | `auto` / `light` / `dark` |
| `local-llm-webui.api-key.v1` | 可选 API Key |
| `local-llm-webui.sidebar.v1` | 桌面端会话栏折叠状态 |

## 接口契约（UI 侧）

- 流式：`POST /v1/chat/completions`，`stream:true`；
  `data: {"choices":[{"delta":{"content":"..."}}]}`，最终帧带 `finish_reason` + `usage` + `timings`。
- 非流式同 URL `stream:false`（UI 默认只用流式）。
- `GET /props`：模型标识、`n_ctx`、`n_ctx_actual`、默认采样、webui 字段等。
- `GET /health`：`{"status":"ok", ...}`。
- **不依赖 `/slots`**（它是兼容 stub）；不使用 tokenizer 端点。

## 已知限制

- 单浏览器标签页状态；多个标签同时编辑同一会话不会自动合并（最后写入者生效）。
- Markdown 为轻量实现：不支持嵌套表格、脚注、HTML 透传、数学公式；所有输入先转义，安全优先。
- 思考块是展示层：不改变引擎何时/是否产生 `reasoning_content`，也不把思考内容重新写回 prompt。
- 0.5B/非思考模型不会产生思考内容；需要 thinking 模型才能看到真实折叠思考。
- 大模型长会话下，localStorage 容量受浏览器配额限制（约 5–10MB）；会话数量上限 80。
- 不支持多用户/远程同步；`--host 0.0.0.0` 部署请启用 `--api-key`，并优先放在反向代理/SSH 隧道后。
- `/slots` 不可用，UI 不假设其存在。

## 旧 UI / 兼容性

llama.cpp 官方单文件 UI 现在随仓库/发行包提供（`webui/index.html`，tag b6000），可直接使用：

```bash
./build/engine.exe serve model.gguf --port 7030 --webui llama
```

`tools/fetch_webui.sh` 仅在需要重新下载/更新 bundle 时使用（写到 `build/webui/`）。
该官方 UI 中的 Python 代码执行功能依赖 `/webui/pyodide.js`，本引擎不提供该静态文件，
因此这部分功能不可用；普通聊天（SSE）正常。自研 `webui/app.html` 不受影响。

`webui/LICENSE.llama.cpp.txt` 和 `THIRD-PARTY.md` 中的 llama.cpp MIT 记录不会删除。
