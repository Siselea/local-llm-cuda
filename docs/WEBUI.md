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
| `ours`（默认） | 服务 `webui/app.html` |
| `llama` | 服务旧的 llama.cpp 官方单文件 UI（需先 `bash tools/fetch_webui.sh` 生成 `build/webui/index.html`） |
| `builtin` | 只使用编译进 exe 的极简备用页 |

`ENGINE_WEBUI_FILE=<path>` 可覆盖具体文件路径（测试/开发用）。
启动日志会明确打印实际加载的 UI 与字节数。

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
| `webui/LICENSE.llama.cpp.txt` | 旧 llama.cpp UI 的可选 MIT 许可记录（保留） |
| `tools/fetch_webui.sh/.py` | 获取旧 llama.cpp UI（仅 `--webui llama` 需要） |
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

旧的 llama.cpp 官方单文件 UI 仍保留为可选项：

```bash
bash tools/fetch_webui.sh                 # 下载 4.4MB 官方 bundle 到 build/webui/
./build/engine.exe serve model.gguf --port 7030 --webui llama
```

`webui/LICENSE.llama.cpp.txt` 和 `THIRD-PARTY.md` 中的 llama.cpp MIT 记录不会删除。
