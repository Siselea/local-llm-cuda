# webui/app.html — 本地对话前端

**单文件、零依赖、完全离线**的中文优先聊天界面（HTML/CSS/JS 全内联，无 CDN、无构建步骤）。
由 `engine serve` 默认提供：`--webui ours`（默认）→ `webui/app.html`。

## 快速查看

```bash
# 仓库根目录：先构建 engine，再启动（默认加载 webui/app.html）
bash build.sh
./build/engine.exe serve D:/models/your-model.gguf --port 7030 --ctx 4096
```

打开 <http://127.0.0.1:7030/>。

只调静态布局时，也可以用任意静态服务器打开 `webui/app.html`；此时 `/props`、`/health`、
`/v1/chat/completions` 会失败，但页面结构、主题、设置、Markdown 渲染仍可检查。

## 同目录的其他 UI 文件

| 文件 | 用途 |
|---|---|
| `app.html` | 本页（`--webui ours`，默认） |
| `index.html` | llama.cpp 官方单文件 UI（tag b6000，MIT，`--webui llama`） |
| `LICENSE.llama.cpp.txt` | 上述官方 UI 的 MIT 许可证 |
| `README-APP.md` | 本说明 |

部署时请保持整个 `webui/` 目录与 `engine.exe` 原有相对位置（exe 同目录、其上级目录或 cwd）。
`--webui ours` 缺少 `app.html`、`--webui llama` 缺少 `index.html` 时，serve 会在加载模型前
报错退出（exit 1），**不会**静默改用内置极简页；内置页只能用 `--webui builtin` 显式选择。

## 开发约定

- 不要引入 CDN、外部字体、构建工具或 `npm` 依赖；文件必须能直接从磁盘打开（静态部分）。
- 所有模型输出都先做 HTML 转义，再生成 Markdown 标签；新增渲染路径要保持这个顺序。
- 不依赖 `/slots`（它是 stub）；只用 `/props`、`/health`、`/v1/chat/completions`。
- 修改后运行真实浏览器 e2e：

```bash
python tools/webui_e2e.py \
  --engine build/engine.exe \
  --model "$MODEL_DIR/qwen2.5-0.5b-instruct-q4_k_m.gguf" \
  --port 7030
```

截图输出到 `docs/images/webui-light.png` / `webui-dark.png`；报告在
`build/logs/webui-e2e/*/e2e_report.json`。

无需模型/GPU 的状态与取消竞态回归（自带 mock engine）：

```bash
python tools/webui_state_race_check.py
```

覆盖思考块 `thinkOpen`/`thinkTouched` 在刷新、会话切换、编辑截断、重新生成后的恢复
（message id 缺失/重复自动迁移，DOM 按 `data-message-id` 关联）；以及 `requestSeq` +
`activeRequest` 下的 stop+send 竞态、HTTP 500 后恢复和 Stop 只取消当前请求。

## 浏览器要求

- Chromium/Edge/Firefox/Safari 现代版本（使用 `fetch`、ReadableStream、CSS
  `prefers-color-scheme`、`crypto.randomUUID`）。
- localStorage 需可用；隐私模式/存储受限时回退为内存会话。
- 中文 IME 组合输入已处理：组合期间 Enter 不发送。

## 主要对外 DOM 契约（e2e 使用）

| 选择器 | 含义 |
|---|---|
| `#prompt` / `#send-btn` / `#stop-btn` | 输入框 / 发送 / 停止 |
| `#chat-scroll` / `#messages` / `#scroll-bottom` | 消息滚动区 / 消息列表 / 回到底部 |
| `.message.assistant` / `.message.user` / `.message.system` | 消息类型 |
| `.md` / `.think` / `.think-body` | 回答 Markdown / 思考块 / 思考内容 |
| `#decode-tps` / `#ctx-used` / `#ctx-total` | tok/s / 上下文用量 |
| `#settings-top` / `#set-*` / `#settings-done` | 参数面板 |
| `#theme-top` / `#theme-label` | 主题 |
| `.session[data-session-id]` / `.session-more` | 会话与操作菜单 |
| `#toast` | 操作提示 |

完整特性、参数和已知限制见 [`../docs/WEBUI.md`](../docs/WEBUI.md)。
