# 启动器 GUI 重设计（v0.1.11）

`launcher.exe` 是 Win32 自绘 GUI（`SUBSYSTEM:WINDOWS`，无控制台），与新的对话网页
`webui/app.html` 使用同一套**极简黑白**视觉语言。本次只改 `src/launcher.cpp` 的
palette / 绘制 / 布局（以及主题、窗口尺寸持久化），现有引擎选项、事件处理和单测接口
（控件 ID / `launcher-ui-map.json`）保持不变。

## 视觉 token

| 维度 | 亮色 | 暗色 |
|---|---|---|
| 底 | `#fff` | `#0b0b0c` |
| 内容面板 | `#fafafa` | `#111112` |
| 正文 | `#111` | `#ececec` |
| 次要 | `#666` | `#a3a3a3` |
| 最弱 | `#999` | `#737373` |
| 边框 | `#e6e6e6` | `#232325` |
| 悬停/选中 | `#f2f2f2` | `#1a1a1c` |
| 危险 | `#b42318` | `#f97066` |

强调色**不使用蓝色**：主按钮 = 黑底白字（暗色反过来），选中态用 1px 实线边框或浅灰底。
字体：Segoe UI / Microsoft YaHei，正文 13–14px、小字 11–12px；控件高 30/32px，主按钮 38px；
圆角 6–8px；只保留颜色过渡，不做弹跳/阴影堆叠。

![亮色](images/launcher-light.png)

![暗色](images/launcher-dark.png)

![高级开关展开](images/launcher-advanced.png)

## 信息架构

1. **顶部条**：方角图标 + `本地推理引擎` + 状态灯/文字（`未启动` / `启动中…` /
   `运行中 · 端口 N`）+ 主题切换按钮（自动/亮色/暗色，持久化）。
2. **模型**（常驻）：全盘扫描模型下拉 + 重新扫描；一行架构 / 层数 / hidden / 权重 / KV 校验。
3. **显存与上下文**（常驻、紧凑）：GPU 专家层数滑块 + 自动复选框；上下文数字框 +
   自动 + 对数滑块；KV 量化下拉；一行显存账本（推荐 / 可用 / 空闲，超出标红）。
4. **性能开关**（默认折叠）：展开后两列显示 CPU 线程数、SSD 加速、CUDA Graph、
   int8 GEMV、win_priority、dev_route、vram_auto_layers、不限思考长度等全部原开关；
   折叠时标题显示 `高级开关 · N 项已改`（N 相对启动默认值）。
5. **服务**：端口 / 监听地址 / 启动后自动打开对话页（保留原语义）。
6. **全部引擎参数**：原 schema 驱动高级面板，默认折叠，118 项一个不少。
7. **底部动作条**（固定）：`启动引擎` 黑白反转主按钮 + `最快 / 最省显存 / 平衡` 预设 +
   `停止 / 打开对话页 / 打开日志 / 日志·状态`。
8. **日志/状态区**：默认折叠；展开显示状态、对话 URL、日志路径、启动参数、schema 统计。

## 主题 / 窗口记忆

- 主题按钮循环 `跟随系统 → 亮色 → 暗色`，选择写入
  `build/launcher-settings.txt`（与 exe 同目录），下次启动恢复；`--theme light|dark` 可
  单次覆盖。
- 关闭窗口时保存窗口宽高到同一文件；下次启动恢复并夹在屏幕范围内。
- 仍保留 Per-Monitor V2 DPI 感知和 `WM_DPICHANGED` 字体/布局重建。

## 验收（真实操作）

构建：

```bash
bash build.sh          # 产 build/launcher.exe（WINDOWS_GUI subsystem 2）
MODEL_DIR="$MODEL_DIR" bash tools/verify.sh   # ALL GREEN
```

真实 GUI e2e（本机 Windows，0.5B，端口 7030）：

1. 启动 `launcher.exe`，等待全盘扫描完成；
2. 选中 `qwen2.5-0.5b-instruct-q4_k_m.gguf`；
3. 点击「启动引擎」→ `/health` 200（实测约 7–12 s）；
4. 点击「打开对话页」→ 默认浏览器打开
   `http://127.0.0.1:7030/`，页面标题为 **本地对话**（新 `webui/app.html`，
   实测 Edge 窗口标题包含“本地对话”）；
5. 点击「停止」→ `/health` 失败、`engine.exe` 进程数 0。

补充验证：
- `launcher.exe` PE subsystem = **2**（GUI，无控制台）；
- 主题按钮切换亮/暗后重启仍保持（`launcher-settings.txt`）；
- 调整窗口尺寸后关闭再打开仍恢复；
- 性能开关展开/折叠、日志/状态折叠、预设按钮、全部 118 个 schema 参数均保留。

## 可复跑的 GUI e2e

`tools/launcher_ui_e2e.py` 是启动器的真实 Win32 GUI 回归（不是 `verify.sh` 的一部分）：

```bash
# 前置：build/launcher.exe + build/engine.exe、MODEL_DIR 含 0.5B 模型、
# 有桌面 GUI 会话、GPU 空闲、7030 端口空闲
set MODEL_DIR=D:\models
python tools/launcher_ui_e2e.py
```

脚本实际执行：启动 launcher 窗口 → 等模型扫描 → 在原生 ComboBox 选 0.5B →
点「启动引擎」→ 轮询 `/health` → `GET /` 断言 `<title>本地对话</title>` →
点「打开对话页」→ 点「停止」→ 断言 `/health` 失败且引擎进程退出。
结果写到 `build/logs/launcher-e2e/report.json`；任一步失败返回非 0。

它需要可见桌面，因此**不加入 `tools/verify.sh`**；适合手动验收或可选的
Windows GUI CI job。`verify.sh` 仍是纯 headless 回归。

## 兼容性

- 旧 `docs/images/launcher-main.png` / `launcher-model-scan.png` 是历史版本截图，未删除。
- `src/launcher.cpp.pre_*` 历史备份未删除。
- 未改 `webui/`、`src/serve.cpp`、`release.yml`；没有新增外部依赖。
