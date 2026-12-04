# REVIEW-V019-SERVE — v0.1.9 外部审计：文档/安全/健壮性 3 条核对与修复

日期：2026-12-04　负责人：server-mode
基线：`667d203`（v0.1.9 发布后 main；审计针对的 v0.1.9 = tag `760ed60`）
修复 commits：
- `cb431de` — README 版本漂移（#1）
- `41fd409` — API key 最小鉴权（#2）
- `87ac6ea` — 慢读客户端 10 s 发送超时（#3）

验证环境说明：验证当天共享主树里还有另一位 agent 未提交的 `fp16.h`/`kernels.h`/
`runner.cpp`/`test_fp16.cpp` WIP（导致主树 `test_fp16` 1/131099 假红、并行构建 link 冲突）。
所有最终验证都在**独立干净 worktree**（`build/wt_srv_v019ap` @ `667d203` + 仅本次改动）
完成，避免把他人 WIP 计入结果。

---

## 1. 逐条判定

| # | 审计项 | 判定 | 处理 |
|---|---|---|---|
| 1 | v0.1.9 zip 的 README 仍写 v0.1.8（README 版本 bump 在 tag 之后） | **REAL/FIXED** | README 不再写死版本；发版检查写入 SOURCE-ARCHIVE/CONTRIBUTING |
| 2 | 绑定 `0.0.0.0` 时 API 无身份认证 | **REAL/FIXED** | 新增 `--api-key`/`ENGINE_API_KEY`（非 loopback 强制、loopback 默认豁免、`/health` 公开、`--require-auth-for-loopback`） |
| 3 | 慢读客户端把单线程服务阻塞 30 s | **REAL/FIXED** | accepted socket 显式 10 s `SO_SNDTIMEO`；实测 30.0 s → 10.0 s |
| 附 | “超过 256 专家不受支持” | **OUTDATED** | v0.1.9 已支持：>256 走 host 路由、device 路由动态 smem 到 4096；`ir.cpp` 只拒绝 >4096（见 §3） |
| 附 | “滑窗注意力已解析未实现” | **已知限制（有显式警告）** | 加载期 warning：解析但按 full attention 实现、KV 更大；doc/审计已记录（见 §3） |
| 附 | “GDN 仅 K=4” | **部分过时（已知限制 + 显式校验）** | `f7a4ca9` 起加载期显式校验 `conv_kernel==4` 并报明确错误（不再静默错），kernel 本身仍按 K=4 优化（见 §3） |
| 附 | “SSD 流式未实现” | **已知限制** | 接口占位 + 显式报错，docs/CONFIG.md §6.4 已记录，保持限制说明 |

---

## 2. #1 README 版本漂移（`cb431de`）

**根因**：v0.1.9 tag = `e63d7f0`/`760ed60`，而 README 的 v0.1.9 版本更新 commit
（`6bf57f6`）在其之后 ⇒ zip 里的 README 停留在 v0.1.8。

**修法**（选审计建议的方案 1）：
- README 下载段落不再写版本号，改为"版本号以 Releases 页/包名为准"；
- 同时移除 Feature 说明里残留的历史版本标签（v0.1.10/v0.1.6）；
- `docs/SOURCE-ARCHIVE.md` §4 新增第 0 步：tag commit 必须包含 README/文档更新，或
  README 不写死版本；tag 之后的文档 commit 需在 Release notes 说明门禁 commit；
- `CONTRIBUTING.md` §2 新增发版检查清单（README 版本策略、门禁/标签 commit 差异、
  本地 private-path 扫描）。

**验证**：`grep -n "v0\.1\.[0-9]" README.md` 不再有"当前版本"字样；文档 diff 仅
README/SOURCE-ARCHIVE/CONTRIBUTING 三个文件。

---

## 3. #2 API key 最小鉴权（`41fd409`）

### 行为
| 来源 | 默认 | `--require-auth-for-loopback` |
|---|---|---|
| loopback（127.0.0.0/8、::1） | 免鉴权 | 需要 key |
| 非 loopback（LAN） | 需要 key | 需要 key |
| `/health`、`/healthz` | 永远公开 | 永远公开 |
| `OPTIONS`（CORS preflight） | 免鉴权（浏览器不发 key） | 免鉴权 |

- 配置：`--api-key <token>` / `ENGINE_API_KEY`（config key `serve_api_key`）、
  `--require-auth-for-loopback` / `ENGINE_REQUIRE_AUTH_LOOPBACK`。
- 请求头：`Authorization: Bearer <token>` 或 `X-API-Key: <token>`。
- 失败：**401** + `{"error":{"message":"unauthorized: missing or invalid API key",
  "type":"authentication_error","code":401}}` + `WWW-Authenticate: Bearer`。
- 启动日志：`API key enabled (N chars)` / `API key disabled`，**不打印 key**；非 loopback
  绑定且未设 key 时打印 WARNING。
- `--print-config`：已设置的 key 显示为 `(set; hidden)`（防止 secret 泄露到日志/schema）。
- 未设置 key：行为与旧版完全一致（向后兼容）。
- 代码：`src/serve.cpp`（`api_key_required()` 纯策略函数 + `route()` 检查）、
  `include/engine/serve.h`、`src/config.cpp`（配置面 + 脱敏）、`src/main.cpp`（CLI/usage）。

### 验收（真实 HTTP，独立 worktree）
`tools/serve_api_key_probe.py`（`--host 0.0.0.0` + CPU 0.5B，LAN IP 实测）：
**26/26 PASS**，包括
- LAN `/v1/models` 无 key → 401、错误 Bearer → 401、正确 Bearer → 200、正确 X-API-Key → 200；
- LAN `/props` 无 key → 401（不泄露模型路径）；
- LAN POST `/v1/chat/completions` 带 key → 200；
- loopback `/v1/models`/`/props` 无 key → 200（免鉴权）；
- `/health` 在 loopback/LAN/两种模式下始终 200；
- `--require-auth-for-loopback`：loopback 无 key → 401、带 key → 200、health 200；
- 无 key 服务器：LAN `/v1/models` 仍 200（向后兼容）+ 启动 WARN 存在；
- 启动日志含 `API key enabled (26 chars)` 且**日志中不出现 key 明文**。

单元测试：`tests/test_serve_auth.cpp` **9/9 PASS**（已接入 `build.sh` 与 `tools/verify.sh`）。
HTTP 用例：`tools/serve_edge_cases.py --api-key ...` **34/34 PASS**（新增 K0a–K0c
loopback 豁免/health 公开）。
`tools/verify_serve.sh`：**22/22 PASS**（无 key 默认行为不变）。
文档：`docs/SERVE.md` §5.12（规则表 + curl/SDK 示例 + 回归）、README 安全段落更新。

### 边界（如实）
- 这是**最小可用**方案：单 token、无用户/权限/速率限制；key 比较为直接字符串比较
  （本地单用户工具，侧信道不构成实际威胁）。
- 强烈建议只在 SSH 隧道/反向代理 + 鉴权后暴露；LAN 使用时同时启用 key。

---

## 4. #3 慢读客户端发送超时（`87ac6ea`）

**旧行为**：Windows accepted socket 继承 listen socket 的 `SO_SNDTIMEO=30 s`。客户端发大
`/tokenize` 请求后只读 header 不读 body，服务端 `send()` 阻塞，单线程的 `/health` 等被卡
**30.0 s**（`tools/serve_send_timeout_probe.py` 实测）。

**修法**：`src/http_server.cpp` accept 后对每个连接显式设 **`SO_SNDTIMEO=10 s`**
（`kSendTimeoutMs`，与既有 5 s `SO_RCVTIMEO` 并列）；写超时后 handler 的 send 失败，
生成走既有 abort 路径；正常客户端不受影响。

**验收**（独立 worktree）：
- `tools/serve_send_timeout_probe.py`：阻塞窗口 **30.0 s → 10.0 s**，客户端关闭后 **0.0 s** 恢复
  （`build/logs/send_timeout.log`）。
- `tools/verify_serve.sh` **22/22 PASS**（正常流式/非流式/关机均不受影响）。
- 文档：`docs/SERVE.md` §5.13。

**仍属单线程设计的已知面**：任何"不读响应"的客户端仍可占服务 ≤10 s/连接；对 LAN 暴露时
建议同时启用 API key（§5.12）。

---

## 5. 审计澄清项（不需要改代码）

1. **“>256 专家不受支持” = OUTDATED**：v0.1.9 已支持 >256 专家：
   - `src/ir.cpp` 校验只拒绝 `n_expert > 4096`（`errs` 文案 "> 4096: beyond the supported
     expert-table size"），256–4096 走 **host router** 并加 warning；
   - device router 已支持动态 smem 到 4096（`feat/large-experts-device` 合并后）；
   - 验证：`tests/test_gguf_moe_offload` 的 300/384 专家用例、`tools/verify.sh` 的
     300/384 加载 + 30-token 路由一致性用例全 PASS。
2. **“滑窗注意力已解析未实现” = 已知限制（非静默）**：`src/ir.cpp` 加载期 warning
   "parsed but not implemented by the kernels: full attention is used, so the KV cache is
   larger than the model requires"；文档/审计已记录，保持限制说明。
3. **“GDN 仅 K=4” = 部分过时**：kernel 仍按 K=4 优化，但 `f7a4ca9` 起加载期**显式校验
   `conv_kernel==4` 并报明确错误**（不再静默产出错误状态；`hist[4]`→`hist[8]` 同时消除潜在
   栈越界）。见 `docs/reports/REVIEW-34-RECONCILIATION.md` #11 / `REVIEW-GATED-DELTA.md`。
4. **“SSD 流式未实现” = 已知限制**：接口占位 + 显式报错，`docs/CONFIG.md` §6.4 已记录。

---

## 6. 复现/验收命令

```bash
# 构建 + 全套单元/一致性 + serve 端到端（独立干净 worktree）
MODEL_DIR=<models> bash build.sh
MODEL_DIR=<models> bash tools/verify.sh          # 含 test_serve_auth / planner parity 等 → ALL GREEN
MODEL_DIR=<models> bash tools/verify_serve.sh    # 22/22 PASS

# #2 API key 专用（CPU-only，不占 GPU）
MODEL_DIR=<models> python tools/serve_api_key_probe.py --binary build/engine.exe
#   -> API KEY PROBE: 26 passed, 0 failed

# #1 README 版本漂移
grep -n "当前 \*\*v0\.1" README.md || echo "no hardcoded current version"

# #3 慢读客户端（CPU-only）
MODEL_DIR=<models> ENGINE_BIN=build/engine.exe python tools/serve_send_timeout_probe.py
#   -> blocked_window_s: 10.0 （旧 30.0）
```

隔离 worktree 实测记录（`build/wt_srv_v019ap` @ 667d203 + 本 3 条改动）：
`build.sh` OK、`test_serve_auth` GREEN、`verify.sh` ALL GREEN、
`verify_serve` 22/22、api-key probe 26/26、edge harness（带 key）34/34、
send-timeout probe 10.0 s。

---

## 7. 交付清单
- `cb431de` docs(release): README 不写死版本 + 发版/tag 一致性检查
- `41fd409` feat(serve): API key（代码/配置/文档/单测/探针/edge 用例）
- `87ac6ea` fix(http): accepted socket 10 s SO_SNDTIMEO（+ 探针可移植 + docs §5.13）
- 本报告（`docs/reports/REVIEW-V019-SERVE.md`）
- 未改审计范围外文件：`kernels.h`（edge-kernels 负责）、`st.cpp`/`gguf.cpp`/`ir.cpp`
  （prefill-fast/loader 负责）。
