# Platform 平台底座层规范（platform/AGENTS.md）
- 继承 `/home/cloud/PROJECT-AGENTS.md`（目录名为 `/home/cloud/platform/`；**严禁在 `/home/cloud/platform/` 根目录放置 `__init__.py`**，以保证 PEP 420 下永不遮蔽 Python 标准库 `platform`；各子包通过 `sys.path` / `sse_platform.pth` 直接以 `gateway.*`、`monitor.*`、`rag.*`、`console.*` 导入）。
- 本层承载跨模态共享基础设施（均已从 `rag_proxy.py` 拆出并配单测）：
  - `platform/gateway/`：`hub_routes.py`、`agent_routes.py`、`tts_routes.py`、`auth_routes.py`、`http_server.py`（防 fd 耗尽空转的 `RagHTTPServer`），单测 `platform/gateway/test_routes.py`。
  - `platform/rag/`：`window_guard.py`（token 上界估算/窗口守卫/思考预算）、`chunking.py`（回合结构化分块）、`context_engine.py`（增量嵌入/精排/组装），单测 `platform/rag/test_window_guard.py` + `platform/gateway/runtime/test_chunking.py`。
  - `platform/monitor/`：`services.py`（本机/邻 Pod/Spark 健康与 GPU 采集），单测 `platform/monitor/test_monitor.py`。
- 任何改动必须运行 `/home/cloud/tools/run_all_tests.py` 并在 `:8081` 影子网关过 20/20 契约后再重载 `:8080`。

## 2026-12-10 网关高并发稳定性与抗打爆加固
- **连接线程上限 (`platform/gateway/http_server.py`)**：`RagHTTPServer` 内置 `max_connections=256` + `request_queue_size=256`，超限直接返回轻量 `503 Retry-After: 2` 且不新起线程，防突发连接洪峰打爆 FD/线程。
- **断流零放大 (`platform/gateway/runtime/rag_proxy.py`)**：显式捕获 `BrokenPipeError`/`ConnectionResetError` 计入 `client_disconnects`，不再误记 `upstream_errors`、不再向已断/已流式 socket 写 502、不再触发 `do_POST` 降级重跑（彻底消除客户端取消造成的 2× GPU 放大）。
- **请求体与头部守卫**：`_read_body()` 严格校验 `Content-Length`（非法/负值返回 `400`），默认上限 `max_body_mb=32`（超限零读取直接返回 `413`）。
- **长上下文排队防死等**：`LONG_SEM` 增加排队上限（`long_ctx_max_queue=8`）、等待超时（`long_ctx_max_wait_s=90`）与 `MSG_PEEK` 断连探活，排队期间已断开的客户端直接中止、不浪费 GPU prefill。
- **全局过载 + 单客户端公平限流**：`max_inflight=64`（`503 Retry-After: 5`）、`max_inflight_per_client=48`（`429 Retry-After: 3`），且 `/health`、`/concurrency`、`/v1/status`、`/`、`/web/*` 免受 `INFLIGHT` 阻塞，保障控制面与监控页永不假死。
- **压测脚本**：`tools/bench_gateway_stress.py`（5 场景端到端压测：48 路混流、16 路断流风暴、6×12K 长文+死连接+短文隔离、异常/40MB 超大包注入、96 路突发洪峰）。

## Gateway High-QPS Acceleration (2026-12-10)
- `platform/gateway/static_cache.py` (`StaticAssetCache`): serves `/`, `/web/*`, `/fonts/*` directly from RAM (`maas/llm/runtime/serve/web/`, prewarmed at boot, 2s stat throttle, ETag/304, strict traversal guard, byte-for-byte identical to `:8093`, zero proxy hops).
- `platform/gateway/http_server.py` (`RagHTTPServer`): pre-warmed `ThreadPoolExecutor(max_workers=max_connections)` + `TCP_NODELAY` on every accepted socket (eliminates 40ms Nagle+Delayed-ACK stalls on keep-alive & SSE) while preserving `max_connections=256` fast-503 shedding.
- `rag_proxy.py`: `1.0s` TTL micro-cache on upstream `/health` probe & `infer_store.status()`, and `0.15s` single-flight micro-cache on `GET /v1/status` (counters/sessions/connections remain real-time).
- Verified ceiling (C3): control-plane & static Keep-Alive QPS `1,222–1,703 QPS` (`p50=5.5ms`), fresh-TCP under 8-slot LLM saturation `413–726 QPS` (up from `278 QPS`).

## AI Infra 管理控制台与 GPU 调度（2026-12-10）
- `platform/console/`（挂载于 `https://ai.ssemarket.cn/infra` 与 `/api/infra/*`）：
  - 独立管理员 Token + HMAC-SHA256 HttpOnly Cookie 鉴权（密钥存 `/home/cloud/deploy/infra-admin-token.txt`，`0600`，严禁入库）；
  - 与 `strata-llm` 完全解耦，绕过推理并发限流门，引擎重启/不可用期间管理台仍可秒开；
  - 复用 `tools/gpu-ctl.py` 提供 GPU 拓扑查看、LLM/Face 灵活切卡、一键释放指定卡、Supervisord 启停、LLM Unload/Load、不可变版本切换、白名单 `STRATA_*` 调参、日志 tail/过滤、在线诊断探针与审计记录（`logs/infra-console-audit.jsonl`）；
  - 前端工程：`platform/console/web/` 为标准 Vue 3 + Vite 模块化 SPA（`src/api/`、`src/stores/`、`src/components/`、`src/views/`、`src/styles/`，hash 路由 `#/overview`·`#/gpu`·`#/infer`·`#/test`（管理员测试台）·`#/services`·`#/governance`·`#/logs`）；改动前端后在 `platform/console/web/` 执行 `npm run build` 生成 `platform/console/dist/`，由 `routes.py` 托管（`dist/index.html` `no-store`，`dist/assets/*` 强缓存 `immutable` + 路径穿越守卫）；
  - 管理员测试台（`#/test` + `/api/infra/test/*`，实现 `platform/console/test_runner.py` + `web/src/views/TestView.vue`）：并发 Prompt / 并发 Tool / Prompt+Tool 混合 / 并发长上下文 / 多 Claude 进程（隔离 HOME 的 `claude -p`）预设；实时展示 TTFT P50/P95、decode speed、聚合 tok/s，逐请求明细，历史 JSON 落盘 `/home/cloud/logs/infra-test-runs/`；仅管理员可运行；
  - 鉴权复用主站 OAuth SSO（`ssecho_session`）与管理员白名单（`deploy/infra-admins.json`，`0600`，严禁入库），首次用 Admin Token 一键绑定；
  - 单测：`platform/console/test_console.py`（已接入 `tools/run_all_tests.py`）。
  - WebSocket 反向代理（2026-12-31）：`rag_proxy.py` 在 `/backend`、`/v1/realtime` 上识别 `Upgrade: websocket`，校验同源 OAuth Cookie 或 API key（未登录 401），用原始 TCP socket 连接引擎、过滤浏览器来源头（Origin/Referer/Cookie）并注入网关 key，校验合法 101（Upgrade/Connection/Sec-WebSocket-Accept）后 select 双向透传原始帧（client→engine 侧由 `WsClientDeframer` 重组 Chrome >131KB 的 continuation 分片为单帧，规避引擎 `wsutil.recv` continuation 解析缺陷；日志记录 `ws close` 方向/时长/字节/reframed）；`/omni` 语音对话优先 `/v1/realtime` 全双工（24kHz PCM16 流式 + server_vad + barge-in），WS 不可用（如仅 API Token 未登录）自动回退 HTTP 音频回合。
  - 全模态体验页 `/omni`（`platform/console/web/omni/`，独立 Vite 构建到 `dist/omni/`，`npm run build` 同时构建 infra + omni）：复用 `/infra` 的 tokens/components 视觉体系；多模态对话（文本/多图/音频/视频帧 + 流式文本 + 可选 24kHz 语音回复）、视频理解（浏览器抽帧 / 服务端 `video_url`+`video_options` 自动抽帧+音轨）、语音对话（优先 `/v1/realtime` WS 全双工 + server_vad/barge-in，WS 不可用时自动回退 HTTP 音频回合）、TTS 工坊（voice seed / speed / wav·mp3·pcm16）、Computer Use 虚拟桌面、全双工 Computer Use（`/backend` FC full_duplex：16kHz PCM 持续听 + 24kHz 语音 + 桌面截图/`computer_action`/`tool_result` 循环 + 语音插话 preempt，类 SkyDive）、能力与接口说明；同源 `/v1/chat/completions`，鉴权复用 `ssecho_session` Cookie 或 `localStorage["strata.apikey"]`（Authorization Bearer），401 时弹设置入口；`/omni` CSP 单独放开 `media-src blob: data:` 与 `connect-src ws: wss:`。
  - 前端图标统一注册在 `web/src/utils/icons.js`（路由图标单一来源）+ `components/ui/Icon.vue`（含未知名称兜底）；Token 口径：运维助手输入框右下角「上下文 xK/131K」是当前上下文占用（含系统提示与工具定义，`tokenSource` 区分 usage/estimate，估算系数 1.05 CJK / 0.7 ASCII 对齐网关 window_guard），Token 账本页是**全站累计消耗**，`cached_tokens` 按 `prompt_tokens` 封顶（命中率 ≤100%）。

## Pi 运维 Agent 架构（`platform/console/agent/`）
- 基于 `@mariozechner/pi-agent-core` + `@mariozechner/pi-ai` 封装，使用用户态 Node 22（`/home/cloud/.local/node22/bin/node`），直连自部署 `qwen4-35ba3b`（`http://127.0.0.1:8080/v1`，启用 `thinkingFormat: "qwen-chat-template"`）。
- 进程由 Supervisord 托管（`deploy/programs/infra-agent.conf`，监听 `127.0.0.1:18096`，避开单测端口 `8096-8098`），经 `platform/console/routes.py` 的 `/api/infra/agent/*` 统一走管理员鉴权与 SSE 流式代理。
- 模块拆分：`config.mjs`（模型与 Prompt）、`tools.mjs`（12 项运维工具与变更审批策略）、`session_store.mjs`（会话持久化至 `logs/infra-agent-sessions/`、Pi Agent 生命周期、`beforeToolCall` 人工确认门禁）、`server.mjs`（薄 HTTP/SSE 路由）、`test_agent.mjs`（已接入 `tools/run_all_tests.py`）。
