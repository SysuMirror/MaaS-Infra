# Infra 基础设施层规范（infra/AGENTS.md）
- 继承 `/home/cloud/PROJECT-AGENTS.md`（目录名为 `infra/`，严禁命名 `platform/` 避免遮蔽 Python 标准库）。
- 本层承载跨模态共享基础设施（均已从 `rag_proxy.py` 拆出并配单测）：
  - `infra/gateway/`：`hub_routes.py`、`agent_routes.py`、`tts_routes.py`、`auth_routes.py`、`http_server.py`（防 fd 耗尽空转的 `RagHTTPServer`），单测 `infra/gateway/test_routes.py`。
  - `infra/rag/`：`window_guard.py`（token 上界估算/窗口守卫/思考预算）、`chunking.py`（回合结构化分块）、`context_engine.py`（增量嵌入/精排/组装），单测 `infra/rag/test_window_guard.py` + `infra/gateway/runtime/test_chunking.py`。
  - `infra/monitor/`：`services.py`（本机/邻 Pod/Spark 健康与 GPU 采集），单测 `infra/monitor/test_monitor.py`。
- 任何改动必须运行 `/home/cloud/tools/run_all_tests.py` 并在 `:8081` 影子网关过 20/20 契约后再重载 `:8080`。
