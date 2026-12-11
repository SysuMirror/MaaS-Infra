# Apps 非推理应用层规范（apps/AGENTS.md）
- 继承 `/home/cloud/PROJECT-AGENTS.md`。
- 本层已从 `rag_proxy.py` 完整拆出独立模块并配套单元测试（禁止再把新应用逻辑塞回 `rag_proxy.py`）：
  - `apps/workspace/files.py`（`test_files.py`）：用户工作空间隔离、LLM Lab 副本管理、签名图片直链、文件树与全文检索。
  - `apps/workspace/sandbox.py`（`test_sandbox.py`）：Python/DS/Node/C++17/Lab 受限沙盒执行与后台训练任务管理、GPU 压力闸门。
  - `apps/kb/store.py`（`test_kb.py`）：个人向量知识库（`bge-m3` + `bge-reranker-v2-m3` 精排与余弦兜底）。
  - `apps/agent/runner.py`（`test_runner.py`）：服务端持久化多轮 Agent Runner（`logs/agent-runs/<id>.jsonl` 断线重放、工具执行、Spark 生图尺寸归一）。
  - `apps/tools/web_tools.py`（`test_web_tools.py`）：SSRF 守卫、`bing_rss_search`、网页抽取、搜图/抓图与远程 MCP 代理。
- 铁律：应用层故障或资源打满严禁拖垮 `:8080` 网关或 `:8093` LLM 引擎；代码执行必须带资源限额与超时。
