# 入口薄网关规范（rag-proxy/AGENTS.md）
- 继承 `/home/cloud/PROJECT-AGENTS.md`。
- `rag_proxy.py` 已从 5,730 行重构瘦身至 **2,106 行**（-63.2%），仅保留入口配置、HTTP 代理与向后兼容薄委托：
  - LLM 路由与多后端注册 → `maas/llm/backends/registry.py` + `maas/llm/router.py`
  - 视觉 / TTS 模态客户端 → `maas/vision/client.py` + `maas/tts/client.py`
  - RAG 引擎 / 业务路由 / 监控 → `platform/rag/` + `platform/gateway/` + `platform/monitor/`
  - 非推理应用层 → `apps/{workspace,kb,agent,chat,tools}/`
- **硬规则**：禁止再往 `rag_proxy.py` 新增重业务逻辑；改动前后必须跑 `/home/cloud/tools/run_all_tests.py`，切 `:8080` 前必须先在 `:8081` 跑通 `tools/verify_contract.py --gateway-port 8081`（20/20）。
