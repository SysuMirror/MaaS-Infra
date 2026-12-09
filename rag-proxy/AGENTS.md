# 入口网关层规范（rag-proxy/AGENTS.md）
- 继承 `/home/cloud/PROJECT-AGENTS.md`。
- `:8080` 是全 Pod 唯一公网入口。**演进方向：只减不增（拆薄网关）**——禁止再往 `rag_proxy.py` 单文件塞新的业务/模态实现；新增或拆出的能力落入 `/home/cloud/maas/{llm,tts,vision}/` 或 `/home/cloud/apps/`，由本层按路由转发。
- 任何改动上线前必须：
  1) 跑通本目录单测（`test_doc_extract.py`、`test_infer_store.py`、`test_chunking.py`、`test_least_load.py`、`test_inflight.py`）和 `/home/cloud/maas/llm/backends/test_registry.py`；
  2) 先在旁路端口（如 `:8081`）拉起并用 `/usr/bin/python3 /home/cloud/tools/verify_contract.py --gateway-port 8081` 验绿；
  3) 切线上重启后立即对 `:8080` 复跑 `verify_contract.py` 确认 20/20 PASS。
- 备份文件禁止留在 `rag-proxy/` 目录下（统一放 `/home/cloud/archive/snapshots/`）；`.session-secret` 与 `config.json` 严禁提交进 Git。
