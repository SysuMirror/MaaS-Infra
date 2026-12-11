# MaaS-Vision / CV 层规范（maas/vision/AGENTS.md）
- 继承 `/home/cloud/PROJECT-AGENTS.md`。
- 本层承载无状态/批处理视觉与特征推理服务：
  - 网关适配模块：`/home/cloud/maas/vision/client.py`（已接入 `rag_proxy.py`，负责 `/face/*` 请求体限额、头白名单透传、流式代理与 502 故障隔离，单测 `maas/vision/test_vision.py`）。
  - 现役视觉推理进程：`/home/cloud/maas/vision/service/`（监听 `127.0.0.1:8095`，InsightFace + MiniFASNetV2，ONNX Runtime CUDA GPU 2 / CPU 兜底，备份在 MinIO `face/`）。
- 后续扩展生图、OCR、检测等非自回归视觉模型均归入本域，独立 `.venv` 与 supervisor `deploy/programs/*.conf` 配置，由 `maas/vision/` 封装客户端接入网关。
