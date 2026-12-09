# MaaS-Vision / CV 层规范（maas/vision/AGENTS.md）
- 继承 `/home/cloud/PROJECT-AGENTS.md`。
- 本层承载无状态/批处理视觉与特征推理服务（当前现役：`/home/cloud/face-service/` 监听 `127.0.0.1:8095`，InsightFace + MiniFASNetV2，ONNX Runtime CUDA GPU2/CPU 兜底，备份 MinIO `face/`）。
- 后续扩展生图、OCR、检测等非自回归视觉模型均归入本域，独立 `.venv` 与 supervisor `deploy/programs/*.conf` 配置，由网关按 URL 前缀反代。
