# MaaS-TTS 层规范（maas/tts/AGENTS.md）
- 继承 `/home/cloud/PROJECT-AGENTS.md`。
- 本层负责语音合成客户端（`client.py`）、音色配置与本地 WAV 缓存（`/home/cloud/logs/tts-cache`），通过 `127.0.0.1:9882`（SSH 隧道 `tts-tunnel` → 邻居 `pod-tts`）或集群 Voice Studio 提供服务。
- 严禁与 LLM 推理进程强耦合；TTS 不可用时网关 `/tts/*` 必须优雅降级返回 502/503，不影响任何 LLM 请求。
