# SSE-Strata：分层 MaaS / AI Infra 服务平台

> **3× RTX 4090 D 容器上的生产级长上下文推理与多模态 AI 服务平台**  
> 公网入口：`https://ssemarket.cn:23034/#chat` / `https://ai.ssemarket.cn`（Pod 唯一出口 `0.0.0.0:8080`）  
> **所有新开发者与 AI Agent 动手前必读**：[`PROJECT-AGENTS.md`](PROJECT-AGENTS.md) · [`docs/MODEL-ONBOARDING-SOP.md`](docs/MODEL-ONBOARDING-SOP.md)

---

## 当前生产架构总览（2026-12-10）

```text
用户 / API 客户端 (OpenAI + Anthropic + Web #chat)
  ▼
[统一入口网关 :8080]  rag-proxy/  (鉴权 · 限流 · 文档抽取 · 留档 · 路由分发)
  ├─ /v1/*, /, /web/* ──► [MaaS-LLM :8093] Strata/serve/server.py
  │                         └─ 不可变发布包 maas/llm/releases/current/ (strata + strata-vision)
  │                            GPU 0+1 双卡层切分 · Qwen4-35B-A3B · 1M Paged Host KV · MTP spec=4
  ├─ /face/*          ──► [MaaS-Vision :8095] face-service/ (InsightFace + 活体, GPU2/CPU)
  ├─ /tts/*           ──► [MaaS-TTS :9882]    maas/tts/client.py → tts-tunnel / Voice Studio
  ├─ /spark/*         ──► [外部集群代理]       spark.ssemarket.cn (DGX Spark)
  └─ /workspace/*, /tool/*, /agent/* ──► [Apps] sandbox/ + llm-study-lab/ + workspaces/
```

## 核心目录结构
| 目录 | 定位 | 规范文档 |
|---|---|---|
| `maas/llm/` | LLM/VLM 不可变发布包（`releases/current`）、配置档案、多引擎后端注册表（`backends/registry.py`） | [`maas/llm/AGENTS.md`](maas/llm/AGENTS.md) |
| `maas/tts/` | TTS 客户端与 WAV 缓存层（从网关剥离） | [`maas/tts/AGENTS.md`](maas/tts/AGENTS.md) |
| `maas/vision/` + `face-service/` | 非自回归视觉/人脸识别层 | [`maas/vision/AGENTS.md`](maas/vision/AGENTS.md) |
| `infra/monitor/` | 跨服务健康与本机/Spark GPU 监控采集（从网关剥离） | [`infra/AGENTS.md`](infra/AGENTS.md) |
| `apps/` | 在线工具、代码沙盒、LLM Lab 与用户工作区边界 | [`apps/AGENTS.md`](apps/AGENTS.md) |
| `rag-proxy/` | `:8080` 入口网关与中间件（持续拆薄中） | [`rag-proxy/AGENTS.md`](rag-proxy/AGENTS.md) |
| `deploy/` | PID 1 重建自启中枢（`supervisord.conf`、`programs/*.conf`、`engines/active-a.env`） | 不可移动 |
| `tools/` | `verify_contract.py`（20 项全接口契约门禁）、`smoke_engine.py`（GPU 2 隔离烟测）、`health-watchdog.py` | — |
| `engines/work/qwen4-bf16-20261204/` | 引擎生产冻结基线（独立 Git，tag `prod-20261209-e393e3b`） | **只读冻结** |
| `engine-decouple-dev/` | 引擎解耦与通用化开发 worktree（独立 Git） | [`engine-decouple-dev/AGENTS.md`](engine-decouple-dev/AGENTS.md) |

## 常用运维与验收命令
```bash
# 1. 全量对外接口契约验收（20 项：网关/前端/OpenAI/Anthropic/Face/TTS/Workspace）
/usr/bin/python3 /home/cloud/tools/verify_contract.py

# 2. 新编引擎二进制低显存隔离烟测（GPU 2 :8099，不动线上 GPU 0/1）
/usr/bin/python3 /home/cloud/tools/smoke_engine.py --exe /home/cloud/engine-decouple-dev/build/cuda-compile-q4lite/strata

# 3. 看门狗单轮自检（只读不重启）
/usr/bin/python3 /home/cloud/tools/health-watchdog.py --once --no-restart
```
