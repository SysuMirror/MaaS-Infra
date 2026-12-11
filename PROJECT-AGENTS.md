# SSE-Strata 项目工程规范与 Agent 协作总纲（PROJECT-AGENTS.md）

> **所有进入本仓库的 AI Agent（Claude / Codex / CodeGeeX / Antigravity / Qwen 等）与开发者，在动手修改任何代码、配置或进程前，必须先通读本文件。**  
> 平台底层容器规范见只读软链 `/shared/README.md`（切勿删除或覆盖 `~/AGENTS.md` / `~/CLAUDE.md` 对它的软链）。

---

## 1. 硬件与平台硬约束

| 项目 | 事实与硬规则 |
|---|---|
| 运行载体 | YatTerra K3s Pod，**3× RTX 4090 D (24GB)**、216 GiB RAM、32 核 CPU 配额 |
| GPU 分工 | **GPU 0 + GPU 1**：线上 Qwen4-35B 双卡 layer-split；**GPU 2**：`face-service` + 在线 Lab + 同宿主机其他租户（共享 CUDA MPS，动 GPU 2 前先查 `nvidia-smi` 和 `/shared/pressure/pressure.json`） |
| 磁盘分层 | `/home/cloud` = **持久化 HDD**（15T，放代码/配置/日志）；`/data` = 固定配额 HDD（79G）；`/shared` = 只读共享权重盘；`/` `/tmp` = **SSD 但 Pod 重建清空** |
| 公网端口 | 唯一公网出口 **`0.0.0.0:8080`**（外层 frps/nginx 反代至 `ssemarket.cn:23034` / `ai.ssemarket.cn`） |
| Pod 重建自启 | PID 1 固定校验 `~/deploy/supervisord.pid` 并启动 `supervisord -c ~/deploy/supervisord.conf`。**严禁移动 `~/deploy/supervisord.conf`、`supervisor.sock`、`supervisord.pid`、`deploy/programs/*.conf`、`deploy/logs/`** |

---

## 2. 架构分层与目录所有权（禁止跨层乱塞）

本系统按 **“薄网关 + 分模态 MaaS Infra 层 + 非推理应用层”** 演进，各层职责严格隔离：

```text
[对外统一入口 :8080]  rag-proxy（演进目标：platform/gateway 薄网关）
  ├─ /v1/*, /, /web/* ──► [MaaS-LLM 层] maas/llm/runtime/serve/server.py (:8093) ──► strata --serve + strata-vision
  ├─ /face/*          ──► [MaaS-Vision 层] face-service (:8095, ONNX Runtime)
  ├─ /tts/*           ──► [MaaS-TTS 层] tts-tunnel (:9882) / Voice Studio
  ├─ /spark/*         ──► [外部集群代理] spark.ssemarket.cn
  └─ /workspace/*, /tool/*, /agent/* ──► [Apps 层] sandbox + llm-study-lab + workspaces
```

### 当前目录所有权与不可误删白名单
- **受管部署中枢**：`/home/cloud/deploy/`（`supervisord.conf`、`programs/*.conf`、`engines/active-a.env`）
- **不可变发布层（生产唯一允许运行的二进制来源）**：`/home/cloud/maas/llm/releases/<version>/`（自包含 `strata` + `strata-vision` + `BUILD.json` + `RELEASE.json`）与 `releases/current` 软链；受管配置档案放 `/home/cloud/maas/llm/profiles/`。
- **网关与业务中间件**：`/home/cloud/platform/gateway/runtime/`（已完成第一阶段瘦身：5,730 → 2,106 行（-63.2%），TTS/Vision/Monitor/Workspace/KB/Agent/Tools 均已抽离至 `maas/`、`infra/`、`apps/` 且由 `BackendRegistry` 统一路由；禁止再往单文件堆无关功能；临时 `.bak` 一律放 `/home/cloud/archive/`）
- **历史归档目录**：`/home/cloud/archive/legacy-20261210/`（含完整恢复清单 `ARCHIVE-MANIFEST.md`；`book/` 已迁至 `docs/book/`）
- **推理适配壳与前端**：`/home/cloud/maas/llm/runtime/serve/`（`server.py` + `web/` + `webapp/`）与 `/home/cloud/maas/llm/runtime/.venv/`；注意 `/home/cloud/maas/llm/runtime/` 内的 `build/`、`engine/`、`src/` 属历史旧引擎遗迹，**不是现产引擎源码**。
- **引擎独立 Git 仓库（双 Worktree）**：
  - 引擎源码仓库：`/home/cloud/maas/llm/engines/strata/dev/`（独立完整 Git 仓库，含基线 tag `prod-20261209-e393e3b` @ `e393e3bbf`，out-of-tree 构建目录 `engines/strata/build/`；旧 `baseline/` 已归档至 `/home/cloud/archive/strata-baseline-20261210/`）
  - 解耦/新特性开发：`/home/cloud/maas/llm/engines/strata/dev/`（分支 `feat/layer-split-concurrent-admit`，独立 `git worktree`）。
- **容易误删的运行期强依赖**：
  - `/home/cloud/apps/workspace/runtime/sandbox/`（`rag_proxy.py` 在线代码沙盒硬依赖 `sandbox/run` 与 `sandbox/img/venv/bin/python`）
  - `/home/cloud/apps/workspace/runtime/llm-study-lab/` 与 `/home/cloud/apps/workspace/runtime/llm-lab/.venv/bin/python`（`rag_proxy.py` Lab 模块硬依赖）
  - `/home/cloud/workspaces/`、`logs/infer.db`、`logs/infer-segs/`、`logs/chats/`、`logs/agent-runs/`、`logs/watchdog/`
  - `/home/cloud/data/strata/models/Qwen4-35B-A3B/{iq4nl-down,iq3,profile}` 与 `/shared/weights/qwen4-35b-a3b-GGUF/`

---

## 3. 引擎通用化与新模型扩展原则（一般性 vs 特殊性）

在 `strata` C++/CUDA 引擎及 LLM MaaS 层演进中，必须遵守以下边界：

1. **外层多后端兼容（Day-1 快速接入）**：LLM 路由层对外保持 OpenAI/Anthropic 协议与模型名稳定；显存装得下的标准新模型优先通过标准后端（如 vLLM/SGLang）快速接入，超大 MoE/1M 长上下文走 Strata。
2. **内层三层分离（Strata 引擎）**：
   - **Model-Agnostic Core（一般性）**：协议分发、`ServeEngine` 调度状态、Paged Host/Device KV Pool、COW 与内容寻址前缀缓存（APC）、会话停车检查点、MoE 自动切层与三级专家缓存、投机解码 Verify 通用框架。**换模型不改 Core。**
   - **Quant & Kernel Registry（半通用 + 专用加速）**：所有算子必须提供**通用兜底实现**；针对特定模型/显卡架构的融合 CUDA 算子（如 Qwen4 的 `fused_gdn`/`fused_gr`/`moe_fused_iq`、DeepSeek 的 MLA）以可选 Fast-Path 注册进 Registry，且**必须附带 Reference Parity 数值校验单测**。
   - **Model Plugin（特殊性，`models/<family>/`）**：逐步解除编译期 `-DSTRATA_GEOMETRY` 写死，改为运行时 `ModelSpec + WeightLoader + ForwardGraph + Optional Fused Kernels`。

---

## 4. 生产与发布铁律（违者易致线上事故）

1. **严禁原地编译覆盖生产二进制**：`health-watchdog` 每 15s 巡检，引擎停滞会自动 `supervisorctl restart strata-a`。如果直接编译覆盖生产正在指向的路径，看门狗重启就会把未验证二进制拉上线（2026-12-09 11:12 事故教训）。**一切发布必须走不可变目录 `maas/llm/releases/<ver>/` + 软链切换。**
2. **编译绿 ≠ 可上线（双门禁）**：
   - 任何引擎改动必须先在隔离环境验证 **加载成功 + 算术/多轮/并发 parity**；
   - 任何服务/网关/配置切换前后，必须执行 **`/usr/bin/python3 /home/cloud/tools/verify_contract.py`**，确认 20/20 全量对外契约全绿；全平台一键总验命令：`/home/cloud/maas/llm/runtime/.venv/bin/python /home/cloud/tools/run_all_tests.py`（覆盖 18 套 Python 单测 + 多后端 E2E + 13 套 C++ CTest + 20/20 现网契约）。
3. **计划内重启前必须先停看门狗**：切换 `strata-a` 前先 `supervisorctl stop health-watchdog`，切完并跑绿 `verify_contract.py` 后立即 `start health-watchdog`。
4. **先备份再动大手术**：大改动前快照存入 `/home/cloud/archive/snapshots/<date>/`（已 gitignore）并同步脱敏备份到 MinIO 桶 `qwen-3.8-flash`（凭证 `~/.minio.env`，用系统 `/usr/bin/python3`）。
5. **密钥零泄露**：API key、`.minio.env`、`.session-secret`、`secrets/`、`deploy/engines/profiles/` 绝不进入 Git、文档、日志或脱敏 MinIO 包。
6. **Git 与协作规范**：
   - **禁止覆盖共享机全局 `~/.gitconfig`**；提交个人改动时显式传 `git -c user.name=... -c user.email=... commit`；
   - 引擎仓 `upstream/main` 是无父提交的上游全量快照，**严禁 `git merge` 或 `cherry-pick` 进 fork**；
   - 每次有意义的里程碑，执行 `~/bin/note --agent "一句话总结"`（北京时间）并按需更新 `~/docs/notes/agent-qa.md`。

---

## 5. 子域规范与专项手册索引
- 基础设施与监控：`platform/AGENTS.md`（注：用 `infra/` 避免与 Python 标准库 `platform` 冲突）
- 入口网关：`rag-proxy/AGENTS.md`
- MaaS-LLM 层：`maas/llm/AGENTS.md`（多后端注册表：`maas/llm/backends/registry.py`）
- MaaS-TTS 层：`maas/tts/AGENTS.md`
- MaaS-Vision 层：`maas/vision/AGENTS.md`
- Apps 应用层：`apps/AGENTS.md`
- C++ 引擎解耦开发：`maas/llm/engines/strata/dev/AGENTS.md`
- **新模型接入与算子加速标准手册**：`docs/MODEL-ONBOARDING-SOP.md`

## Latest Engine & Adapter Architecture (2026-12-10, `qwen4-feb79b860`)
- Active immutable release: `/home/cloud/maas/llm/releases/current -> qwen4-feb79b860` (instant atomic rollbacks preserved: `qwen4-32b2d16ba`, `qwen4-795934208`, `qwen4-e393e3bbf`).
- Modular Strata serve adapter lives in `/home/cloud/maas/llm/adapters/strata_serve/` (with `maas/llm/runtime/serve/server.py` kept as thin re-export entrypoint).
- Full platform gate (`python3 /home/cloud/tools/run_all_tests.py`) runs **19 Python unit suites + 6-check multi-backend E2E + 17 C++ CTests + `strata --plugins` + 20/20 live contract**.

## Round 11 Software Ceiling Breakthroughs (2026-12-10)
- Live Engine Release: `/home/cloud/maas/llm/releases/current -> qwen4-2210001d3` (rollback: `qwen4-fb7e89a98`, `qwen4-1b9de87c7`).
- Gateway (`:8080`): in-memory `StaticAssetCache` (`static_cache.py`) + pre-warmed `ThreadPoolExecutor` + `TCP_NODELAY` (`http_server.py`) + `/health` & `/v1/status` micro-caches -> Keep-Alive `1,222–1,703 QPS`, C3 fresh-TCP under 8-slot load `278 -> 413–726 QPS`.
- Engine (`:8093`): true refcounted Paged KV CoW (`STRATA_KV_PAGED_COW=1`) + conditional dual-GPU stage sync -> 1M `copy_to_slot` `8–10.7s -> 23.8–47.5ms`, simultaneous `2x 1M` in-flight, C2 sustained decode `192.2 -> 265.6 tok/s` (`+38.2%`), 100% deterministic quality parity.
