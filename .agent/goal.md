# 项目目标与入口（GOAL）

> **新同学 / 新 Agent 第一步**：先读 **`/home/cloud/PROJECT-AGENTS.md`**（全仓权威架构、目录所有权、生产发布红线与协作规范）以及只读平台规范 `/shared/README.md`。

## 一句话目标
在 3×RTX 4090 D 固定 GPU 容器上，通过**分模态 MaaS/Infra 分层架构**与**自研通用化 Strata 推理引擎**，对外提供 100% 稳定兼容、多用户并行、1M 级长上下文的 AI 服务平台（公网唯一入口 `:8080`）。

## 当前主线（2026-12-10 更新）
1. **稳定基建与不可变发布**：`maas/llm/releases/<ver>/` + `current` 软链彻底隔离开发与生产；所有切换由 `/home/cloud/tools/verify_contract.py` 全接口契约门禁守护。
2. **分模态解耦**：薄网关（`:8080`）+ LLM MaaS（`:8093`，支持 Strata/vLLM 多后端扩展）+ Vision（`face-service :8095`）+ TTS + Apps（`sandbox`/`lab`）。
3. **Strata 引擎通用化重构**（在独立 worktree `/home/cloud/engine-decouple-dev` 进行）：先修 `8309a94` 加载 Hang 并补自动烟测 → `ServeEngine` 状态收编 → 拆 Model-Agnostic Core + Quant/Kernel Registry + Model Plugin。

## 关键入口
- 工程规范总纲：`/home/cloud/PROJECT-AGENTS.md`
- 全量契约测试：`/usr/bin/python3 /home/cloud/tools/verify_contract.py`
- 工作日志：`~/bin/note --agent "..."` → `~/docs/notes/notes.jsonl`
- 历史问答库：`~/docs/notes/agent-qa.md`
