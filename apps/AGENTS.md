# Apps 非推理应用层规范（apps/AGENTS.md）
- 继承 `/home/cloud/PROJECT-AGENTS.md`。
- 本层涵盖在线代码沙盒（`/home/cloud/sandbox/`）、用户工作空间（`/home/cloud/workspaces/`）、在线 LLM 实验课（`/home/cloud/llm-study-lab/` + `/home/cloud/llm-lab/.venv/`）与服务端 Agent Runner（`/home/cloud/logs/agent-runs/`）。
- 铁律：应用层故障或资源打满严禁拖垮 `:8080` 网关或 `:8093` LLM 引擎；代码执行必须带资源限额与超时。
