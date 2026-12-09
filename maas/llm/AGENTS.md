# MaaS-LLM 层开发与发布规范（maas/llm/AGENTS.md）

> 继承 `/home/cloud/PROJECT-AGENTS.md`。本目录负责所有大语言模型与多模态（LLM/VLM）的推理发布、配置档案与引擎适配。

## 目录结构
- `releases/<version>/`：**不可变发布目录**（自包含 `strata`、`strata-vision`、`BUILD.json`、`RELEASE.json`，二进制权限 `555` 防误覆盖）；生产只认软链 `releases/current`。
- `profiles/`：受管运行配置（实际 `*.json` 含 API key，已 gitignore，`chmod 600`；仓库仅追踪脱敏模板 `*.example.json`）。
- 引擎源码位于独立 Git 仓库：
  - 冻结基线：`/home/cloud/engines/work/qwen4-bf16-20261204/`（tag `prod-20261209-e393e3b`）
  - 开发 worktree：`/home/cloud/engine-decouple-dev/`

## 标准发布与回滚 SOP
1. **发布新版本**：
   - 在独立 worktree 编译并通过隔离环境加载 + 推理 + 并发 parity 测试；
   - 打包进新目录 `releases/<new-ver>/`（复制 `strata` + `strata-vision` + 写 `BUILD.json` & `RELEASE.json`，`chmod 555`）；
   - 停看门狗：`supervisorctl -c ~/deploy/supervisord.conf stop health-watchdog`；
   - 原子切软链：`ln -sfn <new-ver> /home/cloud/maas/llm/releases/current`；
   - 重启引擎：`supervisorctl -c ~/deploy/supervisord.conf restart strata-a`；
   - 跑全量契约门禁：`/usr/bin/python3 /home/cloud/tools/verify_contract.py`（必须 20/20 PASS）；
   - 恢复看门狗：`supervisorctl -c ~/deploy/supervisord.conf start health-watchdog`。
2. **秒级回滚**：
   - `ln -sfn qwen4-e393e3bbf /home/cloud/maas/llm/releases/current` → 重启 `strata-a` → 复跑 `verify_contract.py`。
