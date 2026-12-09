# 平台基础设施层规范（infra/AGENTS.md）

> 继承 `/home/cloud/PROJECT-AGENTS.md`。注：目录命名为 `infra/` 而非 `platform/`，避免与 Python 标准库 `platform` 重名冲突。

## 职责边界
- `infra/monitor/`：跨服务健康与指标采集（本机 Face、邻居 Pod、远端 Spark GPU、本机 `nvidia-smi`），与具体推理业务逻辑解耦。
- `deploy/`（保留原位以满足 PID1 重建自启）：`supervisord.conf`、`programs/*.conf`、`run-rag-proxy.sh`、`engines/active-a.env`。
- `tools/`：运维看门狗（`health-watchdog.py`）、全量接口契约测试（`verify_contract.py`）、引擎隔离烟测（`smoke_engine.py`）。

## 变更约束
- 监控采集线程绝不允许因单个外部服务超时而崩溃，所有外部探针必须带短超时并保留最近一次快照。
