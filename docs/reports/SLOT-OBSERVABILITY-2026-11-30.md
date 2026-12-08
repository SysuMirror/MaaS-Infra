# 逐槽可观测性（serve 层）：实现与验证

> 日期：2026-11-30（北京）
> 对应：`~/.agent/goal.md` 主线②前置工作「补可观测性」；11-30 事故复盘 P1-4。
> 状态：**已上线**（2026-12-01 13:11–13:36：两条 lane 重启 + rag-proxy 重启）。实测两条 lane 的 `/slots` 各返回 4 槽，普道当时 `waiting=16`、`ctl_holder.phase=admit` 可直接看到。

## 1. 为什么做

引擎的状态模型是**单路**的：`GET /slots` 永远只返回 1 个槽，`/v1/status` 的 `in_flight` 是聚合数。
11-30 入口不可用时，现场只能看到“请求在等”，看不到：

- 4 个批槽里哪个槽在跑、哪个槽卡住；
- 卡住的槽在 prefill 还是 decode、prompt 多大、最后一行输出是多久前；
- 谁占着控制行（一次只准一个请求读提示词），几个请求在排队。

这三类信息恰好是定位 prefill 停摆与并发退化的最小集合。本次先补 **serve 侧**（只改 Python，不动引擎二进制）。

## 2. 实现

文件：`Strata/serve/server.py`

| 位置 | 内容 |
|---|---|
| `StrataEngine.__init__` | 新增 `slot_info[]`（逐槽快照）、`ctl_holder`（控制行持有者）、`_req_seq`（请求序号，重启后继续递增） |
| `_control()` | 新增 `on_line` 回调（可观测性异常不能影响请求）；静默超时复用了 `#481` 的 `silence_s` |
| `generate_batched()` | 槽分配时登记 `request/started/prompt_tokens/phase`；`BT` 每 token 更新 `generated/first_token/last_at`；`PP` 行更新 `phase=prefill`；BDONE/释放时清空 |
| `slots_status()` | 生成逐槽视图；`elapsed_s`（已服务时长）、`idle_s`（距最后一行输出）在读取时计算 |
| `GET /slots` | 批处理引擎返回**逐槽数组**（llama.cpp 兼容字段 `id`/`n_ctx`/`is_processing` + 新字段）；`batch=0` 保持旧行为 |
| `GET /v1/status` | `concurrency` 增加 `waiting` / `slots[]` / `ctl_holder`（纯增量，老客户端不受影响） |
| `rag-proxy/rag_proxy.py` | `GET /concurrency` 的每条 lane 透传 `slots` / `waiting` / `ctl_holder`（前端 Monitor 页可直接用；老引擎字段为 None） |

### 字段

`slots[]`（每个槽一条）：

| 字段 | 含义 |
|---|---|
| `id` / `busy` / `is_processing` / `n_ctx` | 槽号、是否占用、上下文窗口（llama.cpp 兼容） |
| `request` | serve 侧请求序号（与 `ctl_holder.request` 对得上） |
| `phase` | `admit`（已分配槽）→ `prefill`（读提示词）→ `decoding`（出 token） |
| `prompt_tokens` / `generated` | 提示词 token 数 / 已生成 token 数 |
| `first_token` / `started` | 首 token 时间戳 / 请求开始时间戳 |
| `elapsed_s` / `idle_s` | 已服务时长 / 距最后一行输出的秒数 |
| `last_at` | 最后活动时间戳（控制行或 token） |

`waiting`：等 `ctl` 的请求数；`ctl_holder`：当前读提示词/准入的请求（`request/phase/prompt_tokens/started/elapsed_s/last_at`）。

### 兼容与回滚

- `batch=0` 的引擎、以及测试替身（没有 `slot_cv` 的对象）走旧的单槽视图；
- 所有改动是新增字段/新增回调，不改既有字段语义；回滚 = 回退 `server.py` 并重启。

## 3. 验证（2026-11-30，离线）

| 测试 | 结果 |
|---|---|
| `serve/test_slots.py`（新增） | 3/3 OK：槽形状、慢 prefill 的 `idle_s`、`ctl_holder` |
| `serve/test_silence.py`（11-30 新增） | 3/3 OK |
| `serve/test_batch.py` | 5/5 OK |
| `serve/test_lifecycle.py` | 8/8 OK |
| `serve/test_server.py` | 132 例，1 例失败：断言 `"web/app.js"`，实际 index.html 引用 `app-Cd39q_jt.js`（**与本次无关的旧前端断言**） |
| `serve/test_monitor.py` | 7 例，1 例失败：`serve/web/monitor.html` 已不存在（同上，旧前端） |

> 前两条既有失败不影响本改动；它们会在前端/测试清理时一起处理。

## 4. 生效与用法

2026-12-01 13:11–13:36 已完成：两条 lane 重启（serve 侧生效）+ `rag-proxy` 重启（透传生效，秒级闪断）。直连某条道查看：

```bash
KEY=$(cat ~/logs/strata-api-key.txt)
curl -s http://127.0.0.1:8092/slots -H "Authorization: Bearer $KEY" | python3 -m json.tool
curl -s http://127.0.0.1:8092/v1/status -H "Authorization: Bearer $KEY" | \
  python3 -c 'import json,sys; d=json.load(sys.stdin); print(json.dumps(d["concurrency"], ensure_ascii=False, indent=2))'
```

判读：

- 某槽 `phase=prefill` 且 `idle_s` 持续增大 → 该槽读提示词停滞（11-30 的形态）；
- `waiting` 增长且 `ctl_holder.elapsed_s` 很大 → 控制行被一个慢请求占住；
- 所有槽 `busy=false` 但 `waiting>0` → 准入/调度问题，不是引擎计算慢。

## 5. 仍未覆盖（下一步）

- 批槽 MTP 链状态、逐槽/逐层专家命中率、会话停车驱逐：仍是**引擎侧**盲区，需要改引擎并重启；
- 网关 `/concurrency` 尚未透传 `slots`（前端监控页要展示需要再加一层）；
- `idle_s` 只在控制行/token 到达时更新；引擎内部窗口卡住但仍在打日志时不会体现——需要引擎侧 `progress` 导出。

*验证命令与结果均为 2026-11-30 18:5x 北京时间的离线单测；线上生效以 23:00 重启后的 `/slots` 实测为准。*