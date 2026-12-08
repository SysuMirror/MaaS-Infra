---
name: claude-session-inspector
description: 通过 session ID 从 /home/cloud/.claude 提取 Claude Code 会话转录，输出结构化 JSON，用于诊断早停、API 异常、工具调用失败等问题。当用户提供 Claude Code 会话 ID（UUID）并要求分析该会话、排查回答中断、stop_reason 异常、工具无响应或 API 接入问题时使用。
---

# Claude Session Inspector

## 用途

给定 Claude Code 的 session ID，定位 `/home/cloud/.claude/projects/` 下的 JSONL 转录文件，
解析并输出**结构化、可直接喂给 Agent 的诊断数据**。重点覆盖：

- 早停（stop_reason 为 null / max_tokens / refusal，或 tool_use 后无 continuation）
- API 接入问题（system 记录中的 error、usage 异常）
- 工具调用失败（tool_result 的 is_error）

## 何时使用

满足任一条件时调用本 skill：

1. 用户给出一个 session ID（形如 `a1b2c3d4-...`），要求分析该会话。
2. 用户描述"回答到一半停了""工具调用后没反应""上下文被截断"等现象，且能提供 session ID。
3. 需要把某次会话整理成 JSON，交给其他 agent 做二次分析。
4. 需要统计某会话的 token 用量、工具调用分布、stop_reason 分布。

不要在仅有"Claude 报错"但无 session ID 时强行调用；先请用户提供 ID。

## 前置条件

- 转录根目录：`/home/cloud/.claude`
- 会话文件路径：`/home/cloud/.claude/projects/<encoded-cwd>/<session-id>.jsonl`
  - `<encoded-cwd>` 是启动目录，所有非字母数字字符替换为 `-`
- 子代理转录：`/home/cloud/.claude/projects/<encoded-cwd>/<session-id>/subagents/agent-*.jsonl`（存在则一并读取）
- Python 3.8+，仅使用标准库

## 工作流

1. 从用户输入中确认 session ID（完整 UUID，或至少 8 位前缀；若用户只给前缀，先 `find` 补全）。
2. 运行脚本：
   `python3 scripts/extract_claude_session.py <session-id> --output /tmp/session.json`
   - 会话较长或只需诊断摘要时加 `--compact`
   - 不需要子代理转录时加 `--no-subagents`（默认会读 `<session-id>/subagents/agent-*.jsonl`）
3. **先读 `meta` 和 `early_stop_anomalies`**，形成初步判断（见下方"诊断配方"）。
4. 再按需从 `messages` 中定位具体轮次（用 anomaly 里的 `index` / `uuid` / `file`）。
5. 向用户汇报时，必须引用具体证据：`stop_reason` 值、`uuid`、所在文件、工具名。

## 输出结构

| 字段 | 内容 |
|---|---|
| `session_id` | 会话标识 |
| `source_files` | 实际读取的文件及记录数（含子代理） |
| `meta.message_count` | 消息总数 |
| `meta.first/last_timestamp` | 会话时间范围 |
| `meta.role_distribution` | user / assistant / system 分布 |
| `meta.assistant_stop_reason_distribution` | **早停诊断核心**：各 stop_reason 计数 |
| `meta.assistant_thinking_only_count` | **只有 thinking、没有正文/工具调用**的助手响应数（按 `message.id` 聚合后判断） |
| `meta.tool_call_counts` | 各工具调用次数 |
| `meta.tool_error_count` | 工具返回错误次数 |
| `meta.usage_totals` | input / output / cache token 汇总 |
| `early_stop_anomalies` | 异常列表，每条含 `index`、`uuid`、`file`、`pattern`、`note` |
| `tool_errors` | 前 20 条工具错误（`is_error: true`） |
| `messages` | 逐条消息摘要（`--compact` 时省略） |

## stop_reason 语义对照

| 值 | 含义 | 是否异常 |
|---|---|---|
| `end_turn` | 正常结束 | 否（但 **thinking-only + end_turn** 是异常，见下） |
| `tool_use` | 正常，等待工具结果 | 否（除非是最后一条且无后续） |
| `stop_sequence` | 命中停止序列 | 视配置而定 |
| `max_tokens` | 达到输出上限被截断 | **是** |
| `pause_turn` | 服务器工具暂停 | 否 |
| `refusal` | 模型拒绝 | **是** |
| `null` / 缺失 | 未收到停止信号 | **是** |

## 诊断配方

### 1. 早停

- 看 `meta.assistant_stop_reason_distribution`：出现 `max_tokens` / `null` / `refusal` 即异常。
- 看 `early_stop_anomalies`：
  - `stop_reason_null` → 流式响应中断，多为网络或 API 网关问题
  - `max_tokens` → 输出被截断，建议调大 max_tokens 或拆分任务
  - `tool_use_without_continuation` → 最后一条助手消息在调用工具后没有后续，常见于客户端崩溃、权限拒绝、工具进程被杀
  - `thinking_only_end_turn` → **整条响应只有 thinking，没有正文/工具调用**；客户端通常报
    “没有可见输出”并自动续写。重点检查 prompt / tool result 里是否含
    `<|endoftext|>`、`<|im_end|>` 等特殊 token 字面量（本地模型会把它当 EOS 提前停止）。
- 结合 `messages[index-1]` 看触发点上下文。
- **注意**：Claude Code 会把同一条 assistant 响应的多个 content block（thinking/text/tool_use）
  拆成多条 JSONL 记录，它们共享 `message.id`；脚本已按 `message.id` 聚合后再判断，
  不要只看单条记录就下结论。

### 2. API 接入问题

- 扫描 `messages` 中 `role == "system"` 且带 `error` 或 `system_subtype` 含 `error` 的条目。
- 看 `meta.usage_totals`：`output_tokens` 长期贴近上限 → 截断风险；`input_tokens` 异常大 → 上下文超限。
- 若 `source_files` 中存在 `_parse_error` 记录 → JSONL 写入被中断，通常是进程异常退出。

### 3. 工具调用失败

- 看 `meta.tool_error_count` 与 `tool_errors` 列表。
- 用 `tool_use_id` 反查 `messages` 中对应的 `tool_uses`，拿到工具名和入参。

### 4. 会话找不到

- 脚本返回 `error: 未找到该 session id 对应的 JSONL 文件` 时，执行：
  `find /home/cloud/.claude/projects -name "<id-prefix>*.jsonl"`
- 仍找不到则可能：会话属于其他用户、已被清理、或 ID 拼写错误。

## 注意事项

- 不要把完整 `messages` 原样贴给用户，按需摘取。
- 子代理转录的 `uuid` 链与主会话不连续，跨文件关联时以 `tool_use_id` 为准。
- 输出可能包含用户代码与路径，外发前提醒用户脱敏。
- 脚本只读，不会修改 `/home/cloud/.claude` 下任何文件。