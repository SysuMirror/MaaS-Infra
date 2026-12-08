#!/usr/bin/env python3
"""
通过 session ID 提取 Claude Code 会话，
输出面向 Agent 诊断的结构化 JSON。
配置根目录: /home/cloud/.claude
"""

import json
import sys
from pathlib import Path
from collections import Counter, OrderedDict, defaultdict
from datetime import datetime

CLAUDE_ROOT = Path("/home/cloud/.claude")
PROJECTS_DIR = CLAUDE_ROOT / "projects"


def find_session_files(session_id: str, include_subagents: bool = True) -> list[Path]:
    """在 projects/ 下递归查找以 <session-id>.jsonl 结尾的文件。

    include_subagents=True 时，一并返回 <session-id>/subagents/agent-*.jsonl
    （Claude Code 的子代理转录；它们与主会话的 uuid 链不连续，关联时以 tool_use_id 为准）。
    """
    if not PROJECTS_DIR.exists():
        raise FileNotFoundError(f"projects 目录不存在: {PROJECTS_DIR}")
    target = f"{session_id}.jsonl"
    matches = [p for p in PROJECTS_DIR.rglob("*.jsonl") if p.name == target]
    if not matches:
        # 兼容少数把 session id 放在子目录下的情况
        matches = [p for p in PROJECTS_DIR.rglob("*.jsonl") if session_id in p.parent.name]
    if include_subagents:
        extra = []
        for p in matches:
            sub = p.parent / p.stem / "subagents"
            if sub.is_dir():
                extra.extend(sorted(sub.glob("agent-*.jsonl")))
        matches = matches + extra
    return matches


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                records.append({
                    "_parse_error": True,
                    "_lineno": lineno,
                    "_raw": line[:500],
                })
    return records


def summarize_messages(records: list[dict]) -> list[dict]:
    """把原始记录整理成诊断友好的消息摘要。"""
    messages = []
    for rec in records:
        if rec.get("_parse_error"):
            messages.append({"type": "parse_error", **rec})
            continue

        msg = rec.get("message")
        role = rec.get("type") or (msg.get("role") if isinstance(msg, dict) else None)

        entry = {
            "uuid": rec.get("uuid"),
            "parentUuid": rec.get("parentUuid"),
            "role": role,
            "timestamp": rec.get("timestamp"),
        }

        if isinstance(msg, dict):
            # Claude Code 可能把同一条 assistant 响应按 content block 拆成多条记录
            # （thinking / text / tool_use 各一条），它们共享 message.id。
            entry["message_id"] = msg.get("id")
            content = msg.get("content")
            entry["stop_reason"] = msg.get("stop_reason")
            entry["stop_sequence"] = msg.get("stop_sequence")
            entry["model"] = msg.get("model")
            entry["usage"] = msg.get("usage")

            if isinstance(content, list):
                text_parts, tool_uses, tool_results, thinking = [], [], [], []
                for block in content:
                    btype = block.get("type")
                    if btype == "text":
                        text_parts.append(block.get("text", ""))
                    elif btype in ("tool_use", "server_tool_use"):
                        tool_uses.append({
                            "name": block.get("name"),
                            "id": block.get("id"),
                            "input": block.get("input"),
                        })
                    elif btype == "tool_result":
                        tool_results.append({
                            "tool_use_id": block.get("tool_use_id"),
                            "is_error": block.get("is_error", False),
                            "content": str(block.get("content", ""))[:1000],
                        })
                    elif btype in ("thinking", "redacted_thinking"):
                        thinking.append({"type": btype})
                if text_parts:
                    entry["text"] = "\n".join(text_parts)
                if tool_uses:
                    entry["tool_uses"] = tool_uses
                if tool_results:
                    entry["tool_results"] = tool_results
                if thinking:
                    entry["thinking"] = thinking
            elif isinstance(content, str):
                entry["text"] = content

        if "error" in rec:
            entry["error"] = rec["error"]
        if "isSidechain" in rec:
            entry["isSidechain"] = rec["isSidechain"]
        if rec.get("type") == "system":
            entry["system_subtype"] = rec.get("subtype")
            entry["system_content"] = rec.get("content")

        messages.append(entry)
    return messages


def detect_early_stops(messages: list[dict]) -> list[dict]:
    """
    标记疑似早停 / API 异常的助手消息。
    关注: stop_reason 为 null / max_tokens / refusal，
    或最后一条助手消息为 tool_use 但后续没有 continuation。
    """
    anomalies = []
    assistant_indices = [
        i for i, m in enumerate(messages) if m.get("role") == "assistant"
    ]

    for i in assistant_indices:
        m = messages[i]
        stop = m.get("stop_reason")

        if stop is None:
            anomalies.append({
                "index": i,
                "uuid": m.get("uuid"),
                "pattern": "stop_reason_null",
                "note": "stop_reason 为 null，可能流式响应未正常收到停止信号",
            })
        elif stop == "max_tokens":
            anomalies.append({
                "index": i,
                "uuid": m.get("uuid"),
                "pattern": "max_tokens",
                "note": "因 max_tokens 截断，响应被提前切断",
            })
        elif stop == "refusal":
            anomalies.append({
                "index": i,
                "uuid": m.get("uuid"),
                "pattern": "refusal",
                "note": "模型拒绝继续生成",
            })
        elif stop == "tool_use":
            # 如果这是最后一条助手消息，且之后没有工具结果/继续，标记
            if i == assistant_indices[-1]:
                has_later_tool_result = any(
                    j > i and messages[j].get("tool_results")
                    for j in range(i + 1, len(messages))
                )
                if not has_later_tool_result:
                    anomalies.append({
                        "index": i,
                        "uuid": m.get("uuid"),
                        "pattern": "tool_use_without_continuation",
                        "note": "最后一条助手消息 stop_reason=tool_use，但没有后续工具结果或继续调用，疑似早停",
                    })
    return anomalies


def detect_thinking_only(messages: list[dict]) -> list[dict]:
    """标记“只有 thinking、没有正文/工具调用”的助手响应（end_turn 早停）。

    为什么不能逐条判断：Claude Code 会把同一条 assistant 响应的多个 content block
    （thinking / text / tool_use）拆成多条 JSONL 记录，它们共享 message.id。
    只看到一条 thinking 记录就报警会把正常响应误判；必须先按 message.id 聚合。
    """
    groups: "OrderedDict[str, dict]" = OrderedDict()
    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        mid = m.get("message_id") or m.get("uuid") or f"index-{i}"
        g = groups.setdefault(mid, {
            "indices": [], "thinking": False, "text": False,
            "tool": False, "stop_reason": None,
        })
        g["indices"].append(i)
        if m.get("thinking"):
            g["thinking"] = True
        if m.get("text"):
            g["text"] = True
        if m.get("tool_uses"):
            g["tool"] = True
        if m.get("stop_reason") is not None:
            g["stop_reason"] = m["stop_reason"]

    anomalies = []
    for mid, g in groups.items():
        if g["thinking"] and not g["text"] and not g["tool"] and \
                g["stop_reason"] in ("end_turn", "stop", None):
            anomalies.append({
                "index": g["indices"][0],
                "indices": g["indices"],
                "uuid": messages[g["indices"][0]].get("uuid"),
                "message_id": mid,
                "pattern": "thinking_only_end_turn",
                "note": "整条助手响应只有 thinking，没有 text/tool_use，stop_reason="
                        f"{g['stop_reason']}；客户端通常报“没有可见输出”并自动续写。"
                        "常见根因：prompt/工具结果里的 <|endoftext|>/<|im_end|> 字面量被模型复述，"
                        "引擎当成 EOS 提前停止。",
            })
    return anomalies


def build_structured_output(session_id: str, file_paths: list[Path]) -> dict:
    all_records = []
    per_file = []
    for p in file_paths:
        recs = read_jsonl(p)
        per_file.append({"path": str(p), "record_count": len(recs)})
        all_records.extend(recs)

    messages = summarize_messages(all_records)
    anomalies = detect_early_stops(messages) + detect_thinking_only(messages)

    # 统计
    role_counter = Counter(m.get("role") for m in messages if m.get("role"))
    stop_counter = Counter(
        m.get("stop_reason") for m in messages
        if m.get("role") == "assistant"
    )
    tool_counter = Counter()
    error_tool_results = []
    for m in messages:
        for tu in m.get("tool_uses", []):
            tool_counter[tu.get("name")] += 1
        for tr in m.get("tool_results", []):
            if tr.get("is_error"):
                error_tool_results.append(tr)

    first_ts = next((m.get("timestamp") for m in messages if m.get("timestamp")), None)
    last_ts = next(
        (m.get("timestamp") for m in reversed(messages) if m.get("timestamp")), None
    )

    return {
        "session_id": session_id,
        "source_files": per_file,
        "meta": {
            "total_records": len(all_records),
            "message_count": len(messages),
            "first_timestamp": first_ts,
            "last_timestamp": last_ts,
            "role_distribution": dict(role_counter),
            "assistant_stop_reason_distribution": dict(stop_counter),
            "assistant_thinking_only_count": sum(
                1 for a in anomalies if a.get("pattern") == "thinking_only_end_turn"
            ),
            "tool_call_counts": dict(tool_counter),
            "tool_error_count": len(error_tool_results),
        },
        "early_stop_anomalies": anomalies,
        "tool_errors": error_tool_results[:20],  # 只带前 20 条，避免过大
        "messages": messages,
    }


def main():
    args = sys.argv[1:]
    if not args:
        print("用法: python extract_claude_session.py <session-id> [--compact] "
              "[--no-subagents] [--output FILE]", file=sys.stderr)
        sys.exit(1)

    session_id = args[0]
    compact = "--compact" in args
    include_subagents = "--no-subagents" not in args
    output = None
    if "--output" in args:
        i = args.index("--output")
        if i + 1 < len(args):
            output = args[i + 1]

    try:
        files = find_session_files(session_id, include_subagents=include_subagents)
    except FileNotFoundError as e:
        print(json.dumps({"error": str(e), "session_id": session_id}, ensure_ascii=False))
        sys.exit(1)

    if not files:
        print(json.dumps({
            "error": "未找到该 session id 对应的 JSONL 文件",
            "session_id": session_id,
            "searched_root": str(PROJECTS_DIR),
        }, ensure_ascii=False))
        sys.exit(1)

    result = build_structured_output(session_id, files)

    if compact:
        # 精简模式：去掉 messages 的完整列表，只保留诊断需要的摘要
        result.pop("messages", None)
        result["_note"] = "compact 模式已省略逐条 messages，仅保留 meta / anomalies / tool_errors"

    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if output:
        Path(output).write_text(payload + "\n", encoding="utf-8")
        print(f"wrote {output}", file=sys.stderr)
    else:
        print(payload)


if __name__ == "__main__":
    main()