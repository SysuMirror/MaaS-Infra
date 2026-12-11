# Qwen4-35B-A3B 推理服务调用文档

OpenAI 兼容 API。模型 `qwen4-35ba3b`，1M 上下文，支持多模态（看图）、工具调用、思考（reasoning）。

## 1. 基本信息

| 项 | 值 |
|---|---|
| Base URL | `https://ai.ssemarket.cn/v1`（备用入口 `https://ssemarket.cn:23034/v1`） |
| Model | `qwen4-35ba3b` |
| 鉴权 | `Authorization: Bearer <API_KEY>` 或 `x-api-key: <API_KEY>` |
| API_KEY | 本 Pod 上 `cat ~/logs/strata-api-key.txt` 取（**别写进代码/git/文档**） |
| 路径 | `/chat/completions`（OpenAI）、`/messages`（Anthropic）、`/models` |

> **注意带 `/v1`**：`https://ai.ssemarket.cn/chat/completions`（缺 /v1）会 404。

## 2. 参数建议（思考模型）

- `temperature=0.6`、`top_p=0.95`、`top_k=20`（Qwen 官方思考采样，**别用 0/greedy**，会循环）。
- `max_tokens` 给足 **≥8192**（含思考）；否则全花在 reasoning 上、`content` 为空。
- `top_k` OpenAI 标准没有：用 `extra_body={"top_k":20}`（SDK）或直接放 JSON。
- 思考等级：`reasoning_effort`: `"high"`/`"xhigh"`/`"max"`（默认最深）；`"none"` 或 `chat_template_kwargs.enable_thinking=false` 关思考。

## 3. curl 示例

```bash
KEY=$(cat ~/logs/strata-api-key.txt)

# 非流式
curl https://ai.ssemarket.cn/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35ba3b","messages":[{"role":"user","content":"1+1=?只答数字"}],"max_tokens":512,"temperature":0.6}'

# 流式（SSE，逐 token）
curl -N https://ai.ssemarket.cn/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35ba3b","messages":[{"role":"user","content":"你好"}],"max_tokens":800,"temperature":0.6,"stream":true}'

# 带图（OpenAI image_url，base64 或 http URL）
curl https://ai.ssemarket.cn/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35ba3b","messages":[{"role":"user","content":[
        {"type":"image_url","image_url":{"url":"data:image/png;base64,<BASE64>"}},
        {"type":"text","text":"图里是什么？"}]}],"max_tokens":2000,"temperature":0.6}'

# 工具调用（OpenAI tools）
curl https://ai.ssemarket.cn/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35ba3b","messages":[{"role":"user","content":"北京天气？用工具"}],"max_tokens":800,"temperature":0.6,
       "tools":[{"type":"function","function":{"name":"get_weather","description":"weather",
                 "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}'
```

思考请求（Anthropic 风格）：
```bash
curl https://ai.ssemarket.cn/v1/messages \
  -H "x-api-key: $KEY" -H "anthropic-version: 2023-06-01" -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35ba3b","max_tokens":8000,"thinking":{"type":"enabled","budget_tokens":16000},
       "messages":[{"role":"user","content":"证明根号2是无理数"}]}'
```

## 4. Python（openai SDK）

```python
from openai import OpenAI
client = OpenAI(base_url="https://ai.ssemarket.cn/v1", api_key=open("key.txt").read().strip())

resp = client.chat.completions.create(
    model="qwen4-35ba3b",
    messages=[{"role":"user","content":"写一段200字介绍"}],
    temperature=0.6, top_p=0.95, max_tokens=2048,
    extra_body={"top_k":20},          # OpenAI 标准无 top_k
)
print(resp.choices[0].message.content)
# 思考内容在 resp.choices[0].message.reasoning_content
```

## 5. Agent 循环 / 多轮

- 多轮就把历史 messages 追加进去（role user/assistant）。1M 上下文够长；网关有前缀缓存，**复用系统前缀 TTFT 极快**（1M 缓存命中 ~0.5s）。
- Agent（终端/SWE）用一轮一条命令的 JSON 协议，示例见对话里 Terminal-Bench/SWE-bench prompt。
- 命令输出截断到 ~6–8K 字回灌，避免上下文爆。

## 6. 常见问题

| 现象 | 原因/处理 |
|---|---|
| 404 `not found` | URL 少了 `/v1` |
| `content` 为空、只有 reasoning | `max_tokens` 太小（思考吃光）；加到 ≥8192 |
| 回答跑飞/重复思考 | 用了 `temperature=0`（greedy）；改 0.6 + top_k 20 |
| 偶尔超时/502 | 引擎重启窗/冷首请求；客户端加 1–2 次重试 |
| 长上下文并发慢 | 网关限长 prompt 并发 2；慢是 KV 流式，非 bug |

Base URL 换成 `https://ssemarket.cn:23034/v1` 同样可用（同一份服务）。