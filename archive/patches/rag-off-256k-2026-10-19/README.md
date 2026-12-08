# 关闭 RAG，回调引擎原生 256K 上下文（2026-10-19）

## 改动

- `rag-proxy/config.json`：`"rag_enabled": false`
- `rag-proxy/rag_proxy.py`：
  - `DEFAULTS` 增加 `"rag_enabled": true`（默认仍是旧行为）；
  - `_rag_request` 在 `thinking_guard` 之后短路：不建 RAG 会话、不 ingest、不计数、不组装，
    直接按模型 ID 选 lane 透传；窗口交给引擎原生 262144 + 代理的 overfit 重试；
  - `/health` 的 `config.rag_enabled` 与 `counters.no_rag` 可见；
  - 启动日志打印 `rag_enabled=False`。
- 推理记录 `mode` 从 `est/exact/assembled` 变为 **`no_rag`**。

## 生效方式

```bash
supervisorctl -c ~/deploy/supervisord.conf restart rag-proxy
```

- 2026-10-19 13:07:00 已执行；13:07:06 恢复；**引擎未重启**，两条 lane 全程在线。
- 代理重启会短暂中断在途请求；本次重启前 in-flight=0。

## 验证（已通过）

```text
/health: config.rag_enabled=false; counters.no_rag=1; assembled=0; sessions=0
请求 model=qwen3.8-flash-fast:
  finish=stop, content="OK", engine_version=ssebed-0.1.38-b0
infer.db: id 20261019-130717-98e9e2, lane=快道, mode=no_rag,
          prompt=56, completion=30, content_chars=2, finish=stop
```

## 现在的上下文行为

- 网关不再检索/组装；有效上下文 = 引擎原生 **262144 token（256K）**。
- `prompt + max_tokens + 8 > 262144`：引擎会 400；代理的 `retry_on_overfit` 会按引擎
  报的余量压一次 max_tokens 重发；如果 **prompt 本身**就超窗，压 max_tokens 救不了，客户端会收到 400。
- 外部客户端/中转需要自己把上下文控制在 256K 内（用户已说明会外部同步调整）。
- `thinking_budget_guard` 仍保留（它不是 RAG）；要完全原样透传可把
  `thinking_budget_guard` 设为 false。

## 回滚

```bash
cp <此目录>/rag_proxy.py.before ~/rag-proxy/rag_proxy.py
cp <此目录>/config.json.before  ~/rag-proxy/config.json
supervisorctl -c ~/deploy/supervisord.conf restart rag-proxy
```

或者只把 `config.json` 的 `"rag_enabled"` 改回 `true` 再重启代理（代码保持向后兼容）。

## 文件

- `rag_proxy.py.before` / `rag_proxy.py.after`
- `config.json.before` / `config.json.after`
- `rag-off-256k.patch`
