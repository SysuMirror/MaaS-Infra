# 推理记录（inference log）

> 落地：2026-10-16 ｜ 代码：`rag-proxy/infer_store.py` + `rag_proxy.py` 的挂接 ｜ 页面：前端「记录」标签页
> 一句话：**每一次推理的元信息与全部内容都留档**——对象存储是主副本，本机做多级缓存；
> 页面只看元信息，内容只存不显，用来做实验统计与错误追述。

## 1. 需求（原话要点）

- 对**全部** LLM 推理的信息与结果做储存，方便后续实验、错误追述、信息记录；
- 页面新做一个选项卡管理这些信息：能看到 id、token 速度、token 读/写/输出的量等**元信息**；
- **不显示**具体的用户输入、模型思考与回复，但**都要储存**，便于错误分析；
- 数据量以后会是 **GB 级**，主要放**对象存储**，本机做多级缓存加速访问；
- **不能影响推理**：放在网关（:8080 代理）里做，与转发并行或丢到后台，不能拖慢真实用户的推理。

## 2. 放在哪、怎么不拖慢推理

全部逻辑在 **RAG 网关**（`rag-proxy`，对外唯一入口 :8080），不碰引擎。

```
请求线程（热路径）                          后台线程（off-path）
─────────────────────────────             ────────────────────────────
begin()   建一条 dict（纯内存）              infer-store：取队列 → 解析 SSE →
capture() 每个响应块 memcpy 进缓冲            写 gzip 分段 + SQLite 索引 → 封口
finish()  一次 queue.put_nowait（满就丢）   infer-upload：分段 → MinIO，失败重试，清理本机缓存
```

- 热路径只有**字段赋值 + 一次 memcpy + 一次非阻塞入队**；解析、压缩、落盘、上传全在后台。
- 队列满（默认 5000 条）时**丢弃并计数**，绝不阻塞、绝不抛错到请求上；`/health` 的
  `infer_store.dropped` 能看见。
- 写线程与上传线程**分开**：MinIO 慢不会堵住写盘，写盘中也不会堵住上传。
- 实测：本机冒烟里同一条请求在开关记录两种情况下，返回内容逐帧一致；记录只增加
  `≈1 次 memcpy/chunk`。

## 3. 分层存储（本机全是缓存，对象存储是主副本）

| 层 | 位置 | 作用 |
|---|---|---|
| L1 | 进程内存 | 最近 `hot_rows`(50) 条元信息，页面「实时」条零 IO |
| L2 | `~/logs/infer.db`（SQLite/WAL） | **全量元信息索引**：分页、筛选、统计都查它（亚毫秒） |
| L3 | `~/logs/infer-segs/<日期>/seg-*.jsonl.gz` | 完整记录（含内容），近期热读；到 `local_cache_gb`(4 GiB)/`local_cache_days`(7 天) 自动清理**已归档**的 |
| L4 | `s3://<bucket>/infer/<日期>/seg-*.jsonl.gz` | **主副本**，跨 pod 重建保留；本机缓存被清后按需取回并重新缓存 |

分段策略：**一个 gzip 分段装多条记录**，到 `seg_max_mb`(8 MiB) 或 `seg_max_s`(300 s) 封口上传一次 ——
避免"一条请求一个对象"把对象数量打到百万级（那才是真正压垮对象存储的用法）。

内容压缩后大致是原始文本的 1/5～1/8；一条常规请求（含 1M 上下文那种大输入）记录在
几十 KB～几 MB 量级，`capture_max_mb`(16 MiB) 是单次抓取上限，超了截断并置 `truncated=1`。

## 4. 记录里有什么

元信息（索引与页面都基于它）：

`id`（`YYYYMMDD-HHMMSS-xxxxxx`）、北京时间 `iso`、`ts`、接口 `path`、`model`、通道 `lane`/`lane_label`、
会话键 `session`、`stream`、`state`（completed/error/disconnected）、`http_status`、`error`、
上下文模式 `mode`（est 估算透传 / exact 精确计数透传 / assembled 检索组装 / degraded 降级 / direct 直通）、
`prompt_tokens`（读）、`cached_tokens`（其中缓存命中）、`completion_tokens`（写/输出）、
`est_prompt_tokens`、`recent_tokens`/`memory_tokens`（组装的最近窗口与检索块）、`block_reused`、
`retrieve_ms`、`ttft_ms`、`total_ms`、`decode_tok_s`、`prompt_tok_s`、`events`、`bytes_out`、
`client_bytes`/`sent_bytes`/`resp_bytes`、`finish_reason`、`content_chars`/`reasoning_chars`/`tool_calls`、
`truncated`、`retries`、`ua`、`seg`/`line`/`uploaded`、`session`。

token 数与速度**取自引擎自己的 `usage` + `timings`**（真值，不是估算）：
`prompt_tokens / prompt_tokens_details.cached_tokens / completion_tokens`、
`timings.{cache_n, prompt_n, prompt_per_second, predicted_per_second}`。
拿不到 usage（比如上游中途断了）才退回事件数估算，并在页面上如实标。

内容（只在完整记录里，页面不展示）：`request.client`（客户端原始请求体）、
`request.sent`（**真正发往引擎**的请求体——超窗组装后两者不同，错误分析主要看这个差）、
`response.content`/`response.reasoning`/`response.tool_calls`、`engine.usage`/`engine.timings`。

## 5. HTTP 接口（都在网关 :8080）

| 方法 | 路径 | 说明 | 鉴权 |
|---|---|---|---|
| GET | `/infer/list?limit&offset&model&state&mode&stream&since&until&min_ms&q` | 元信息分页列表（`rows/total/live`） | 登录会话**或** API token |
| GET | `/infer/stats?days=7` | 概览：条数、今日、读写 token、平均速度/TTFT、按模型/状态分布、按小时趋势、存储状态 | 同上 |
| GET | `/infer/item?id=` | 单条元信息 | 同上 |
| GET | `/infer/raw?id=` | **完整记录（含内容）**。本机分段没有就从对象存储取回并缓存 | **只认登录会话** |

`/infer/raw` 是给错误分析留的口子，界面不调用它（冒烟测试里专门有一条断言盯着这一点）。

## 6. 页面（前端「记录」标签页）

- 概览卡：近 N 天条数 / 今日 / 输出 token / 平均速度与首字延迟 / 每小时请求趋势 / 累计生成时长；
- 筛选：模型、状态、上下文模式、流式、时间范围、关键词（id/模型/会话键）；
- 实时条：内存里最新几条（不查库），5 秒自动刷新（可关）；
- 主表：时间 / id / 模型 / 上下文 / 读 / 命中 / 写 / 速度 / 首字 / 耗时 / 状态；
- 点任意一行 → 右侧详情：全部元信息（含组装构成、体积、存储位置、UA…），
  底部固定一行说明「输入、思考与回复都已存进对象存储，这个页面只看元信息」；
- **未登录**时明确提示要登录（不是空表），并给出登录入口。手机端表格在卡片内横向滚动，详情面板整屏宽。

## 7. 配置（`rag-proxy/config.json` 的 `infer_store` 段）

```json
"infer_store": {
  "enabled": true, "dir": "/home/cloud/logs/infer-segs", "db": "/home/cloud/logs/infer.db",
  "minio_prefix": "infer", "seg_max_mb": 8, "seg_max_s": 300, "queue_max": 5000,
  "capture_max_mb": 16, "local_cache_gb": 4.0, "local_cache_days": 7, "hot_rows": 50
}
```

MinIO 凭证按此顺序取：环境变量 `MINIO_*` → **`~/.minio.env`**（本 pod 的实际来源，见下）。
对象存储不可用时：分段留在本机（标 `uploaded=0`），后台每 60 秒重试补传，**数据不丢**，只是还没归档。

## 8. 运维与观测

- 改这个功能的配置（`infer_store` 段）要**重启网关**才生效：步骤见 `~/docs/deployment/gateway-ops.md`。
- `GET /health` 的 `infer_store`：`stored/segments/uploaded/pending_upload/dropped/queue/minio_ok/last_error`。
- 日志：`[infer-store]` 前缀（分段封口、归档、清理、丢弃、错误），在 `~/deploy/logs/rag-proxy.out.log`。
- 容量估算：元信息一行约 0.5 KB（1 万条约 5 MB，SQLite 完全撑得住）；
  内容按 1 MiB/千条量级估，本机只留 4 GiB 滚动窗口，长期数据在桶里。

## 9. 测试

```bash
cd ~/rag-proxy
/home/cloud/Strata/.venv/bin/python test_infer_store.py   # 记录模块：解析/字段/分段/上传/取回/上限/不阻塞
/home/cloud/Strata/.venv/bin/python test_infer_e2e.py     # 端到端：真请求 → 落档 → 元信息接口 → 失败也留档
bash test-auth-routes.sh                                  # 鉴权：未登录 401、内容只认登录、不落到引擎
cd ~/Strata/serve/webapp && node tools/smoke.mjs ../web   # 页面：记录页渲染/筛选/详情/隐私/手机端（还有 SINGLE=1 一档）
```

## 10. 已知边界

- 抓取上限 `capture_max_mb` 之外的响应只留前半段并标 `truncated=1`（会记长度，不会悄悄丢）；
- 流式解析同时认 OpenAI 与 Anthropic 两种体裁；同一响应里两种混用不管（引擎不会这么发）；
- HTTP/1.1 keep-alive 下同一个 Handler 服务多请求，`self._rec` 按请求复位（否则串档）；
- 会话键是 `auto:<hash>` 这类**派生值**，不是用户身份；要按人查得靠 `X-Strata-Session` 头或对话同步侧的账号；
- 本机索引是全量的；若将来要按"人名"检索，需要把账号也记进记录（当前只记会话键）。

## 11. 上线后踩到的三个真坑（都已修，且都补了回归断言）

| 现象 | 根因 | 修法 |
|---|---|---|
| 速度显示 **421185 tok/s** | 非流式响应的 `first_chunk_at` 就是"整段到达"，用它算解码时长≈0 → 除出天文数字 | 只有**流式**才用首帧后时长算速度；非流式拿不到引擎 `timings` 就留空（不编） |
| 分段文件 **0 字节**、`/infer/raw` 读不到 | gzip 默认一直缓冲到封口（最多 300 秒），这期间进程一挂索引就指向空文件 | 每次提交（约每秒）对分段做一次 sync-flush；`raw()` 容忍未封口的 EOFError |
| 重启后**旧的未封口分段永远传不上桶** | 写它的进程没了，`closed` 一直是 0，上传线程只挑 `closed=1` | 启动时把 `closed=0 且 rows>0` 的分段按已封口收尾并补传（空段直接标归档） |

另有一个小修：`health.infer_store.queued` 原来只有减没有加，会变负数 —— 改成直接报 `queue`（队列实时长度）。
