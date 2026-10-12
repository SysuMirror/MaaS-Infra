# Strata RAG 入口代理（P0）— 交接文档

> 2026-10-06 建。位置 `~/rag-proxy/`，**监听 `0.0.0.0:8080`（外网唯一入口）**，由 supervisord 托管
> （`~/deploy/supervisord.conf` 的 `[program:rag-proxy]`，autostart，pod 重建自动拉起）。
> **引擎本体退到回环 `127.0.0.1:8090`**（外部不可达；排障/对照直连它）。**零引擎改动**：只改写请求里的
> `messages`，其余（SSE 流式、工具调用、图片）原样透传；`/v1/chat/completions` 与 `/v1/messages` 都支持。
> **鉴权严格透传**：不替客户端补 API key（8080 即入口，补 key 等于绕过引擎鉴权）；代理自身的
> count_tokens 调用显式带 key，不经此路径。

## 1. 它解决什么

模型窗口 262144。对话/资料超过窗口时，本代理把"更早的历史"换成**检索出来的片段**，
让上下文始终 ≤ 窗口；短对话原样透传（行为与直连 :8080 完全一致）。
上限：会话历史可远超 256K（检索库有多大就能有多大），检索/组装全程在内存。

## 2. 架构

```
客户端 ──► :8080 rag_proxy.py ──► 127.0.0.1:8090 引擎（原文或改写后的 messages）
                  │
                  ├─ 分块（消息边界优先，768 tok/块，128 重叠）
                  ├─ 嵌入队列（后台线程）──► bge-m3 @ 10.42.0.233:8080/v1/embeddings
                  ├─ 检索（余弦 top-200）──► bge-reranker-v2-m3 @ 10.42.0.71:8080/v1/rerank
                  ├─ 组装（预算内：系统+检索块+最近窗口），组装块 TTL 内**稳定复用**（前缀缓存友好）
                  └─ 内存缓存：嵌入（内容哈希，永久）/ 重排（TTL 3h）/ 组装（TTL 3h）/ 会话（TTL 24h）
```

## 3. 文件

| 文件 | 作用 |
|---|---|
| `rag_proxy.py` | 代理本体（单文件，分节：config / 计数 / 抽取分块 / 嵌入 / 重排 / 会话 / 检索组装 / HTTP） |
| `config.json` | 全部可调项（端口、上游、两个内网服务地址、预算、分块、检索参数、TTL） |
| `test_rag_proxy.py` | 测试台：T1 透传一致性 / T2 嵌入管线 / T3 长上下文组装+召回+复用 / T4 降级 /（`--full` 时 T5 全窗口） |
| `config-test-*.json` | 测试实例的临时配置（测试自动生成，可删） |

## 4. 运行与观测

```bash
# 状态/重启（supervisord 托管）
supervisorctl -s unix:///home/cloud/deploy/supervisor.sock status
supervisorctl -s unix:///home/cloud/deploy/supervisor.sock restart rag-proxy
# 日志
tail -f /home/cloud/deploy/logs/rag-proxy.out.log      # 组装事件等
# 健康与计数（无需 key）
curl -s http://127.0.0.1:8080/health | python3 -m json.tool
curl -s http://127.0.0.1:8090/health              # 引擎本体（回环直连，排障用）
# 测试
/home/cloud/Strata/.venv/bin/python ~/rag-proxy/test_rag_proxy.py
```

`/health` 关键字段：`upstream`（:8080 状态）、`sessions[]`（每会话 chunks/vectors）、`embed_cache`、
`embed_queue`、`counters{requests,passthrough,assembled,degraded,embeds_*,rerank_*,assembly_reused/rebuilt}`。

## 5. 关键行为

1. **触发**：`count_tokens(messages) > 262144 - 8 - max_tokens`（max_tokens 预留上限 32768）。计数走本机
   `/v1/messages/count_tokens`（不跑模型）；失败退化为 chars/2.5 估算。
2. **预算**：组装后仍会**精确复核**一次；超了就按 0.7 比例砍检索块，最多三次，仍超则丢块（退化到最近窗口）。
3. **最近逐字窗口**：默认 65536 token，逐字保留（不动）。
4. **检索块**：向量召回 top-200 → 重排 top-50 → `0.55*重排 + 0.30*时近(指数衰减) + 0.15*角色权重`
   → **MMR（λ=0.7，用块向量算相似度）去冗余** → 按分数贪心填充预算。
5. **前缀缓存友好**：检索块在 TTL（3h）内**复用它，不重排**；只有 ① TTL 到期、② 最近窗口吃满预算
   （compaction）才重建。这是 TTFT 0.8s 与 60s 的分水岭（引擎实测前缀复用 17×）。
6. **嵌入**：内容哈希去重（重复的工具输出/重复段落只嵌一次），后台批量嵌入，请求路径**只等查询向量**
   （上限 5s，超时降级）；每轮新内容到达就入队，所以掉出窗口前早已就绪。
7. **降级**：嵌入/重排不可达 → 组装只保留最近窗口（照常 200）；代理自身异常 → 原样透传。
   计数器 `degraded` 记录。

## 5b. 性能修复（2026-10-06，重要）

1. **流式转发改用 `r.read1(8192)`**：http.client 的 `read(n)` 对 chunked 响应会攒满 n 字节才返回——SSE 每事件
   ~150B，等于给每个流式响应加 ~300ms+ 首包延迟（短回答的 tok/s 直接腰斩）。`read1` 有数据即回
   （实测首包转发 407ms → 6ms）。
2. **短请求跳过 `count_tokens`**：精确计数对引擎而言是"另一次请求"（对话停车默认关闭），会把本会话的
   前缀状态挤出 → 随后生成整段重读（TTFT 0.1s→0.4s+）。现在先用本地保守估算（1.5 字符/token，×2 余量）
   判断"远低于窗口"就纯透传；只有接近/超过窗口才精确计数。
   修复后实测：经代理与直连解码速率一致（126 vs 126 tok/s）、TTFT 相当；引擎侧前缀复用恢复
   （`30 reused + 7 read`）。A/B 脚本：`~/bench/single_ab.py`。

## 6. 已实测（2026-10-06）

* T1 透传：短请求经代理与直连的输出逐 token 相同；T2：bge-m3 向量 1024 维、缓存命中。
* T3（小窗口实例 32768 模拟）：60 轮渐进会话（104 块 / 64 向量，重复内容被哈希去重）→ 触发组装
  （assembled=3，reused=2）→ **末端提问成功召回第 1 轮埋的 "ZEBRA-7734"**（4.9s 端到端）。
* T4：嵌入/重排地址不可达时仍 200（退化到最近窗口）。
* 注意：**一次性灌入**超长历史（而非逐轮到达）时，首批嵌入尚未就绪，首次组装的召回会退化——
  这与设计一致（后台嵌入不阻塞请求）；真实 agent 流量是逐轮到达，无此问题。

## 7. 已知限制 / 后续

* 鉴权：客户端需自带引擎 API key（代理只透传，不再替无 key 请求带 key）——升级注意。
* 全内存、无持久化：代理重启（含 pod 重建）后缓存清空，会话需重新"渐进"一轮。
* 跨会话不共享缓存（嵌入按会话索引；`EMB_CACHE` 全局但未做跨会话检索）。
* 图片只记占位符（不嵌入图像内容）；超长单条消息按段落硬切，可能截断语义。
* 漂移检测简化：只按 TTL 与"窗口吃满"重建，未做话题漂移判定（可加：查询向量与块查询向量的余弦）。
* 端口 8081 对 pod 外可访问（同 8080 一样对外）；若要对外提供，建议在网关侧再套一层鉴权
  （代理目前不校验客户端 key，只向上游转发）。

## 8. 交接要点

* 所有可调项在 `config.json`，改动后 `supervisorctl restart rag-proxy` 生效。
* 想加"话题漂移重建"：`assemble()` 里 `fresh` 判定处加查询向量与 `sess.stable_block_query` 的余弦阈值即可。
* 想加"跨会话缓存"：`build_memory_block()` 里把 `cosine_matrix(sess, qv)` 换成全局块索引。
* 与引擎的关系：完全不碰引擎/服务端；引擎升级、重启都不影响本代理（上游不可达时透明报错）。
