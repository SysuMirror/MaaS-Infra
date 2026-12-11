# 改了 RAG 配置，怎么验证它真的有效

> 写给"我调了 `rag_proxy` 的检索/组装参数，怎么知道这版比上版好"这件事。
> 配套：`~/docs/deployment/gateway-ops.md`（怎么改配置、怎么重启、怎么回滚）、
> `~/docs/services/inference-records.md`（记录里能看到什么）。
> 实测结论都来自 2026-10-16 的现场验证，不是纸面推演。

---

## 0. 先分清三个层次的问题

「有没有效」其实是三个问题，**必须分开验**，否则很容易得出错误结论：

| 层次 | 问题 | 靠什么看 | 花多久 |
|---|---|---|---|
| **L0 生效了吗** | 我改的键，进程真的用上了吗？依赖端点通吗？ | `/health` 的计数 + 启动日志里那行 `embed …`/`rerank …` | 1 分钟 |
| **L1 触发了吗** | 组装有没有真的发生？检索块是不是空的？ | 记录页的「上下文 / 检索块」两列 | 5 分钟 |
| **L2 效果好吗** | 该找回来的历史，找回来了吗？ | 单针召回（`test_rag_needle.py`） | 2 分钟 |
| **L3 回归** | 换配置之后整体精度掉了没有？ | NIAH 网格 / 1M 全套（`bench/`） | 30 分钟 ~ 数小时 |

**最常见的误判**：L0 没做就去看 L2 —— 配置没重启、或嵌入端点根本不工作，这时候测出来的
"效果差"跟你的参数**一点关系都没有**。

---

## 1. L0：确认这版配置真的在跑

```bash
# ① 进程用的是哪份配置、里头写的端点是什么 —— 启动那行日志就是答案
grep "rag proxy on" ~/deploy/logs/rag-proxy.out.log | tail -1
#   例：rag proxy on :8080 -> http://127.0.0.1:8091 (embed https://…:23035/v1/embeddings, rerank http://…:8080/v1/rerank)

# ② 改了 config.json 之后**重启过没有**：比进程启动时间和文件修改时间
ps -o lstart= -p $(~/.local/bin/supervisorctl -c ~/deploy/supervisord.conf pid rag-proxy)
TZ=Asia/Shanghai ls -l --time-style=long-iso ~/rag-proxy/config.json
#   文件比进程新 = 改动还没生效，白测 → $CTL restart rag-proxy（见 gateway-ops.md）

# ③ 两个依赖端点，**照配置里的 URL 逐个手测**（别只看 /health 的聚合数）
curl -s -m 20 -X POST <config 里的 embed_url> -H 'Content-Type: application/json' \
     -d '{"model":"bge-m3","input":["你好","测试"]}' | head -c 120
#   期望：{"data":[{"object":"embedding","index":0,"embedding":[1024 个数]},…]} —— 维度对、有 index
curl -s -m 20 -X POST <config 里的 rerank_url> -H 'Content-Type: application/json' \
     -d '{"query":"vault code","documents":["the vault code is ZEBRA-1234","filler"]}'
#   期望：返回每个文档的 index + relevance_score(0~1)；**501/404 = 重排器没这个接口**

# ④ 计数现状（下面每一步都拿它做差）
curl -s http://127.0.0.1:8080/health | python3 -c "import sys,json;print(json.load(sys.stdin)['counters'])"
```

**判读 `counters`（这是最省事的体检表）**：

| 字段 | 健康的样子 | 不健康说明什么 |
|---|---|---|
| `embeds_done` | 随流量持续增长 | 不涨 = 嵌入没在跑（看 `embed_errors`、看端点） |
| `embed_errors` | 0 或偶发 | 持续增长 = 端点错/超时，检索块会是空的 |
| `rerank_calls` | 增长 | 不涨 = 重排器没被调用（组装没触发，或没到重排那一步） |
| `assembled` | 长会话才涨 | 短对话也涨 = `max_context` 配小了（会让你以为"RAG 很积极"，其实是误触发） |
| `passthrough` | 大多数请求 | —— |
| `assembly_reused` | 追问时涨 | 一直 0 = 组装块从来没能复用（前缀缓存白丢，TTFT 会明显偏高） |
| `block_rebuilds` | 换话题时涨 | 涨得太频 = 漂移判据过于敏感 |

> 小技巧：`curl /health` 看 `sessions[]`，`chunks` 是入库的块数、`vectors` 是算出向量的块数。
> **`vectors` 长期追不上 `chunks` = 嵌入跟不上**（这就是"检索块为空"的直接原因）。

---

## 2. L1：让它真的触发一次组装

组装只在 **"提示词装不进窗口"** 时发生。所以要么把窗口配小，要么把历史灌长。

### 2.1 推荐：临时实例 + 小窗口（不碰线上、不占 GPU）

```bash
CTL="/home/cloud/.local/bin/supervisorctl -c /home/cloud/deploy/supervisord.conf"
mkdir -p /tmp/ragtest && python3 - <<'PY'
import json
cfg = json.load(open("/home/cloud/rag-proxy/config.json", encoding="utf-8"))
cfg["listen_port"] = 8181                     # 临时端口
# 只想验组装，就把窗口压到很小，短历史也能触发（线上是 262144，别照抄）
cfg.update({"max_context": 8192, "gen_reserve_default": 512, "recent_window_tokens": 2048,
            "embed_wait_s": 60})
# 记录落到 /tmp，别写线上那份索引/分段
cfg.setdefault("infer_store", {}).update({"dir": "/tmp/ragtest/segs", "db": "/tmp/ragtest/infer.db",
                                          "minio_prefix": "infer-test-ragtest"})
json.dump(cfg, open("/tmp/ragtest/config.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
PY
setsid nohup /home/cloud/Strata/.venv/bin/python /home/cloud/rag-proxy/rag_proxy.py \
    --config /tmp/ragtest/config.json > /tmp/ragtest/out.log 2>&1 < /dev/null &
sleep 4 && curl -s -o /dev/null -w "临时实例 %{http_code}\n" http://127.0.0.1:8181/health
# 验完记得关：kill %1 / pkill -f "[r]agtest/config.json"
```

⚠ 临时实例**连的是真引擎**（会轮询 /v1/status、也会真发推理），别在它上面压测；
用 `pkill -f "[r]agtest/config.json"` 关（中括号是防止 pkill 匹配到你自己那条命令 —— 实测踩过）。

### 2.2 线上自测：灌一段超窗历史

打线上就等于占 GPU + 占嵌入服务，选低峰期、几条就够。用 `test_rag_needle.py --turns 60`
（下节）最省事——它同时完成"触发"和"判定"。

### 2.3 判读：去「记录」页看这两列

- **上下文**列：出现「检索组装」= 这条路走通了；一直是「透传」= 没触发（历史不够长）。
- **检索块**列：`块数 · 最高分`。`0` 或 `–` = 组装了但**检索块是空的**（多半是嵌入没跟上）。
- 点开一行 → 「RAG 前后对照」：客户端原始请求 vs 实际发给引擎的形状、候选池 → 重排条数、
  检索块字符数、「检索回来的块」逐条列出（回合标签 / 长度 / 余弦 / 重排分）。

**这一屏就是"配置有没有生效"的最直接证据**，比任何日志都直观。

---

## 3. L2：单针召回 —— "该找回来的，找回来了吗"

用 `~/rag-proxy/test_rag_needle.py`（零依赖，几十秒）：

```bash
# 打线上（默认 :8080；走普道 strata-b，别抢快道）
/home/cloud/Strata/.venv/bin/python ~/rag-proxy/test_rag_needle.py --turns 60 --repeat 3

# 打临时实例
/home/cloud/Strata/.venv/bin/python ~/rag-proxy/test_rag_needle.py --url http://127.0.0.1:8181 --turns 60

# 只看要发多大，不发请求
/home/cloud/Strata/.venv/bin/python ~/rag-proxy/test_rag_needle.py --dry-run
```

它做什么：灌 `--turns` 轮高度相似的填充历史，在 `--depth`（默认 0.15，靠前）处埋一条唯一暗号，
末尾问暗号。**组装+召回成功 → 回答里出现暗号；失败 → 模型只能答"没有这个信息"。**

脚本会自己把三类**假结果**点出来（这是它最大的价值）：

- `⚠ 没有任何请求走组装` —— 历史没超窗，答对了也不是 RAG 的功劳；
- `⚠ 嵌入服务在报错` —— 检索块必然是空的，配置调什么都没用；
- `⚠ 预热等待 …仍有块没向量化` —— 冷启动没热完，这次的召回结果不作数。

**预热**（默认开）：新会话第一次请求时块刚入库、向量还没算出来 → 检索块为空 → 必然失败。
所以脚本先发一次不判分的请求把向量热起来，再正式测。要对照"冷启动有多差"就加 `--no-warm`
（`bench/niah_run.py` 里那个 `--no-warm` 是同一个概念）。

**自检脚本本身**（不烧 GPU，用假引擎的 oracle）：

```bash
/home/cloud/Strata/.venv/bin/python ~/rag-proxy/mock_upstream.py --port 8183 --record /tmp/mock.jsonl &
# 临时实例的 upstream 指到 8183、窗口压到 8192，然后：
/home/cloud/Strata/.venv/bin/python ~/rag-proxy/test_rag_needle.py --url http://127.0.0.1:8181 --en --turns 60
```

---

## 4. L3：回归套件（配置定稿后才跑）

```bash
# 标准 NIAH 网格（128k / 262144 / 1M × 深度 5/25/50/75/95）—— 走普道，不抢快道
/home/cloud/bench/venv/bin/python /home/cloud/bench/niah_run.py --url http://127.0.0.1:8080 --model strata-b \
    --lengths 128000,262144 --depths 5,25,50,75,95        # 先跑两档，够了再上 1M
# 1M 全套（NIAH 全网格 + BABILong + 一次性灌入 + 生产形态 300 轮），约数小时，日志落 bench/runs/
/home/cloud/bench/ctx1m_full.sh
```

**语料准备**（`/tmp` 会随 pod 重建消失，重建后要重新下）：

```bash
curl -sL -o /tmp/niah.tar.gz \
  "https://codeload.github.com/gkamradt/LLMTest_NeedleInAHaystack/tar.gz/refs/heads/main"
mkdir -p /tmp/niah && tar -xzf /tmp/niah.tar.gz -C /tmp/niah --strip-components=1
ls /tmp/niah/needlehaystack/PaulGrahamEssays | wc -l      # 期望 49 篇
```
（2026-10-16 已就位一次；`github.com` / `codeload.github.com` 从本 pod 可达，`raw.githubusercontent.com` 不可达。）

---

## 5. A/B 对照：怎么证明"这版比上版好"

单跑一版只能证明"能用"，**证明"更好"必须对照**。三种做法，按代价从小到大：

1. **同一份语料、两个 URL 交替打**：临时实例 A（新配置）+ 临时实例 B（旧配置/备份脚本），
   用 `test_rag_needle.py` 各跑 5 次看命中率。
   `test_structure_e2e.py` 已经是这个套路（新实现 vs `rag_proxy.py.bak-*`，用 mock 的 oracle 判分）。
2. **看记录页的分布**：`检索块` 列、`RAG 前后对照` 里的分数区间、`复用已有块`、
   首字延迟 —— 换配置前后各截一段，口径一致地比。
3. **标准集**：NIAH 网格 vs 上一版的报告数字（`~/bench/1M上下文精度测试报告-2026-10-07.md`）。

> 判定口径要一致：**同一批暗号/同一份语料/同样的预热**。语料一换，召回率不可比。

---

## 6. 判定表：现象 → 结论

| 观察 | 结论 | 下一步 |
|---|---|---|
| `assembled` 不涨 | 组装没触发 | 历史不够长 / `max_context` 比历史大；把 `--turns` 调大 |
| `assembled` 涨但记录里「检索块」是 `0`/`–` | 检索块为空 | `vectors` 追不上 `chunks` → 嵌入端点慢/挂；看 `sessions[]` |
| `embeds_done` 不涨、`embed_errors` 涨 | 嵌入端点错 | 手测 `embed_url`（§1 的 curl）；修好再看 |
| `rerank_calls` 不涨 | 重排器没被调用 | 组装没走到检索；或 `rerank_url` 挂了（见 §7） |
| 检索块有内容，但早期事实还是没召回 | 打分偏向"最近优先" | 见 §7（重排器缺失）——记录页看选中块的 turn 是不是集中在尾部 |
| `assembly_reused` 一直 0 | 复用没生效 | `assembly_ttl_s`、`block_drift_rebuild`、`block_relevance_min` 三个键 |
| TTFT 明显变差 | 组装/检索太慢 | 记录页看 `检索耗时`；`rerank_candidates` 太大要降 |

---

## 7. 已知陷阱（都是实测踩出来的）

1. **改了配置没重启** —— 配置是启动读一次，没有热加载。这是"调了半天没变化"的头号原因。
2. **重排器不可用时，分数会退化成"最近优先"**（2026-10-16 实测）：
   `score = 0.55×重排 + 0.30×新鲜度 + 0.15×角色`，重排器返回不了时那 0.55 记 0，
   于是**余弦高的早期块也选不上**——现场：暗号块余弦 0.73、填充块 0.43，
   检索回来的却全是最近 6 轮，端到端召回 **0/3**。
   判定：记录页「检索回来的块」里 turn 全挤在末尾、`走了重排` 显示「否」。
   要不要在重排器缺失时拿余弦顶替那 0.55，是**策略选择**（会改变线上行为），由使用者定；
   本文只负责把现象与判定办法说清楚。
3. **冷启动 / 首轮**：新会话第一轮块还没向量化，检索块必空。要么像 `test_rag_needle.py`
   那样预热，要么把 `embed_wait_s` 放大。`bench/niah_run.py` 的 `--no-warm` 就是拿它当对照。
4. **填充雷同 → 张冠李戴**：块彼此太像时，检索会带回"另一条相似事实"，
   答案看着对、事实是错的（1M 报告里的生产形态 300 轮 3/7 就是这么来的）。
   单针召回只能证明"能找回"，证明不了"不会认错"——那要 §4 的标准集。
5. **测试用的假引擎的 `count_tokens` 不能返回常数**：网关走"精确计数"快通道时以它为准，
   返回一个小常数会让任何长度都算"装得下"，组装永远不触发（自己的 e2e 用例就这么红过一片）。
6. **`structure_chunking=false` 的对照要整体换实现**，不是只翻一个开关 —— 它和
   `rag_proxy.py.bak-*` 那种"改动前整份代码"才可比。

---

## 8. 影响检索质量的那几个键（调参先看这张表）

| 键 | 作用 | 调大/调小的后果 |
|---|---|---|
| `max_context` | 引擎窗口；决定"多长算超窗" | 调小 → 组装更频繁（也更容易测）；线上别乱动 |
| `recent_window_tokens` | 逐字保留的最近历史 | 调大 → 检索块预算被挤小，早期事实更难进窗 |
| `memory_min_tokens` | 给检索块留的最小预算 | 太大 → 短窗口实例里检索块几乎是空的 |
| `retrieve_candidates` / `rerank_candidates` | 候选池 → 送重排的条数 | 调大 → 更全但更慢（重排是逐条的） |
| `score_w_rerank` / `score_w_recency` / `score_w_role` | 三项打分的权重 | 重排权重高 → 相关度优先；新鲜度高 → 偏向近期 |
| `assembly_ttl_s` | 检索块复用窗口 | 大 → 复用多、TTFT 低，但可能拿到过时的块 |
| `block_drift_rebuild` / `block_relevance_min` | 复用前用重排问一句"这块还能答现在的问题吗" | 关掉 → 复用变多但可能用错块；阈值低 → 重建太频 |
| `mmr_lambda` | 选块时的多样性 | 高 → 相关度优先；低 → 更分散（防同一话题刷屏） |
| `embed_wait_s` | 等块向量化的上限 | 太小 → 一次性灌入时检索块为空；太大 → 首字变慢 |

---

## 9. 一页清单（照做）

```bash
CTL="/home/cloud/.local/bin/supervisorctl -c /home/cloud/deploy/supervisord.conf"
# ① 改配置 → 备份 → JSON 自检 → 重启 → 五条自检（gateway-ops.md §2/§3）
# ② 手测 embed_url / rerank_url 两个端点，看 counters 基线
# ③ 起临时实例（§2.1）或直接用线上，跑单针召回
/home/cloud/Strata/.venv/bin/python ~/rag-proxy/test_rag_needle.py --turns 60 --repeat 3
# ④ 记录页看「上下文 / 检索块」两列 + 点开「RAG 前后对照」
# ⑤ 与上一版对照（同一批语料），或跑 bench 标准集
# ⑥ 结论落到 ~/docs/reports/ 里（带日期、配置、数字），别只留在终端里
```

---

_相关：`~/docs/deployment/gateway-ops.md`（重启与回滚）、`~/docs/services/inference-records.md`（记录字段与接口）、
`~/docs/plans/LONG-CONTEXT-RAG-PLAN.md`（方案与预算）、`~/bench/1M上下文精度测试报告-2026-10-07.md`（精度水位基线）。_
