# Strata · 双卡部署全景（含 RAG 网关）

> **给谁看**：接手这套部署的人。**目的**：一眼看懂"现在跑的是什么、为什么这么跑、每个数字去哪查"。
> **范围**：2×RTX 4090D 上跑什么 · RAG 网关做什么 · 三种双卡方案 · 全部实测 · 运维与回滚。
> **姊妹篇**：`Strata-本Pod部署全景.md`（引擎内部机制 / token 生成链路 / 单卡基准，本文不重复）。
> **怎么读**：先看图，再看表；正文几乎不写长句。所有数字来源见 **§10**。

---

## 0. 全景一张图

```mermaid
graph TB
    U["用户 / AI 应用 / agent / Claude Code"]

    subgraph EXT["公网"]
        EP["https://ssemarket.cn:23034"]
    end

    subgraph POD["Pod（cgroup 32 核 · RAM 216 GiB）"]
        GW["<b>RAG 网关 :8080</b><br/>rag_proxy.py · supervisord 托管<br/>① 装得下 → 原样透传<br/>② 超 262k → 检索组装<br/>③ 按模型 ID 分流<br/>④ 窗口守卫 + 思考预算守卫"]

        subgraph N0["NUMA0 · 核 0–37"]
            A["<b>快道 strata-a :8091</b><br/>GPU0 · taskset 0–15 · 13 worker<br/>完整 48 层 + 4 批槽 + MTP"]
            RA["arena 47G + PLE 28.8G（A 专属）"]
        end
        subgraph N1["NUMA1 · 核 38–75"]
            B["<b>普道 strata-b :8092</b><br/>GPU1 · taskset 38–53 · 13 worker<br/>完整 48 层 + 4 批槽 + MTP"]
            RB["arena 47G + PLE 28.8G（B 专属）"]
        end

        LOOP["引擎本体 :8090（回环，排障/对照直连）"]
        INET["内网 bge-m3 嵌入 · bge-reranker 重排"]
    end

    U --> EP --> GW
    GW -->|"strata-a / qwen3.8-flash-fast"| A
    GW -->|"strata-b / qwen3.8-flash / 未登记"| B
    A -.-> RA
    B -.-> RB
    GW -.->|"检索 / 重排"| INET
```

| 服务 | 端口 | 托管 | 现进程 ← 来源：`supervisorctl status` / `ps` |
|---|---|---|---|
| RAG 网关 | 8080（外网唯一入口） | `[program:rag-proxy]` | **pid 726717**，启动 **2026-10-08 15:20:18** |
| 快道引擎 | 8091 | `[program:strata-a]` | pid 263290（10-07 起） |
| 普道引擎 | 8092 | `[program:strata-b]` | pid 263323（10-07 起） |
| 引擎本体 | 8090（回环） | 布局切换时启用 | 当前 STOPPED（10-07 11:48） |

---

## 1. 一页看懂（全部为实测）

| 维度 | 数字 | 出处 |
|---|---|---|
| 引擎原生窗口 | **262,144** token（超窗直接 400，**从不截断**） | README §5f |
| 对外 1M 上下文 | 网关组装：**最近 65,536 逐字 + 检索块 ≤262k** | `config.json` |
| 快道单路 | **98–119 tok/s**（普道满负荷时仍 119） | `dual_lane_test.py` |
| 普道 8 路并发 | **8/8 全活**，每路 13.8–22.5 tok/s | `channel_test.py` |
| 两通道同时灌 16k 长文 | 排队形态完全不变（引擎/GPU/核全隔离） | `channel_test.py` |
| 托管 | supervisord 三程序（rag-proxy / strata-a / strata-b），pod 重建自动拉起 | `deploy/supervisord.conf` |
| 1M 单事实召回 | **接近 100%**（NIAH 15/15、外网 3/3） | `ctx1m-full-1007-152153/` |
| 1M 散落多事实 | **13%**（BABILong 2/15、生产形态 3/7）← 真实短板 | 同上 |
| 每卡显存 / RAM | ~23 GB / 176 GiB | 实测 |
| 今天的窗口守卫 | 3 档"引擎必然 400"的请求 → 网关全 200；直连对照全 400 | §6.2 |
| 今天上线的修复 | 3 项（会话锁 / 入队去重 / 思考预算守卫） | §4.4 §4.5 |

**环境底座**：2× RTX 4090D 24 GB（GPU0→NUMA0 核 0–37，GPU1→NUMA1 核 38–75，SMT 关）；宿主第三张 GPU2 被其他 pod 占用；模型 Qwen3.8-Flash-Next IQ3_XXS（125B MoE，48 层 × 512 专家）。

---

## 2. 时间线

```mermaid
graph LR
    T0["<b>10-04 单卡基线</b><br/>solo 76 · 4路 84 聚合<br/>GPU 饱和、并发腰斩"] --> T1["<b>10-06 方案1 双卡 split</b><br/>专家驻留 42%→84%<br/>聚合 106/94/149/153"]
    T1 --> T2["<b>10-06 引擎加固</b><br/>批槽 MTP 批量化<br/>聚合 +10~26%"]
    T2 --> T3["<b>10-07 引擎加固</b><br/>prefill 交错<br/>断流 19.4s→3.9s"]
    T3 --> T4["<b>10-07 方案2 三轮实测</b><br/>崩盘→崩盘→钉核翻盘<br/>快道隔离成立"]
    T4 --> T5["<b>10-07 双通道上线</b><br/>+ RAG 网关 1M 组装<br/>+ 模型 ID 分流"]
    T5 --> T6["<b>10-08 上午 网关重写</b><br/>§5e 结构优先分块<br/>§5f 窗口守卫"]
    T6 --> T7["<b>10-08 下午 三项修复</b><br/>会话锁 · 入队去重<br/>思考预算守卫"]
    T7 --> T8["<b>现在</b><br/>pid 726717 · 全部已上线"]
```

**两个关键转折**：

1. **方案 1（split）** 解决了"单卡装不下专家"，但把两卡显存吃满在一组模型上 → **物理上放不下第二个模型**，快道只能靠调度插队，忙时仍被拖到 ~37 tok/s。
2. **方案 2（双实例）** 前两轮崩盘（solo 9.3 / 6–17 tok/s）根因不是"装不下专家"，而是**两个引擎的 CPU 专家池在共享核上互踩**；第三轮按 NUMA 钉核后翻盘 → 现生产。

---

## 3. 双卡三方案

### 方案 1 · 双卡跑一组模型（layer split）——"两卡合作"

```mermaid
graph LR
    subgraph G0["GPU0（24 GB）"]
        D1["层 0–23 dense + 这 24 层专家缓存<br/>~11,500 槽"]
    end
    subgraph G1["GPU1（24 GB）"]
        D2["层 24–47 dense + 这 24 层专家缓存<br/>~9,000 槽"]
    end
    D1 -->|"层间只传激活值（每 token 几 KB）"| D2
    D1 -.->|"全部 24,576 专家在内存 arena<br/>未命中走 CPU 池"| RAM["RAM"]
    D2 -.-> RAM
```

机制：`--layer-split 24` 各装半层 + `--trim-stage-weights`；并发靠 `--batch-groups 2`。

| 指标 | 数字 | 对照（单卡基线） |
|---|---|---|
| 单流 solo | **107–141** | 70.6–76 |
| 聚合 1/2/4/8 路 | **106 / 94 / 149 / 153** | 96.5 / 77.0 / 118.1 / 131.3 |
| 专家驻留 / 命中 | **84%**（20,579/24,576）/ 99.6–100% | 42% / ~86% |
| prefill | **6.3–6.7k tok/s**（120k 全新 ~18–22s） | ~3.4k tok/s |
| 显存 | 两卡各 ~23.8 GB（基本占满） | 单卡 23.6 GB |

| 利 | 弊 |
|---|---|
| **聚合吞吐最优**（4 路 149、8 路 153） | 两卡被一组模型吃满 → **放不下第二个模型**，无物理隔离 |
| prefill 最快（6.5k）——长文档友好 | 忙时"快道"被同引擎排队拖到 **~37 tok/s** |
| 专家驻留 84%，腰斩结构性缓解 | "快道"只能调度级插队 |
| 单实例、运维最简、逐 token 一致性已验证 | 一个引擎 = 一个故障域 |

**判定**：✅ 单通道 / 高并发聚合的最优解；`layout.sh split` 一键可回。

---

### 方案 2 · 双卡各跑完整实例（钉核）——**现生产**

```mermaid
graph TB
    subgraph N0["NUMA0 · 核 0–37"]
        CA["strata-a（快道 :8091）<br/>taskset 0–15 · 13 worker"]
        GA["GPU0 24 GB<br/>完整 48 层 + 专家缓存 ~1/3<br/>4 批槽 + MTP"]
        CA --- GA
    end
    subgraph N1["NUMA1 · 核 38–75"]
        CB["strata-b（普道 :8092）<br/>taskset 38–53 · 13 worker"]
        GB["GPU1 24 GB<br/>完整 48 层 + 专家缓存 ~1/3<br/>4 批槽 + MTP"]
        CB --- GB
    end
    CA -.->|"专家未命中 → 本 NUMA 内存就地算"| RA["arena 47G + PLE 28.8G（A）"]
    CB -.->|"专家未命中 → 本 NUMA 内存就地算"| RB["arena 47G + PLE 28.8G（B）"]
```

| 轮次 | 配置 | 结果 | 根因 |
|---|---|---|---|
| ① | 每实例 24 worker（48 线程抢 32 核） | solo **9.3** | worker 超额 + 互踩 |
| ② | 各 13 worker，仍共享核段 | 6–17 | 两引擎 worker 在共享核上踩踏 |
| ③ | 各 13 worker + **taskset 钉核** | **98–107** | 核不互踩，CPU 池水位恢复 |

| 场景 | 每路解码 | 聚合 | 对照：方案 1 |
|---|---|---|---|
| 单实例 solo | **107 / 98** | — | 130 |
| 1+1 | **89 / 115** | **139** | 94 |
| 2+2 | 32–47 | 109 | **149** |
| **1+3（快 1 + 普 3）** | **快道 119** · 普道 31–43 | 93 | 4 路全 ~37 |
| 隔离：普道读 60k 长文时快道短请求 | 快道 **93.7 tok/s · TTFT 1.08s** | — | 快道冻结 ~20s |
| 8 路并发（经网关，每通道） | **8/8 全活** | 47–61/通道 | — |

| 利 | 弊 |
|---|---|
| **真隔离**：快道 119 vs split 37——agent 体验保障 | 单卡 prefill 慢（60k 全新 ~46s vs split ~10s） |
| 1+1 聚合反超 split（139 vs 94） | 4 路以上吞吐不如 split（109 vs 149） |
| 两个独立故障域 | **钉核是命门**：忘 taskset 就崩回 9 tok/s |
| 网关按模型 ID 分流已上线 | RAM 吃双份（176/216 GiB） |
| 快闲普忙可错峰冷启动 | 双引擎同时冷启动 ~12 分钟（抢盘） |

**判定**：✅ 双通道的正解；代价 = 吞吐天花板略降 + 内存双份 + 一条钉核纪律。

---

### 方案 3 · 双卡各跑 dense、专家共享——"想共享，但引擎不支持"

```mermaid
graph TD
    Q{"'共享专家'怎么共享？"}
    Q -->|"搬权重：拉对端专家本体（1.7 MB）过来算"| BAD["每 token 跨卡 200–500 MB<br/>≥8–20 ms/token · PCIe 打满<br/>❌ 不可行"]
    Q -->|"搬数据：激活行（~8 KB）送去专家所在地算"| GOOD["每 token 跨卡仅 2–3 MB<br/>✅ 带宽可行（引擎已有 --peer-device 形态）"]
    GOOD --> LIM["但引擎只支持'一主一从'：<br/>不能与 --layer-split 并用<br/>两实例互指 = 两份不共享的拷贝<br/>❌ 对称共享池需引擎改动，且无收益证据"]
```

**关键理解纠正**：最初按"搬权重"否决——框架错了；正确机制是**数据去找专家**。而方案 2 钉核版恰好证明：**CPU/RAM 本身就是那个共享专家层**（24,576 专家在内存、数据找专家、AVX-512 就地算），只要核不互踩就够用。方案 3 的可行内核已被方案 2 吸收。

**判定**：⚠️ 不建议按方案 3 推进。要隔离走方案 2，要吞吐走方案 1。

---

### 三方案横向对比 + 选法

| 维度 | 方案 1 split | **方案 2 双实例+钉核（生产）** | 方案 3 共享专家 |
|---|---|---|---|
| 单流 solo | **130**（107–141） | 98–107 | —（未实施） |
| 聚合吞吐（4 路） | **149** | 109 | — |
| 快道隔离（普道满载） | ~37（同引擎排队） | **119**（完全隔离） | — |
| prefill | **6.5k tok/s** | ~3.4k tok/s | — |
| 专家驻留 | **84%**（跨卡分摊） | ~1/3 每卡（CPU 池兜底） | 设想更高，未验证 |
| RAM | 1 份（~120 GiB） | 2 份（176/216 GiB） | 省显存设想 |
| 故障域 | 1 | **2** | 2 |
| 运维复杂度 | 最低 | 中（钉核纪律） | 高（需引擎开发） |
| 适用 | 单通道高并发 | **快/普双通道 SLA 隔离** | 不建议 |

```mermaid
graph TD
    Q{"双卡想解决什么？"}
    Q -->|"一个模型服务尽量多人"| S["方案 1 split<br/>layout.sh split，一键可回"]
    Q -->|"给 agent 一条不被打扰的快道"| D["方案 2 双实例 + 钉核<br/>现生产 · layout.sh dual"]
    Q -->|"跨卡共享专家省显存"| X["方案 3：引擎不支持对称形态<br/>其可行内核已在方案 2 的 CPU 池里"]
    D -->|"若平台能再给一张卡（GPU2）"| E["最干净：快道独占整卡<br/>普道回 split 保吞吐（待申请）"]
```

---

## 4. RAG 网关（今天改动最多的一层）

### 4.1 三条归宿

```mermaid
flowchart TD
    R["POST /v1/chat/completions<br/>或 /v1/messages"] --> P["取会话（X-Strata-Session 或<br/>auto = hash(system+首条user)）"]
    P --> L{{"<b>会话锁</b><br/>同键请求排队<br/>守卫→入库→计数→组装"}}
    L --> E["上界估算（不叫引擎）<br/>CJK/数字 1.05 · 其他 0.70 tok/char<br/>+ 每消息 8 + 图片 1024/张"]
    E -->|"est + 残差 ≤ 预算"| F1["<b>① 快通道透传</b><br/>连 count_tokens 都不调<br/>原文转发（99% 请求）"]
    E -->|"装不下"| C["精确计数 /v1/messages/count_tokens<br/>带 tools/system + 前缀复用"]
    C -->|"仍装得下"| F2["<b>② 精确计数透传</b><br/>必要时压 max_tokens"]
    C -->|"装不下"| F3["<b>③ RAG 组装</b><br/>系统提示词 + 检索块 + 最近窗口<br/>复核不收敛就继续砍"]
    F1 --> SEND["发给引擎"]
    F2 --> SEND
    F3 --> SEND
    SEND -->|"引擎 400 且原话含 at most N here"| RETRY["照 N 压 max_tokens <b>重发一次</b><br/>计数器 overfit_retries"]
    RETRY --> SEND
    L -.->|"RAG 路径自己出错"| DEG["降级：上界估算压一次<br/>max_tokens 后转发（计数 degraded）"]
    DEG --> SEND
```

**三条纪律（踩出来的）**：① 转发用 `read1`（否则 chunked 攒 8KB，SSE 首包 +300ms）；② 估算远低于窗口时**跳过精确计数**（每次 count_tokens 会把会话前缀挤出缓存，TTFT 0.1→0.4s+）；③ 组装前等嵌入队列排空（有界 120s），一次性灌入才不会是"零检索块"。

### 4.2 窗口守卫：为什么必须有它

```mermaid
flowchart LR
    W["引擎原生窗口 262,144"] --> INV["引擎的硬规则：<br/><b>提示词 + max_tokens + 8 > 262144<br/>→ 直接 400，从不截断</b>"]
    INV --> FAIL["所以网关必须自己保证装得下"]
    FAIL --> C1["① 估算必须是<b>上界</b><br/>旧 len/1.5 对数字串/单字重复 CJK 低估 1.5×"]
    FAIL --> C2["② 图片必须计入<br/>count_tokens 只数 1 个 pad<br/>引擎展开 230–800/张"]
    FAIL --> C3["③ 余量必须留残差<br/>clamp = 512 + prompt/64"]
    FAIL --> C4["④ 组装必须收敛<br/>砍最长消息头 → 丢最旧整条"]
    FAIL --> C5["⑤ 兜底：认引擎 400 里的<br/>at most N here，压 max_tokens 重发一次"]
```

**生产翻车（本节的由来）**：

```mermaid
graph LR
    G["网关记：提示词 <b>219,021</b><br/>余量 43,115 → 放行 max_tokens 32,000"] --> E["引擎自己数到：<b>231,775</b><br/>只剩 30,361"] --> X["客户端看到 400：<br/>prompt (231775 tokens) + max tokens (32000)<br/>exceeds the context (262144) … at most 30361 here (#545)"]
    G -.->|"差 12,754 = <b>5.8%</b>"| E
```

**标定表**（对真引擎 count_tokens 实测 tok/char，决定了现在的上界取值）：

| 文本类别 | 实测 tok/char | 旧 est (len/1.5) | 旧 est 相对真实 |
|---|---|---|---|
| 英文散文 | 0.188 | 0.667 | 高估 3.5× |
| 工具 JSON / 代码 / 随机词 | 0.266 / 0.389 / 0.474 | 0.667 | 高估 2.5× / 1.7× / 1.4× |
| 中文散文 | 0.506 | 0.667 | 高估 1.3× |
| 中英混排 | 0.625 | 0.667 | ≈持平 |
| **数字串 / 单字重复 CJK** | **1.000** | 0.667 | **低估 1.5×** ← 翻车的另一半 |

**图片差额**（同一份 body 两边对比）：

| 请求 | count_tokens | 引擎 prepare | 差 |
|---|---|---|---|
| 1 张 512×384 / 1024×768 | 66 | 358 / 297 | +292 / +231 |
| **6 张 1024×768** | 161 | 4763 | **+4,602** |

### 4.3 分块：从"按长度切"改成"结构优先"

```mermaid
graph TB
    subgraph OLD["改动前 · 按长度硬切"]
        O1["消息 → 768 tok 窗口 + 128 字符重叠"] --> O2["❌ 把回合从中间劈开<br/>工具返回与它的工具调用分开"]
        O2 --> O3["❌ 系统提示词整条丢失<br/>（OpenAI 形态 system 在 messages 里）"]
        O2 --> O4["❌ 巨型输出从行中间切开<br/>…retry=2⏎line 27… → y stage 1 reported…"]
        O2 --> O5["❌ 块边界随邻居漂移 → 每轮重嵌"]
    end
    subgraph NEW["现在 · 结构优先"]
        N1["parse_turns：解析成<b>回合</b><br/>user → tool_call → tool_result → assistant"] --> N2["一个结构单元 = 一块<br/><b>块绝不跨回合</b>"]
        N2 --> N3["只有单条消息本身超 768 才再切<br/>行 → 段 → 句（重叠只带整行整句）"]
        N2 --> N4["✅ 系统提示词逐字保留在最前"]
        N2 --> N5["✅ 窗口<b>回合对齐</b>：整回合进窗口<br/>或整回合交给检索"]
        N2 --> N6["✅ 渲染按原始先后 + 打回合标签<br/>+ 结构补全（带回合锚点）"]
        N2 --> N7["✅ 块哈希只由本条消息决定<br/>逐轮追加 = <b>零重嵌</b>"]
    end
```

**A/B 实测**（同一份 30 轮 agent 语料、同一个窗口、mock oracle 引擎）：

| | 新（结构优先） | 旧（按长度） |
|---|---|---|
| 召回 | 6/6 | 6/6 |
| 系统提示词保留 | ✅ | ❌ 丢了 |
| 行中间劈开的碎片 | **0** | 9 |
| 检索块回合结构标签 | 17 处 | 0 |
| 事实块带回回合锚点 | ✅ | ❌ |

**顺带修掉的真问题（组装块 TTL 复用）**：

```mermaid
graph LR
    A1["灌入阶段：为查询 X 建好组装块"] --> A2["TTL 3h 内"] --> A3["提问阶段：查询 Y 复用了 X 的块"]
    A3 --> A4["❌ 召回 0/6（旧实现 2/6）<br/>块里根本没有 Y 要的东西"]
    A4 --> FIX["修复：block_drift_rebuild<br/>用<b>重排器</b>问一句<br/>'这个块里有没有能回答当前问题的内容'<br/>最高分 < 0.30 → 重建"]
    FIX --> OK["✅ 6/6，且同话题追问 0 次额外重建<br/>（前缀缓存不动）"]
```

> 为什么必须用重排器、不能用嵌入余弦：句式相同的事实块余弦**分不开**（实测 `the pod code is…` 0.70 vs `the vault code is…` 0.48，塞满填充后差距更小 → 23 次组装只触发 1 次重建、召回 2/6）；重排器是交叉编码器，同一组文档实测 **0.80 vs 0.0004**。

### 4.4 并发与"串上下文"（今天修的）

```mermaid
graph TB
    subgraph BAD["改动前 · 同一会话键上两个请求同时在飞"]
        B1["A：比历史 → 通过 → 入库 A 的块"] --> B2["B：比历史 → 也通过 → <b>reset()</b>"]
        B2 --> B3["❌ A 已入库的块被清掉"]
        B3 --> B4["❌ A 的组装随后检索到 <b>B</b> 灌进来的块"]
        B5["计数前缀 hashes/total 分两步赋值 → 读到错配"] -.-> B4
    end
    subgraph GOOD["现在 · 会话级 RLock"]
        G1["<b>守卫 → 入库 → 计数 → 组装</b> 整段持锁"] --> G2["同键请求排队（一个会话本来就是顺序的）"]
        G1 --> G3["转发在<b>锁外</b>（上游是几十秒的长尾）"]
        G1 --> G4["异键请求互不阻塞"]
    end
```

| # | 竞态 | 后果 | 现状 |
|---|---|---|---|
| R1 | `ingest()` 无会话锁 → 重复块/重复 `idx` | 检索噪声 | **已修** |
| R2 | 分叉请求的 `reset()` 清掉在飞请求的块 | 唯一一条"串上下文"的路 | **已修** |
| R3 | 查询向量入队不去重 → 并发同查询用**空串**嵌入并覆盖缓存 | 该查询检索质量下降 | **已修**（worker 侧也兜底） |
| R4 | `count_hashes`/`count_total` 分两步赋值 | 计数偏差 → 可能触发 400（有重试网兜住） | **已修**（随锁） |
| R5 | `COUNTERS +=` 非原子（16 处） | 计数少记（仅观测） | 未修（不影响正确性） |

**离线证据**：同键并发第二个请求 **2.01s**（被挡）vs 异键 **1.02s**；反证脚本把锁换成空操作 → 同键判据**失败**（证明判的就是这把锁）。
*诚实备注*：并发分叉被判定为一次 reset 的那项**不判别锁**（守卫在 assemble 之前就发布了历史）。

### 4.5 思考预算守卫（今天修的，真实用户可见）

```mermaid
flowchart TD
    Q1["客户端请求"] --> Q2{"已经表达过思考偏好？<br/>thinking / output_config /<br/>reasoning_effort / reasoning_budget_tokens"}
    Q2 -->|"是"| SKIP["<b>一个字节都不碰</b><br/>（那是它的选择）"]
    Q2 -->|"否"| Q3{"max_tokens 给了吗"}
    Q3 -->|"没给"| SKIP
    Q3 -->|"给了"| Q4["预留 = min(4096, max_tokens/3)<br/>思考预算 = max_tokens − 预留"]
    Q4 -->|"预算 < 64"| SKIP
    Q4 -->|"预算 ≥ 64"| INJ["注入 reasoning_budget_tokens<br/>引擎到预算时自己收尾并接着答<br/>（已读入的前缀<b>不重读</b>）"]
    INJ --> RF["若随后 max_tokens 被窗口守卫压小<br/>→ refit：按同一规则重算预算"]
```

**为什么需要**：引擎的思考预算是 **opt-in、默认不限** → 思考一路吃到 `max_tokens` 耗尽，答复阶段一个 token 都不剩。引擎自己的诊断原文：

```
the reply reached max tokens while still thinking, so it has no answer:
a thinking budget (reasoning_budget_tokens, in the request or in strata-<model>.json) leaves room to answer
```

| 引擎 | 事件数 | 发生时的 `max_tokens` 分布 |
|---|---|---|
| strata-a | **173** | **2112 × 149**、32000 × 14、512 × 5、256 × 2、200 × 1、32768 × 1、32 × 1 |
| strata-b | **81** | **512 × 49**、2048 × 11、16384 × 4、2000 × 1、64/32/16/10/8/4/1 若干 |

**为什么按请求给、而不是在引擎配置里设一个固定值**：受害最重的是 `max_tokens` **小**的客户端（2112 一档 149 次）——固定预算一超过他们的 `max_tokens` 就失效。

**实测（离线 + 真引擎 + 线上）**：

| 客户端 | 引擎实际收到 / 行为 | 出处 |
|---|---|---|
| `max_tokens=2112`，无思考字段 | 注入 `reasoning_budget_tokens=1408`，其余字段逐字段相同 | `test_thinking_guard.log` |
| `max_tokens=2112` + `thinking:{budget_tokens:1024}` | **无注入**，body 逐字段相同 | 同上 |
| `max_tokens=2112` + 自带 `reasoning_budget_tokens=900` | 原样 900，未被覆盖 | 同上 |
| 真引擎预检（strata-b） | 引擎日志首次出现 `thinking budget reached (1408 tokens): wrapping up the thinking` | `strata-b.out.log` |
| 线上（strata-a，14:42） | `ctx[…] 思考预算 1408`、HTTP 200、`finish_reason=stop`、回答正常；引擎**未收尾**（思考只 ~300 token） | `rag-proxy.out.log` |
| 上线后的普通流量 | `max_tokens 2048 → 思考预算 1366`、`16384 → 12288`；带 `thinking` 的客户端不带该字段 | 同上（13:47–15:20） |

→ **它是安全网**：正常流量完全不受影响，只有"思考要吃掉几乎全部额度"时才收拢。

### 4.6 内存与缓存（全内存，无持久化）

```mermaid
graph LR
    subgraph MEM["进程内存（重启即清空）"]
        S["会话表 SESSIONS<br/>上限 64 · TTL 24h<br/>每会话：块 / 向量 / 历史哈希 / 稳定块"]
        EC["嵌入缓存 EMB_CACHE<br/>内容哈希（role+text）· 永久<br/>跨会话共享"]
        RC["重排缓存<br/>查询+候选哈希 · TTL 3h · 上限 512"]
        AB["组装块 stable_block<br/>会话级 · TTL 3h · 覆盖面判据兜底"]
        CC["计数缓存<br/>请求体哈希 · 上限 4096"]
    end
    Q["查询向量 Q"] --> EC
    CH["块"] --> EC
```

| 缓存 | 键 | 寿命 | 跨会话？ |
|---|---|---|---|
| 嵌入 | `sha1(role\0text)` | 永久（进程内） | ✅ 内容级共享 |
| 重排 | `sha1(query+docs)` | 3h | ✅ |
| 组装块 | 会话 | 3h（+覆盖度判据决定是否提前重建） | ❌ |
| 会话 | 会话键 | 24h / 上限 64 | ❌ |

---

## 5. 一个请求的完整旅程

```mermaid
sequenceDiagram
    autonumber
    participant C as 客户端
    participant G as RAG 网关 :8080
    participant E as 引擎 :8091/:8092
    participant R as 内网检索

    C->>G: POST /v1/chat/completions（模型 ID 选通道）
    G->>G: 取会话 → <b>上会话锁</b>
    G->>G: 历史守卫（对不上 → reset）→ 新内容入嵌入队列
    alt 上界估算装得下（约 99%）
        G->>G: 无（原文转发）
    else 估算不够放心
        G->>E: /v1/messages/count_tokens（带 tools/system）
        G->>G: 仍装得下 → 透传；max_tokens 超余量 → 压
    else 装不下（1M 形态）
        G->>R: 检索 + 重排 + MMR + 结构补全 → 组装 ≤262k
    end
    opt 没表达思考偏好
        G->>G: 注入思考预算（max_tokens − 预留）
    end
    G->>E: 发请求（锁外转发）
    alt 引擎 400 且原话含 at most N here
        G->>E: 照 N 压 max_tokens 重发一次
    end
    loop 流式回传
        E-->>G: SSE 字块
        G-->>C: read1 逐事件转发（首包 ~6ms）
    end
    Note over G: 组装块 TTL 内复用 → 同会话第二次 TTFT 秒级
```

---

## 6. 2026-10-08 的实测（今天）

### 6.1 离线套件（全绿，原始日志已留档）

| 套件 | 判据 | 结果 | 日志 |
|---|---|---|---|
| `test_chunking.py` | 40 条结构断言 | **ALL PASS** | `rag-proxy/test-logs-1008/` |
| `test_window_guard.py` | A 单元 / B 端到端 6 档零 400 / B2 图片 / B3 重试网 / C 降级 | **ALL PASS（34s）** | 同上 |
| `test_concurrent_session.py`（新） | 同键串行 / 异键不挡 / 分叉判定 | **ALL PASS**（2.01s vs 1.02s） | 同上 |
| `test_concurrent_session_nolock.py`（新·反证） | 锁换空操作 | **FAIL 1 项**（反证成立） | 同上 |
| `test_thinking_guard.py`（新） | 11 例边界 + refit 5 例 + "引擎收到什么" | **ALL PASS** | 同上 |

### 6.2 真引擎验收（strata-a，14:43 ALL PASS）

```mermaid
graph LR
    subgraph CASE["四档（同一份 body 走两条路）"]
        D1["构造 231,810 tok + max 32,000"] --> W1["网关 → <b>200</b>"] & E1["直连 8091 → <b>400</b><br/>at most 30314 here"]
        D2["构造 250,016 + 32,000"] --> W2["网关 → <b>200</b>"] & E2["直连 → <b>400</b><br/>at most 12108 here"]
        D3["构造 261,020 + 32,000"] --> W3["网关 → <b>200</b>"] & E3["直连 → <b>400</b><br/>at most 1104 here"]
        D4["构造 200,034 + 60,000"] --> W4["网关 → <b>200</b><br/>（把 60,000 压到 58,396）"] & E4["直连 → 200（本就没超窗）"]
    end
```

| 档 | 构造 tok（目标） | 网关 | **引擎自己数到的 prompt** | 不变量<br/>`prompt+max_tokens+8 ≤ 262144` | 直连 8091 |
|---|---|---|---|---|---|
| 生产原样重放 | 231,810（231,775） | **200** | 38,143 | ✓ | **400** |
| 窗口内但加输出就出界 | 250,016（250,000） | **200** | 38,153 | ✓ | **400** |
| 提示词几乎吃满窗口 | 261,020（261,000） | **200** | 38,152 | ✓ | **400** |
| 客户端要的输出比余量还大 | 200,034（200,000） | **200** | 200,046 | ✓ | 200 |

〔日志 `bench/runs/window-guard-1008-a4-1008-144308/G_a.log`〕
**对照组成立**：三档直连引擎时，引擎用它**自己的原话**拒绝——其中 `at most 30314 here` 正是生产翻车那句的同款。

**跑之前修了测试台两个 bug**（不然结论是假的）：
① 构造器在"目标比当前文本长"时用 `text[:len*k]` **向后切片**，切不出更长的串 → 24 次迭代空转，四档恒定偏小 1.6%~3%，害得两档对照组没成立；
② "网关那行账"取"最后一行"，而日志是**所有客户端共用**的 → 抓到过别人的请求（实测抓到一行 `提示词 359`）。现在按"本次请求之后新增 + `原始 tok` 对得上"取行，并补了上面那条不变量断言。

### 6.3 顺带查出的两件事（都不是故障，但影响设计判断）

```mermaid
graph TB
    subgraph BIG["① 单条巨消息会被塌缩成尾部 ~38k"]
        M["单条 231,810 / 250,016 / 261,020 tok"] --> T["recent_window 保留尾部<br/>max(1024, 预算×chars_per_token) = 65,536×2.5<br/>= <b>163,840 字符</b>"]
        T --> T2["英文实测 4.30 字符/token<br/>→ ≈ <b>38,100 token</b>"]
        T2 --> T3["引擎收到 38,143 / 38,153 / 38,152"]
        T3 --> T4["❌ 被剪掉的前半段<b>检索不回来</b>：<br/>检索排除按<b>整回合</b>做，这一回合整体在窗口里<br/>→ 它的块全被排除（账上 检索块 0）"]
        T4 --> T5["与 README §5c 第 4 条<br/>'前半段留在分块里供召回'<b>不一致</b>"]
    end
    subgraph EST["② 最近窗口对英文少用约 42% 预算"]
        E1["裁剪口径 chars_per_token = 2.5"] --> E2["中文 ≈ 准（0.506 tok/char）"]
        E1 --> E3["英文实测 4.30 字符/token → 65,536 预算只用到 ~38.1k（58%）<br/>方向安全（不会超窗），但白丢窗口"]
    end
```

### 6.4 复盘：一次"看起来被截断"

```mermaid
graph LR
    S1["现象：Claude Code 一轮只说了一句<br/>'继续 — 现在把文档写出来。' 就停住"] --> S2["客户端转录<br/>stop_reason=<b>end_turn</b><br/>in 91,809 / out 2,113<br/>thinking 5,624 字符（结尾 'Let me write.'）+ 14 字文本"]
    S2 --> S3["引擎日志<br/>reading the prompt 91,804 of 91,809<br/>thinking… → answering 2105 → <b>done 2113 (stop)</b>"]
    S3 --> S4["网关日志<br/>快通道透传 · 不组装 · 不压 max_tokens<br/>overfit_retries/failures = 0"]
    S4 --> S5["<b>判定：没有被截断</b><br/>2,113 token 全部对得上<br/>模型自己结束了回合，却没有发出工具调用"]
```

**同一批日志里另外三类是"真截断"**（都不是网关干的）：

| 类别 | 规模 | 归因与修法 |
|---|---|---|
| 恰好 2112 token 的截断 | strata-a **164 次**（最近 400KB 里 41 次 = 在线流量） | 外部客户端把 `max_tokens` 设成 2112；网关无 ⚠ 压缩标记 → 值来自客户端。**根子在该客户端**（§9 待办） |
| 极小额度截断 | strata-b：`done: 1` ×55、`4` ×44、`8` ×19、`32` ×14 | 同上（客户端自己限得极小） |
| **思考吃光预算 → 完全没有答案** | A **173** + B **81** | 已有解：**§4.5 的思考预算守卫**（今天上线） |

---

## 7. 全部测试汇总（历次）

### 7.1 引擎级（单卡/切分时代，`~/bench` + `~/Strata/tools`）

| 测试 | 日期 | 关键结果 |
|---|---|---|
| 10 场景基准扫描（并发/上下文/解码/图片/工具/思考/长生成/综合） | 10-04 | GPU 唯一瓶颈；TTFT ≈ 0.4s + tokens/3350；解码与长度几乎无关（106→88）；前缀缓存 17× |
| 崩溃注入（在途批请求 kill -9） | 10-04 | 全部干净失败（503）、零串流；自动重启 418s 恢复 |
| 批槽 MTP Stage A/B → 批量化 drafter | 10-06 | 逐 token 一致 48/48；聚合 106/94/149/153（+10~26%）；`chain_off` 降级保引擎不死 |
| 双卡 layer split 上线 | 10-06 | 专家驻留 84%；聚合全面 +10~26% |
| prefill 交错（`freeze_ab.py`） | 10-07 | 最长断流 19.45→**3.86s**；120k 读取 +21% 代价 |
| 出口口径复测（经 23034） | 10-06 | 解码 107–141 与长度无关；1M 档 8 路 TTFT 4.7 分钟（prefill 串行） |

### 7.2 双通道级（10-07）

| 测试 | 结果 |
|---|---|
| 钉核矩阵（solo / 1+1 / 2+2 / 1+3 / 隔离） | 见 §3 方案 2——**1+3 快道 119** 是双通道的存在理由 |
| 8 路并发 × 两通道 | 均 8/8 全活（TTFT 1.2–25s 排队形态） |
| 上下文 batch（两通道同时 4×16k） | 排队形态完全不变——引擎/GPU/核全隔离 |
| 快道保护（普道 prefill 风暴 / 3 路解码期间） | 快道 94.8–119 tok/s（对照 split 单引擎 ~37） |

### 7.3 RAG 网关级

| 测试 | 日期 | 结果 |
|---|---|---|
| 透传 vs 直连逐 token 一致性 | 10-06 | 一致；修复后解码速率/TTFT 与直连相当 |
| 小窗口(32k)/真窗口(256k) 组装、跨窗口召回、块复用 | 10-06 | 通过；287k 历史召回第 1 轮事实 13s |
| 降级（嵌入/重排不可达） | 10-06 | 仍 200（退化最近窗口） |
| 一次性灌入 292k/300k/450k（事实中段） | 10-07 | 全部召回（嵌入预处理等待修复后） |
| 撞键会话不串上下文（`test_session_isolation.py`） | 10-06 | PASS（B 段问密码必须答 UNKNOWN）；**今天未跑**（它上游直连真引擎） |
| 结构优先 vs 按长度 A/B（`test_structure_e2e.py`） | **10-08** | 见 §4.3 表 |
| 分块/窗口守卫/并发/思考预算 五套 | **10-08** | 见 §6.1（含一份反证） |
| 窗口守卫真引擎验收（**strata-a**） | **10-08** | 见 §6.2（四档 ALL PASS） |
| 窗口守卫真引擎验收（strata-b） | 10-08 上午 | **仅网关侧可用**（那份是改进前脚本跑的、构造器未收敛）→ **待重跑** |

### 7.4 1M 上下文精度全量套件（**改动前**，10-07 15:21–19:40，全走普道）

详版 `bench/1M上下文精度测试报告-2026-10-07.md`；原始数据 `bench/runs/ctx1m-full-1007-152153/`。

| 测试 | 精度 | 一句话 |
|---|---|---|
| NIAH 全网格（128k/262k/1M × 深度 5–95%） | **15/15** | 单条清晰事实任意深度全中 |
| 外部出口 NIAH 1M（23034） | **3/3** | 公网路径与内网一致 |
| 一次性灌入 1M 多轮（事实在第 1 轮） | **1/1** | 干净短查询 → 检索带回第 1 轮事实 |
| 单条巨粘贴 1M 随机噪声 | **1/1** | 边缘档（300k 曾失败），别依赖 |
| 中文真实文档 1M × 3 深度 | **2/3** | 50% 深度漏——重复文档块雷同 |
| 生产形态 300 轮 ≈1M（6 事实 + 幻觉对照） | **3/7** | 靠后中；靠前丢；中段**张冠李戴**；UNKNOWN 对照正确 |
| BABILong 1M（qa1–qa5 × 3） | **2/15** | 散落多事实档仍不可用 |

⚠ **这张表是改动前的**（§4.3 的结构分块与覆盖度判据都在它之后），**改动后未重跑**。
**核心规律**：精度由**块的可区分度**决定、不是距离；模型侧无短板（事实进窗即答对），损失全在检索。
速度：1M 冷组装 TTFT 44–102s、复用 1.6–1.9s、超窗会话组装轮 ~105s/轮。

---

## 8. 资源水位与运维速查

| 指标 | 实测 |
|---|---|
| 每卡显存 | ~23 GB（dense + 专家缓存 + 4 批槽 + MTP + 视觉预留） |
| RAM | 176/216 GiB（arena 47G×2 + PLE 28.8G + 停车位 8G×2） |
| CPU | 钉核 A 0–15 / B 38–53，各 13 worker，CFS 节流 ~0 |
| 磁盘 | 权重只读符号链接（零拷贝）；双引擎冷启动 ~12 分钟（抢盘，可错峰） |
| 网关内存 | 全内存缓存：嵌入（永久）/ 重排（3h）/ 组装（3h）/ 会话（24h，上限 64） |

```bash
# 布局切换（会停服！必须先经用户同意——服务已对外在线）
bash ~/Strata/layout.sh status | dual | split

# 日常
supervisorctl -s unix:///home/cloud/deploy/supervisor.sock status
curl -s http://127.0.0.1:8080/health | python3 -m json.tool     # 健康 + 路由表 + 计数器 + 配置回显
tail -f ~/deploy/logs/rag-proxy.out.log                         # 网关（每请求一行窗口算术）
grep -a 'ctx\[' ~/deploy/logs/rag-proxy.out.log | tail -20
grep -a 'session reset' ~/deploy/logs/rag-proxy.out.log         # 会话守卫触发记录
grep -ac 'reached max tokens while still thinking' ~/deploy/logs/strata-{a,b}.out.log   # 思考吃满预算的次数
grep -a 'thinking budget reached' ~/deploy/logs/strata-{a,b}.out.log                    # 守卫真的在起作用

# 改配置/改代码后（⚠ 对外入口瞬断，先取得同意）
supervisorctl -s unix:///home/cloud/deploy/supervisor.sock restart rag-proxy
```

**`ctx[...]` 行怎么读**（每请求一行，`grep 'ctx\['`）：

```
ctx[模式]: 窗口 262144 = 提示词 <本次进引擎的 tok>（原始 <客户端原始 tok>） + max_tokens <最终值>
          + 边界 8 + 计数残差 <margin> | 余量 <剩余> 最近窗口 <逐字窗口> + 检索块 <块>·块复用
          思考预算 N        ← 客户端自带的、或网关补的
          ⚠ max_tokens 超余量已压到 N
模式只有四种：透传(快通道·上界估算) / 透传(精确计数) / 组装 / 组装(计数不可用·上界估算)，降级时另有 透传(降级·上界估算)
```

**`/health` 计数器**：

| 计数 | 含义 | 计数 | 含义 |
|---|---|---|---|
| `requests` | 进 RAG 路径的请求 | `assembly_reused` / `assembly_rebuilt` | 组装块复用 / 重建 |
| `passthrough` | 原样（或仅压 max_tokens）转发 | `block_rebuilds` | 覆盖度判据判"没覆盖"而重建 |
| `assembled` | 真正做了检索组装 | `upstream_errors` | 上游连接层异常 |
| `degraded` | RAG 抛异常退化为透传 | `overfit_retries` | 照引擎原话压 max_tokens 重发成功 |
| `embeds_queued/done`、`embed_errors` | 嵌入队列 | `overfit_failures` | 重发后仍超窗（提示词本身超窗） |
| `rerank_calls` / `rerank_cache_hits` | 重排 | | |

**红线与纪律**：

1. **钉核勿丢**：`run-iq3_xxs-a.sh`（taskset 0–15）/ `run-iq3_xxs-b.sh`（taskset 38–53）——改启动脚本先确认 taskset 还在，否则崩回 9 tok/s。
2. **停服维护必须先经用户同意**（服务对外在线）。网关改动可热重启；引擎二进制上线门槛 = 逐 token 一致性测试 + 用户窗口。
3. 模型 ID 路由表在 `rag-proxy/config.json` 的 `model_routes`；改配置后必须 `restart rag-proxy`（**没有热加载**）。
4. 回滚链：布局 `layout.sh split`；二进制按代回退 `engine/strata.pre-chains`（批链前）→ `strata.pre-batch`（批处理前）→ `strata.pre-mtp`（批槽 MTP 前）→ `strata.pre-yield`（prefill 交错前）〔`ls ~/Strata/engine/` 实测这四个都在〕。
5. **今天新增的开关**（都在 `rag-proxy/config.json`）：`structure_chunking`、`block_drift_rebuild`、`thinking_budget_guard`、`answer_reserve_tokens/div`——关掉任一即回到对应改动前的行为。

---

## 9. 已知边界与待办

**边界（诚实清单）**

| # | 边界 | 影响 / 缓解 |
|---|---|---|
| 1 | **1M 散落多事实不可靠**（BABILong 2/15、生产形态 3/7），失败模式含**自信地答错** | 重要事实在应用层显式重述/置顶（落进最近窗口就 100% 可靠） |
| 2 | 单卡 prefill 慢（方案 2 固有：60k 全新 ~46s） | 长文档走 RAG 组装，或改用 split 布局 |
| 3 | 超窗会话的组装轮每轮 ~105s | 长会话后期每轮变慢是真实成本 |
| 4 | **单条巨消息塌缩成尾部 ~38k，前半段检索不回来**（§6.3-1） | 与 README §5c 第 4 条表述不一致——**待决策** |
| 5 | 最近窗口对英文只用 ~58% 预算（§6.3-2） | 方向安全；可改口径（分语言 / 精确计数） |
| 6 | 新鲜巨提示词的 park 会驱逐他人槽位 | 候选修复：按大小跳过 park |
| 7 | 全内存无持久化；跨会话不共享检索 | 重启后会话要重新"渐进"一轮 |
| 8 | 图片不嵌入内容（只算 token 账） | 只影响"图里是什么"类问题 |
| 9 | 网关不校验客户端 key，只透传（刻意的） | 需要鉴权就在前面再套一层 |

**待办**

| # | 事项 | 状态 |
|---|---|---|
| 1 | ~~组装块复用策略（按查询变化幅度重建）~~ | ✅ **今天已做**：`block_drift_rebuild`（重排器判覆盖度） |
| 2 | ~~窗口守卫只有网关侧证据~~ | ✅ **今天已补**：strata-a 真引擎验收（§6.2） |
| 3 | ~~思考吃满预算~~ | ✅ **今天已修并上线**（§4.5） |
| 4 | ~~会话并发交错~~ | ✅ **今天已修并上线**（§4.4） |
| 5 | 单条巨消息塌缩：改检索排除口径（按**实际保留片段**排除），或先改准 README 表述 | **待用户决策** |
| 6 | 定位那个 `max_tokens=2112` 的外部客户端（A 上截断 164 次 + 149 次无答案）；`ctx` 行不记模型名/UA，可补一个字段 | 待定 |
| 7 | strata-b 的窗口守卫验收重跑；1M 全量重跑（改动后无精度数字） | 用户决定暂不跑 |
| 8 | R5 计数器原子性；R3 专门的并发用例 | 低优先 |
| 9 | 向平台确认第三张卡（GPU2）→ 快道独占整卡 + 普道回 split | 长期 |
| 9b | 快道闲时普道借道（避免 8091 闲置浪费） | 长期 |
| 10 | 检索增强（攻 BABILong）：更大块粒度 / 多轮检索 / 查询扩展；或引擎真 1M 窗口 | 长期 |
| 11 | 引擎后话：对称 peer 共享专家池、可恢复 prefill 读 | 引擎侧 |

---

## 10. 文档与数据索引

| 位置 | 内容 |
|---|---|
| `docs/deployment/Strata-本Pod部署全景.md` | 单卡全景（引擎机制、token 链路、10 场景基准）——姊妹篇 |
| `docs/plans/方案猜想.md` / `docs/reports/双通道测试报告-2026-10-07.md` | 双卡三方案三轮实测定稿 / 双通道落地 |
| `~/rag-proxy/README.md` | **网关机制权威描述**（§5b–§5f；两处待按今天实测修订：§5c 第 4 条、§5f 末段验收） |
| `~/rag-proxy/技术文档-RAG网关-2026-10-08.md` | 网关全部细节（测试矩阵 / 并发审查 / 排查实录 / 运维 / 数字→来源 45 行） |
| `~/rag-proxy/总览-全部文档与现状-2026-10-08.md` | 文档总览与现状（索引 + 证据清单 + 验证矩阵） |
| `~/bench/1M上下文精度测试报告-2026-10-07.md` | 1M 精度全量套件详版（**改动前基线**） |
| `bench/runs/ctx1m-full-1007-152153/` | 1M 全量 7 档原始日志 |
| `bench/runs/window-guard-1008-a4-1008-144308/G_a.log` | **strata-a 窗口守卫真引擎验收（今天，ALL PASS）** |
| `bench/runs/window-guard-1008-104117/G.log` | strata-b 那次（改进前脚本，仅网关侧可用） |
| `~/rag-proxy/test-logs-1008/` | 今天 5 份离线测试原始输出 |
| `~/deploy/logs/rag-proxy.{out,err}.log` | 网关日志（`ctx[...]` / `session reset` / 启动行 / traceback） |
| `~/deploy/logs/strata-{a,b}.out.log` | 引擎日志（`reading the prompt` / `thinking` / `done: N (stop\|length)`） |
| `~/Strata/serve/{server,frontend}.py` | 引擎侧：窗口硬规则（`CTX_SLACK=8`）、思考预算（#123 `reasoning_budget_tokens`、#530 诊断） |
| `~/Strata/docs/*.md`、`docs/deployment/STRATA-DEPLOYMENT.md`、`docs/deployment/POD-ENV-NOTES.md`、`docs/plans/ENGINE-BATCH-MTP-PLAN.md` | 引擎细节 / 部署主文档 / 环境勘察 / 批槽 MTP |
| `docs/plans/LONG-CONTEXT-RAG-PLAN.md` / `docs/services/rag.md` | RAG 网关方案 / 内网嵌入·重排接口 |
| `bench/` | `run.py`（10 场景）/ `dual_lane_test.py` / `channel_test.py` / `freeze_ab.py` / `window_guard_live.py` / `ctx1m_full.sh` / `analyze.py` / `charts.py` |

---

## 11. 数字 → 来源（本文所有实测的出处）

| 数字 / 结论 | 来源 |
|---|---|
| 双卡三方案的全部数字（107–141 / 106·94·149·153 / 84% / 9.3 / 6–17 / 98–107 / 1+3 119 / 8/8 全活） | `docs/plans/方案猜想.md`、`docs/reports/双通道测试报告-2026-10-07.md`、`bench/dual_lane_test.py`、`bench/channel_test.py` 及其 `bench/runs/*` |
| 引擎级全部数字（TTFT 0.4s+tokens/3350、前缀缓存 17×、48/48 一致、断流 19.45→3.86s） | `docs/plans/ENGINE-BATCH-MTP-PLAN.md`、`bench/runs/{best-1004,…,conc-p2-*,mtp-ab}` |
| 生产翻车 219,021 vs 231,775（5.8%）、`at most 30361 here`、标定表、图片差额 | `~/rag-proxy/README.md` §5f；探针 `/tmp/ragdev/{calib,probe_est,probe_img,probe_gap}.py` |
| 三条归宿 / 守卫 / 分块的机制与代码位置 | `~/rag-proxy/rag_proxy.py`（`thinking_guard:254`、`clamp_max_tokens:233`、`refit:287`、`log_ctx:320`、`Session.lock:767`、`_rag_request:1451`） |
| 结构优先 A/B（6/6、✅vs❌、0 vs 9、17 vs 0）、覆盖度判据（0/6→6/6、0.70 vs 0.48、0.80 vs 0.0004） | `README.md` §5e；`test_structure_e2e.py`；`test_chunking.py` |
| 今天五套离线测试的结果与耗时 | `~/rag-proxy/test-logs-1008/*.log` |
| strata-a 四档（231,810 … → 38,143 … / 直连 400×3 / 压到 58,396） | `bench/runs/window-guard-1008-a4-1008-144308/G_a.log` |
| 思考吃满预算 173 / 81 及其 max_tokens 分布；164 次 2112 截断 | `grep -ac` 于 `~/deploy/logs/strata-{a,b}.out.log` |
| 引擎照预算收尾（`thinking budget reached (1408 tokens)`） | `~/deploy/logs/strata-b.out.log`（13:26 预检） |
| 线上 `思考预算 1366 / 12288 / 1408`；`status ok`；err.log 无新异常 | `~/deploy/logs/rag-proxy.out.log`、`rag-proxy.err.log`、`curl :8080/health` |
| 13:03 "截断"实为 `end_turn`（in 91809 / out 2113 / thinking 5,624 字符） | `~/.claude/projects/-home-cloud/4cbea1c0-….jsonl` #98/#99；`strata-a.out.log:22844` |
| 单条巨消息塌缩（163,840 字符 ≈ 38,100 token、检索块 0） | §6.2 的 `ctx[...]` 行 + `strata-a.out.log`（`reading the prompt: 38,136 of 38,143`） |
| 1M 全量精度（15/15、3/3、1/1、2/3、3/7、2/15） | `~/bench/runs/ctx1m-full-1007-152153/*.log`、`bench/1M上下文精度测试报告-2026-10-07.md` |
| 部署指纹（pid 726717 / 15:20:18；`rag_proxy.py` 13:48:26·83,047B；`config.json` 13:18:21·1,711B） | `ps -eo pid,lstart,etime,cmd`、`stat`、`supervisorctl status` |

---

*本文合并自：本文件原稿（双卡三方案）· `~/rag-proxy/README.md` · `~/rag-proxy/技术文档-RAG网关-2026-10-08.md` · `~/rag-proxy/总览-全部文档与现状-2026-10-08.md` · `bench/1M上下文精度测试报告-2026-10-07.md` · 今天的实测日志。*
*最后更新：2026-10-08 15:20（第二次重启上线之后）。*
