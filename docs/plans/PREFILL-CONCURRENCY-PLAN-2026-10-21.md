# 并发阶段的 prefill 与聚合吞吐：实施方案（2026-10-21 v1）

> **状态**：设计稿，未实施。v1 在 v0.1 基础上补了三样东西：
> ① **部署边界改了**——只动快道 A（8091），普道 B（8092）一行不碰，因此**不存在停服约束**（A 可随时重启）；
> ② 新增 §2「现在到底怎么并行 / 聚合为什么上不去」，全部用实测数字说话（含**空隙在关键路径上的位置**）；
> ③ 方案按论文（Sarathi-Serve / SARATHI / DistServe / DeepInfer）逐条对齐，给出可验收的里程碑。
>
> 事实依据：`docs/reports/PREFILL-CONCURRENCY-STUDY-2026-10-21.md`（源码复核）、
> `docs/reports/WHY-NO-GAIN-2026-10-21.md`（解码瓶颈）、`book/09-prefill-最大的瓶颈.md` §9.8。
> 论文：`docs/references/papers/`（12/12 到齐，索引 `PAPERS-INDEX-2026-10-21.md`）。

---

## 0. 边界、目标与验收

### 0.1 部署边界（本方案的硬约束）

| 项 | 规定 |
|---|---|
| 实验对象 | **只动快道 A**：`127.0.0.1:8091`，GPU0，模型 `qwen3.8-flash-fast` |
| 普道 B | `127.0.0.1:8092`，GPU1，对外的 `qwen3.8-flash` —— **不动、不压测、不重启** |
| 代码工作区 | `~/SSEStraBed`（源码树）+ `~/build-*`（构建目录）；生产二进制归档在 `~/archive/binaries/` |
| 停机 | A 道重启不需要审批（不影响对外服务）；**任何改动都不得让 B 道重启或降级** |
| 压测 | 只打 8091；B 道的真实用户流量保持原样 |
| 回滚 | A 道切回 `ssebed 0.1.38 build 5`（`switch_engine.py` 写 `active-a.env`），分钟级 |

### 0.2 要解决的问题（用户定义）

1. **多路并发时聚合 token 速度不升反降**——理论上并发应当让聚合吞吐上升。
2. **两次 token 之间的空隙没有被利用**——GPU 在等 CPU 专家时空转，prefill 期间 decode 整段冻结。
3. prefill 仍然串行：一次只有一个请求在读提示词，短请求排在长请求后面。

### 0.3 验收指标（A 道，改动前后同口径）

| 指标 | 现状（实测） | 目标 |
|---|---|---|
| 纯解码聚合吞吐（2 路 / 4 路） | 91 / 86 tok/s | 4 路 ≥ 130 tok/s |
| 单请求速度（4 路并存时） | 22 tok/s | ≥ 35 tok/s |
| decode 窗口 CPU 专家占比 | 33%（1 行）→ 38%（4 行） | ≤ 15% |
| prefill 期间 decode 的 TBT | 冻结 2.4–4.9 s，只有 yield 窗口能出 token | 稳定 ≤ 1.0 s（可配） |
| 1 路 128k prefill + 4 路解码：聚合 | 断崖（prefill 期间接近 0） | 不低于纯解码的 60% |
| greedy 输出一致性 | — | 逐 token 一致（采样路径统计等价） |

---

## 1. 现状事实（SSEStraBed 逐行复核，2026-10-21）

| 事实 | 位置 | 含义 |
|---|---|---|
| 引擎只有一个服务线程 | `generate.cpp:6075` `for (;;)` | prefill 与 decode 在同一线程交替，没有并行执行体 |
| decode 每次迭代一个窗口 | `generate.cpp:6078-6084` | 有活跃槽时跑一个窗口，窗口=全 48 层一遍 |
| prefill 是同步调用 | `generate.cpp:6831/6837` `sp.run(...)` | 返回前循环回不到 6076 跑 decode |
| 让出钩子 | `generate.cpp:6773-6801` `prompt_slot_steps` | 段 = `yield_chunks × chunk` = 2×8192；段间跑 12 个窗口 |
| chunk 实际值 | `generate.cpp:4426-4440` → 8192；日志 `4647` | 一块 ≈ 2.4 s @3.35k tok/s |
| 单 stage 不借专家槽 | `generate.cpp:4579` `first=-1`；`6666` `lend()` 跳过 | 单卡 lane 无 refill 成本；借槽只发生在 `--layer-split` |
| prefill 专家走 GPU 融合核 | `prefill.cpp:1971-2034`（fused + staging ring DMA） | 每个 chunk 把本层**全部**专家按 id 流进 GPU；不走 CPU 池 |
| decode 的 miss 专家走 CPU | `verify.cpp:1755-1830` 每层 `pool(...)` | 关键路径上的 CPU 段 |
| 没有批 prefill | `sp.run` 绑定单会话 `ss`；`in_lines` 无界 FIFO | 多 prompt 只能一个接一个 |
| serve 控制线串行 | `server.py:657-660/670/735-747` `self.ctl` | `BGEN`→`BADM` 一次一个；`BADM` 后 decode 才并发 |

---

## 2. 现在到底怎么并行，为什么聚合上不去（本版核心）

### 2.1 并行的真实形状：**时间片轮转，不是并行计算**

```
proxy :8080
  └─ lane A :8091  →  serve（每请求一个 Python 线程）
                        │  self.ctl 锁：一次只放一个请求做 BGEN→BADM（读 prompt + 准入）
                        ▼
                     engine（单线程 generate.cpp:6075）
                        循环：① 有活跃槽 → 跑一个 decode 窗口（48 层全过一遍）
                              ② 读到控制行 → 同步 sp.run 读 prompt（8192 token 一块）
                              ③ 段边界 yield 12 个窗口（让解码的人说几句话）
```

- **"并发"只发生在窗口内部**：一个窗口里 4 个槽各产生 1 个 token；
- 窗口之间、以及 prefill 与窗口之间，**没有重叠**：单线程顺序执行；
- 因此系统的并行度上限不是"4 路"，而是"每 22–46 ms 产出 4 个 token"。

### 2.2 一个 decode 窗口内部：GPU 与 CPU 的**逐层握手**

`verify.cpp:1755-1830`（链窗）/ `1683-1750`（单 token 窗）的结构：

```
cudaGraphLaunch(48 层的图)                // 一次提交全部层
for l in 0..47:
    GPU 跑到第 l 层的门铃 → seq++
    host 自旋等 seq（wait_flag_ge，单线程核，占 1 个 SM）
    host: pool(...)  ← CPU 专家池算“不在显存里的专家”（阻塞）
    host: flagA = l+1                       // 放行 GPU 继续第 l+1 层
```

**这就是空隙的来源**：CPU 专家这一段，GPU 停在门铃上（一个自旋核，`nvidia-smi` 显示 100% 但不算有效计算）。

### 2.3 实测：窗口成本随行数的变化（`step-stats-b.jsonl` + 引擎窗口日志）

**每个窗口的耗时（中位，`step-stats-b`，约 9.3 万个窗口）**

| 活跃槽 | 窗口中位 | 聚合吞吐 | 单请求速度 |
|---|---|---|---|
| 1 | 13.8 ms | 72 tok/s | 72 tok/s |
| 2 | 22.0 ms | 91 tok/s | 45 tok/s |
| 3 | 28.2 ms | 106 tok/s | 35 tok/s |
| 4 | 46.5 ms | **86 tok/s** | **22 tok/s** |

**分解（引擎日志 `strata batch:` 行，随机抽 1–4.6 行窗口）**

| 行数 | 窗口 | GPU-reach wait | CPU 专家 | CPU 占比 |
|---|---|---|---|---|
| 1.00 | 18.09 ms | 10.97 | 6.01 | **33%** |
| 1.99 | 21.79 ms | 13.31 | 6.95 | 32% |
| 3.85 | 45.12 ms | 25.04 | 18.14 | **40%** |
| 3.99 | 39.24 ms | 21.90 | 15.07 | 38% |

线性拟合（1→4 行）：`窗口 ≈ 11 ms（固定） + 7.05 ms × 行数`。
**推论：聚合吞吐的物理上限 ≈ 1/7.05 ms ≈ 142 tok/s，与开多少路无关。**

### 2.4 三个结构性原因

**① CPU 专家在关键路径上，且成本随"行数"线性增长。**
每行的路由不同 → miss 专家集合不同 → CPU 池逐层要算的行数随槽数增加。
GPU 那部分（dense 权重、常驻专家、attention）是**所有行共享**的，所以加行几乎不加 GPU 时间——
**新增的并发全部加在 CPU 这一段上**，聚合自然上不去，单请求速度按 1/行数 掉。

**② 采样流量把 MTP 投机整条通道关掉了。**
前端默认 `temperature=0.6`（`webapp/src/store.js`）→ 引擎 `sl.sampled = !req_sp.greedy`（`generate.cpp:7192`）
→ `chain_step` 里 `if (sl.active && sl.sampled) return one_token();`（`generate.cpp:5821-5823`）
→ **只要有一个采样槽，整组退回"一次一行"窗口**；链窗的验证是 greedy-only（`verify.cpp:1822`）。
代价：贪心时 S=4 链窗 174 tok/s，采样时退化成 86–106 tok/s。**这是当前最大的一笔"免费的损失"。**

**③ prefill 独占 GPU，且驱逐 decode 的热专家。**
`sp.run` 同步跑完一块 8192 token；期间只有段边界的 12 个窗口能出 token。
单卡不借槽（§1），真正的耦合是**专家缓存竞争**：prefill 每块把整层专家流经显存，把 decode 命中 92–94% 的热集合挤掉，
下一个窗口 miss 变多 → CPU 段变长 → 更慢。

### 2.5 空隙的账（为什么"填空隙"能直接换来吞吐）

- 纯解码：窗口的 33–40% GPU 停在门铃上；
- prefill：GPU 满载，但 decode 完全停摆（每 2.4 s 只有 ~0.35 s 的 yield 窗口）；
- 两者是**同一块 GPU 的两种闲置**，正好互补。

→ **把 prefill 的行塞进 decode 的窗口（或反过来），两边都能填掉对方的空隙。** 这就是 §4 的主线。

---

## 3. 论文给的答案与我们的映射

| 论文 | 机制 | 数字 | 对我们的映射 |
|---|---|---|---|
| **SARATHI**（arXiv 2308.16369） | decode-maximal batching：**融合所有线性算子，attention 各算各的** | LLaMA-13B/A6000：纯 prefill 234.8 ms；纯 decode 12.49 ms/token；混合 238.4 ms（**decode 降到 1.2 ms/token**） | 我们 decode 94% 时间在等专家 → 让 prefill 的专家流顺便算掉 decode 行 |
| **Sarathi-Serve**（OSDI'24） | stall-free batching：每轮先装 decode，再装**未完成的 prefill 块**，最后按 token 预算收新请求 | 朴素混合 TBT 恶化 28.3×；预算内切块后容量 2.6×/3.7×/5.6× | 我们的"预算"不该按论文的 256/512 取，见 §4.4 |
| Sarathi-Serve §4.3 | token 预算由 **TBT SLO 与切块开销**共同决定；**tile quantization**：chunk 257 比 256 慢 32% | — | 我们的 chunk 必须是 256 的倍数（8192 满足）；小 chunk 要先测固定开销 |
| **DistServe**（OSDI'24） | PD 分离 + goodput 最优放置；KV 传输在 NVLink/IB 下可忽略 | 7.4× 请求 / 12.6× SLO | **本轮不做**：我们没有 NVLink，两 lane 各 1 卡，分离会把解码容量减半 |
| **DeepInfer**（本地参考：`scheduler.hpp`） | 每 70/100 个 decode step 插一次 prefill；`PREFILL_WATERMARK=0.9` | — | 与我们 §4 的"迭代级插入"同形，可借鉴它的水位判据 |
| Mooncake / Splitwise / Llumnix | KV-cache 中心 / 相位拆分 / 动态迁移 | — | 需要跨卡 KV 通道，本轮不适用 |

**结论**：主线的形状由 SARATHI 直接背书——**只融合 MoE（线性算子），attention 保持两套**。
我们比 SARATHI 更有利的一点：**prefill 本来就把整层专家流进 GPU**，decode 的 miss 专家是它的子集，合流后 decode 的 CPU 段直接消失。

---

## 4. 主线方案 E1：混合窗口（MoE 合流，attention 分开）

### 4.1 目标形态

一个"超级步"= **一层**，同时推进两件事：

```
for l in 0..47:
    A) prefill：本 chunk 的 T 个 token 过第 l 层 attention      → R_p (T×D)
    B) decode ：R 个活跃行过第 l 层 attention                  → R_d (R×D)
    C) 行拼接 rows = [R_p ; R_d]（T+R 行）
    D) MoE：一次分组专家计算（prefill 的 ring 流式 + 常驻槽）
    E) 输出按行偏移散射回两个缓冲
```

- **attention 分开**（SARATHI 原文："fuse all the linear operations, while letting the attention
  computations for prefill and decodes happen separately"）；
- **MoE 与 dense 投影合并**：decode 行的专家权重已经在 prefill 的流式序列里，边际成本≈0；
- decode 行不再调用 `pool(...)` → **关键路径上的 CPU 段消失**；
- decode 的 TBT = 一个 chunk 扫完的时间（§4.4 选块大小）。

### 4.2 为什么这个改动在现有代码上可行（三个已有的"钩子"）

1. **prefill 已经有"按层推进"的骨架**：`prefill.cpp:1651` 的层循环是 chunk 循环的内层，
   状态（`m.mixed`、`m.ids`、`m.w`、`qsa_index`）都是成员变量，天然可以在层间暂停。
2. **引擎已经有一条"用 verify 窗口读 prompt"的路径**：`read_windows`（`generate.cpp:6554-6600`），
   短段（`--short-read 64`）本来就走 decode 的验证核读 token——说明**行式 prompt 读取在引擎里已有先例**。
3. **专家分组的输入就是"行表"**：`fused::group(m.ids, T*K, ...)`（`prefill.cpp:1985`）只认 ids 数组，
   decode 行的 ids 追加在后面即可，不需要新的 kernel 形状。

### 4.3 必要改动（按依赖顺序）

| # | 改动 | 位置 | 规模 |
|---|---|---|---|
| C1 | `Prefill` 增加 `begin_chunk(c0, tokens, T)` / `layers(l0, l1)`，把 chunk 循环拆成可重入的两段；chunk 级 setup（embedding、PLE 预读、ring 初始化）留在 begin，层循环可多次进入 | `prefill.cpp:1370-1651` | 中 |
| C2 | 调度器：引擎主循环新增"超级步"模式——每步推进 prefill 一层 + decode 一层；prefill 的 `should_stop` 在层边界检查 | `generate.cpp:6075` | 中 |
| C3 | decode 行接入 MoE：`fused::group` 的 ids 拼接 decode 行的路由结果；`src_dev`/输出加行偏移；散射回 `ver.final_R_all()` 的行 | `prefill.cpp:1971-2034`、`verify.cpp` 层循环 | **大** |
| C4 | decode 的 `pool(...)` 在混合窗口里跳过（该层已由 C3 覆盖）；非混合窗口保持原样 | `verify.cpp:1797/1724/1237/1959` | 小 |
| C5 | 数值一致性：MoE 的行顺序/累加顺序改变 → greedy 逐 token 对照 + 采样分布的 KL 抽检 | `tools/batch_chain_test.py` 形状复用 | 中 |
| C6 | 开关 `--mixed-batch=off\|moe`（默认 off），A 道 A/B | `generate.cpp` 参数表 | 小 |

### 4.4 token 预算：chunk 取多大

两个约束：

1. **TBT**：decode 行的 TBT ≈ 一个 chunk 的扫描时间。8192 → ≈2.4 s；2048 → ≈0.6 s；512 → ≈0.2 s + 固定开销。
2. **切块固定开销**：实测短 prompt（`step-stats-b`）：253 token 读 **1002 ms**、545 token 1167 ms、352 token 1150 ms
   → 固定项 ≈ 0.9–1.0 s（含 checkpoint、PLE、ring 启动）。**这个固定项是每请求的还是每 chunk 的，必须实测**（M0 第一件事）。

计划（待 M0 数据修正）：

| chunk | 预计 TBT | 预计 prefill 效率 | 用途 |
|---|---|---|---|
| 8192 | 2.4 s | 基准 | 今天的行为 |
| 2048 | 0.6 s | −0~10% | **默认候选**（TBT 落在"可接受"） |
| 512 | 0.2 s | 未知（固定开销可能吃掉 20–40%） | 交互式短 prompt |

**必须遵守**：chunk 是 256 的倍数（tile quantization，Sarathi-Serve §4.3：257 vs 256 差 32%）。

### 4.5 专家缓存策略（决定成败）

- 现状：全局 LRU；prefill 的流式专家把 decode 的热集合挤掉。
- 混合窗口后：**同一层的专家集合只取一次并集**，miss 数量小于两次独立读取之和；
- 仍需保护：给 decode 常驻专家一个**保留区**（20–30% 槽位不被 prefill 流式占用），或对流式专家采用**弱插入**
  （进缓存但放在 LRU 尾部/不插入头部）；
- 代码点：`expert_cache` 的插入/驱逐路径 + `host_res` 表；`lend()` 那套多 stage 逻辑不用动。

### 4.6 失败、取消、回滚

- prefill 取消（`should_stop`，`prefill.cpp:1370-1371`）在层边界检查，退出时把该 job 从队列移除；
- decode 的 commit 语义不变（每窗口提交一行）；
- 任何断言/崩溃 → A 道切回 b5；
- 混合窗口**只在有 prefill 待做时启用**，没有 prefill 时行为与今天逐字节一致（便于 A/B）。

---

## 5. 次主线 W1：把采样流量拉回投机链（最便宜的一笔）

**问题**：前端默认 `temperature=0.6` → `sl.sampled` → 链窗关闭（§2.4②）。**这是当前聚合吞吐偏低的直接原因之一。**

**做法（按风险从低到高）**

| 步骤 | 内容 | 预期 |
|---|---|---|
| W1-a | A 道上把 Web 默认温度改 greedy（或只对长会话 greedy） | 链窗恢复：S=4 → 174 tok/s（实测过） |
| W1-b | 让链窗支持采样行：`verify.cpp:1822` 的 greedy-only 放开到"每行独立采样 + 接受判定" | 采样流量也拿回 1.5–2× |
| W1-c | 打开 `--coupled-draft`（`STRATA_SPEC_COUPLED`），草稿按耦合采样提 | 接受率回落可接受范围 |

W1-a 是产品决策（影响输出风格），需要用户拍板；W1-b/c 是工程活，收益确定。

---

## 6. 次主线 W3：缩短关键路径上的 CPU 段

即使没有 prefill，纯解码也有 33% 的空隙。三条候选：

1. **提高命中率**：显存 23.3/24.5 GB，专家缓存已接近上限；可换更大 cache 的权重排布/压缩 KV。
2. **miss 专家改走 PCIe + GPU 计算**：日志里 PCIe 只占 2–3 ms/窗，CPU 专家占 6–15 ms；若把 miss 也流式到 GPU，
   关键路径可能砍半（需实测 PCIe 带宽余量；prefill 也在用 PCIe）。
3. **CPU 池批处理/流水化**：pool 现在是"每层一次阻塞调用"；把 miss 的集合合并成一次 dispatch（层内已合并），
   跨层不可行（有依赖）。

优先级：1 → 2 → 3，全部在 A 道做 A/B。

---

## 7. 观测（没有它无法验收）

| 层 | 指标 | 现状 | 要补 |
|---|---|---|---|
| serve `/metrics` | 真实队列深度 | `engine.waiting` 未导出；`live.queued` 恒 0 | `waiting`、每请求 phase、chunk 进度、429 计数 |
| 引擎日志 | 每窗口分解 | 已有 `strata batch:`（GPU-reach / CPU 专家 / commit） | 加 `rows_prefill`、`rows_decode`、`hit_rate`、`evicted` |
| 引擎日志 | 每 chunk | 只有 `prompt chunk auto` | 加 `job_id`、`chunk_idx`、`ms`、`experts_streamed`、`tokens_reused` |
| 停车缓存 | hit/miss/evict/bytes | 无计数 | 补计数（验证 §4.5） |
| 前端 | 聚合 tok/s / 单请求 tok/s / TBT | 已有实时表 | 加"窗口分解"小面板（可选） |

**口径提醒**：网页的"平均首字"是 `/infer/stats` 的 `AVG(ttft_ms)`，是**全部流量**的算术平均
（7 天 41,393 条：均值 319 ms、中位 12 ms、p90 96 ms、p99 6.5 s、最大 165 s），
其中 82% 是 ≤2k token 的短回合（缓存命中，12 ms 级）。**不能拿它和"冷提示 / 排队"场景的压测数字直接比。**

---

## 8. 实验矩阵与验收（全部在 A 道 8091）

**基线（改动前必须复测并固定，同一脚本、同一提示词、同一并发）**

| 场景 | 命令/方法 | 记录 |
|---|---|---|
| 单路贪心 512 token | 压测台 | tok/s、窗口分解 |
| 2/3/4 路贪心 | 压测台 | 聚合 tok/s、per-request、TBT p50/p95 |
| 2/4 路采样（temp 0.6） | 压测台 | 同上（预期明显更低） |
| 1 路 128k + 4 路解码 | 压测台 | prefill 期间 decode 的 TBT、断流时长、聚合 |
| 冷 prefill 32k/128k | 压测台 | 墙钟、固定开销（分块） |

**验收阈值**

| 阶段 | 通过标准 |
|---|---|
| M1 观测 | 能回答"谁在排队、排多久、CPU 段占多少"；与 `strata batch:` 数字对得上 |
| M2 采样链窗 | 4 路采样聚合 ≥ 130 tok/s；输出分布与基线无显著差异 |
| M3 混合窗口原型 | 4 路解码 + 1 路 128k：聚合 ≥ 纯解码的 60%；TBT ≤ 1.0 s；decode 的 CPU 段 ≤ 15% |
| M4 调优 | chunk 2048 下 prefill 墙钟 ≤ +10%；greedy 逐 token 一致 |
| 回滚 | 关 `--mixed-batch` 后与基线逐项一致（±2%） |

---

## 9. 风险与处置

| 风险 | 信号 | 处置 |
|---|---|---|
| 数值漂移 | greedy 对照出现不同 token | 关开关；定位归约顺序；不接受"差不多" |
| 专家缓存被冲垮 | decode 命中率 −10pp、CPU 段上升 | 保留区/弱插入；仍不行回退 |
| 显存不足（prefill 激活常驻 T×D） | OOM / init 失败 | chunk 折半；T=2048 时 2048×2048×4B=16 MB，可接受 |
| 单线程假设被破坏 | 崩溃/断言 | 回滚二进制 |
| 采样链窗的接受率过低 | 链窗吞吐 < 单 token 窗 | 关 W1-b，退回 W1-a |
| 压测把 A 道打满影响真实用户 | 前端 8091 变慢 | 压测窗口预约；只跑短时段 |

---

## 10. 里程碑

| 阶段 | 内容 | 人日 | 重启 A |
|---|---|---|---|
| M0 | 分块固定开销实测（512/1024/2048/4096/8192，热/冷）；全量基线 | 1 | 0 |
| M1 | 观测补齐（serve 指标 + chunk 日志 + 缓存计数） | 2–3 | 1 |
| M2 | W1 采样链窗（a→b→c） | 3–5 | 多次 |
| M3 | E1 C1/C2（super-step 骨架，仅 attention 分算、无合流） | 4–6 | 多次 |
| M4 | E1 C3/C4（MoE 合流 + 跳过 pool） | 8–12 | 多次 |
| M5 | 调优（chunk、缓存保留区）+ 验收 | 4–5 | 1 |

**决策点**：M4 若 4 路 + 1 路 128k 的聚合提升 < 10%，停止 E1，转 W1+W3。

---

## 11. 决策状态

| # | 事项 | 状态 |
|---|---|---|
| 1 | Web 默认温度改 greedy（拿回 MTP 链窗） | **已批准（2026-10-21）**；实现上只对 A 道模型 `qwen3.8-flash-fast` 生效，B 道保持原样 |
| 2 | TBT 目标（1.0 s / 0.6 s） | **暂不决定**。先做 M0 的"分块固定开销"实测，用数据给出两档的代价再选 |
| 3 | 混合窗口只影响 A 道 | 默认成立（B 道另一个进程、另一张卡、另一份配置） |

---

## 12. 附：chunk 是什么（给不熟悉推理形态的读者）

**一句话：chunk 是"读提示词时一次喂给模型多少个 token"。**

推理分两段：

1. **prefill（读提示词）**：把整段 prompt 一次性送进模型，算出所有位置的 KV，并产出第一个 token。
   计算量 ≈ `token 数 × 每 token 的权重读取`，是**吞吐型**工作（GPU 打满）。
2. **decode（生成）**：每次只喂 1 个新 token，跑一遍 48 层，产出下一个 token。是**带宽型**工作（每步读一遍权重）。

prefill 不一定要"一口气读完"：可以切成 `chunk = 8192` 个 token 一块，一块一块读。
**切块的意义是让 GPU 在读块的间隙去服务 decode**——否则一个 128k 的提示词会让所有人冻结 38 秒。

| 概念 | 我们的值 | 含义 |
|---|---|---|
| chunk | 8192（`--prefill auto` 选出来的） | 一次读 8192 个 token；本模型 ≈ **2.4 s** |
| yield 段 | 2×chunk = 16384 | 每读 16384 token 让出一次，跑 12 个解码窗口 |
| 固定开销 | 0.9–1.0 s/次（**待测是每请求还是每块**） | 实测：60 token 的提示词也要 ~1.0 s（2026-10-21 A 道探针）；253 token 同样 1.0 s |
| tile 对齐 | chunk 必须是 256 的倍数 | 论文实测 257 vs 256 差 **32%**（tensor core 分块） |

**为什么不能无限切小**：每块都有固定开销（权重几何切换、专家 staging ring 启动、checkpoint），
块越小，固定开销占比越高。所以"块大小"是 **TBT（多路时的出字间隔）** 与 **prefill 效率** 的折中。
M0 要测的就是这条曲线：512 / 1024 / 2048 / 4096 / 8192 各读 32k，看墙钟和固定项。

---

## 13. 附：为什么不是"给每个算子加锁"

用户直觉：*每个算子加锁、算完立刻接下一个，GPU 永远不闲*。这个直觉对了一半，但实现形态不是锁。

**① 单个请求内部不可能重叠。** 第 l+1 层必须等第 l 层的输出（数据依赖），attention 必须等 QKV 投影。
算子级流水只在"独立请求之间"才存在。

**② 跨请求的算子级并发（多 CUDA 流）收益很小。** 两个流各跑一半行，读的权重总量不变（decode 是带宽 bound），
还要多付 kernel launch + 同步开销（每次 2–10 µs × 48 层 × N 流）。GPU 不会因此多出带宽。

**③ 正确的形态是"步级调度"（continuous batching）**：每一步把所有**可运行的行**（各请求的 decode 行 +
prefill 块的行）装进**同一批算子**，一次跑完。这就是 Orca/vLLM/Sarathi 的做法，也是本方案 E1 的形态。
它比"每个算子加锁"更彻底：不是让两个算子并行，而是让一个算子有更多行可算，从而摊薄固定开销。

**④ 我们真正的串行点不在算子之间，在这三处**（§2）：

| 串行点 | 位置 | 锁/机制 |
|---|---|---|
| 一次只读一个 prompt | serve `self.ctl`（`server.py:670`） | 请求级锁（**真正该去掉的锁**） |
| 引擎单线程 | `generate.cpp:6075` | 没有并发执行体 |
| 每层 GPU 等 CPU 专家 | `verify.cpp:1797` 门铃握手 | 数据依赖 + CPU 关键路径 |

其中第三处才是"GPU 空转"的主因：它不是锁，而是**必须在 GPU 之前算完的 CPU 工作**。
填它的唯一办法是让 GPU 同时有**别的独立工作**（另一个请求的 prefill 行）——这就是混合窗口。

---

## 14. 附：350 tok/s 从哪来——带宽账与提速路线

### 14.1 一条公式

decode（小批量）是**内存带宽 bound**，不是算力 bound：

```
tok/s ≈ 有效带宽 / 每 token 必须读的权重字节
```

**本模型的真实账（2026-10-21 逐张量实读 GGUF，不是估计）**

- 两个权重文件合计 **75.84 GB** = **47.04 GB 流式权重** + **28.80 GB `per_layer_token_embd`**
  （320,001,536 × 160 的查表，IQ4_NL；每 token 只查几行，**不参与每 token 的带宽账**）。
- 48 层 = **36 层 SSM/GDN（线性注意力） + 12 层全注意力（QSA，带 indexer）**。
- 512 专家/层、top-10、专家 FF 640、n_embd 2560、上下文 256K。

| 每 token 必须读的权重 | 字节 |
|---|---|
| 专家（47 GB 里约 44 GB 是专家，取 10/512） | **~0.86 GB** |
| 非专家（attn / ssm / hc 超连接 / shared 专家，48 层全读） | **~3.0 GB** |
| **合计** | **≈ 3.9 GB** |

RTX 4090D 显存带宽 ≈ **1008 GB/s** → **理论上限 ≈ 250 tok/s**。

**实测（A 道，同日）：**

| 场景 | 专家命中率 | 实测 | ms/token |
|---|---|---|---|
| 冷启动短请求（60 token 提示词） | 75.4% | **65.4 tok/s** | 15.3 |
| 热缓存 | 97–98% | **105–117 tok/s** | 8.5–9.5 |
| 长会话 | 89–92% | ~100 tok/s | 10.0 |

**斜率是决定性的**：命中率 +22pp → 每 token 快 6.3 ms；对应 miss 字节差 ≈ 0.19 GB
→ **≈30 GB/s**，正好是 PCIe 4.0 x16 的实测带宽（`nvidia-smi` 空闲时显示 Gen1，
负载时实测为 **Gen4 x16**，已抓取确认）。

⇒ **每丢 1 个百分点命中率 ≈ +0.3 ms/token ≈ −3% 速度。**

**结论：不是"显卡不行"，是 3.9 GB/token 的底子（上限 250）+ miss 走 PCIe 的慢路径（实测 100）。**
miss 是唯一可观的旋钮；命中率到 99% 才能把 15.3 ms 压到 9 ms 附近。

### 14.2 对照：为什么 qwen-27B 在 GPU 上只有 30–40 tok/s

| 模型 | 每 token 权重 | 本机/该卡理论上限 | 实测合理值 |
|---|---|---|---|
| Qwen 27B dense，FP16（54 GB，4090 装不下） | 54 GB（退到主机内存） | <20 tok/s | 5–15 |
| **Qwen 27B dense，4-bit（~14 GB，全在显存）** | 14 GB | 1008/14 ≈ **72 tok/s** | **30–40** ✔ 与你的实测吻合 |
| 7B dense，4-bit | ~3.5 GB | ~290 tok/s | 200–250 |
| **本模型（48 层 MoE + SSM 混合）** | **3.9 GB** | **~250 tok/s** | **65–117**（miss 拖住） |
| 云端 flash 档 MoE（active ~3B、4-bit，H100 3.35 TB/s，大批量） | ~1.5 GB | 2000+ 聚合 | **单流 350** ✔ 合理 |

**所以 350+ tok/s 不神秘**：它=「每 token 只读 1–2 GB」+「全在显存」+「H 系列 3 TB/s 带宽」。
三者缺一不可。dense 27B 第一天条就过不去（要读 14 GB），30–40 tok/s **不是框架问题，是物理**。
反过来说：**想让本机上 300+，只能从"减少每 token 字节"下手**——降量化、减 dense 层、或换更小的模型；
靠调调度/加并发最多把 100 推到 130–150。

### 14.3 提速路线（按性价比排序，全部在 A 道验证）

| 优先级 | 手段 | 预期 | 代价 |
|---|---|---|---|
| P0 | **命中率 → 99%**：热点专家常驻（已有 24576 对的 profile）、按层分配槽位、冷请求预热 | 每 +1pp ≈ −0.3 ms ≈ **+3%** | 低（策略/配置） |
| P0 | **miss 预取/重叠**：按层 profile 预取下一层的高频专家，让 DMA 与 attention 并行 | 把 3–7 ms 的串行 miss 压到 1–2 ms | 中（要改 fetch_dma 的时机） |
| P1 | **投机**：greedy 链窗（已批准）+ 采样链窗 | 每步多出 1–2 个 token ≈ 1.5–2× | 中 |
| P1 | **混合窗口**（本方案 §4）：把 CPU 专家段用 prefill 行填满 | 并发聚合 +30–60% | 大 |
| P2 | **更多显存**：第二张卡 layer split（专家槽 ×2 → 命中率 97%+） | +2–3 ms/token | 要动部署形态，暂不做 |
| P2 | **减字节**：更低比特量化 / 换 active≤2 GB 的模型 | 直接到 200–350 | 模型决策（掉质量） |

**注意优先级**：P0 的两条是**单路速度**，P1 的两条是**并发/吞吐**。当前最痛的是单路只有 100（上限 250），
所以先做 P0；混合窗口解决的是"多路比单路还慢"，不解决单路上限。

**M0 必须先测的三件事**（决定上面哪条真的有效）：
1. chunk 固定开销是每请求还是每块（512/1024/2048/4096/8192）；
2. 命中率 vs 单 token 时间的完整曲线（人为缩小 cache 槽位，验证 0.3 ms/pp 的线性）；
3. miss 走 CPU 池 vs 走 PCIe+GPU 各自的毫秒数，以及能否用"预取下一层热门专家"盖住。

---

## 附：关键代码位置速查

| 主题 | 位置 |
|---|---|
| 引擎主循环 / decode 窗口 | `generate.cpp:6075-6084` |
| 同步 prefill 调用 | `generate.cpp:6831/6837` |
| 让出（段边界） | `generate.cpp:6781-6801`；段长 `6773-6776` |
| 短段用窗口读 prompt | `generate.cpp:6546-6600`（`--short-read 64`） |
| chunk 选择（auto=8192） | `generate.cpp:4426-4440`；日志 `4647` |
| 采样槽禁用链窗 | `generate.cpp:5821-5823`；`7192` |
| 单 stage 不借槽 | `generate.cpp:4579`、`6666` |
| prefill chunk/层循环 | `prefill.cpp:1370-1371`、`1651` |
| prefill fused experts | `prefill.cpp:1971-2034`；staging `1520-1526` |
| decode 链窗逐层握手 | `verify.cpp:1755-1830`（门铃 `wait_flag_ge`） |
| decode CPU 池调用 | `verify.cpp:1724`（单 token）、`1797`（链）、`1959`（批量轮询） |
| 门铃自旋核 | `kernels/cuda/verify_kernels.cu:615`（`<<<1,1>>>`） |
| serve 控制线锁 | `server.py:657-660/670/735-747` |
| 停车驱逐 | `generate.cpp:5106`、`conversation_cache.hpp:268-288` |
| 路由/超时/failover | `rag_proxy.py:189-213`、`1741`、`1834-1845` |
---

## 实施进度（2026-10-31 深夜，agent，未部署未重启）

**C1+C2+C6 已实现**（`--mixed-batch=off|interleave`，默认 off=行为逐字节同旧版）：
- C1 采用「层粒度暂停门」实现（未做 begin_chunk/layers 大搬迁）：`Prefill::gate_*`
  （prefill.cpp），run() 主体原封为 run_impl + 结束守卫；worker 线程在每个层循环顶部停驻。
- C2 serve 侧 `mixed_slot_read`（generate.cpp）：预取读跑在工作线程，serve 线程每
  `--mixed-seg`(默 8) 层把它按停，跑 `--mixed-windows`(默 2) 个解码窗口再放行。
- 测试 `prefill_gate_test`（布防/停驻/放行/结束竞态/看门狗）绿；spec/iq/非 GPU 单测全绿。

**一处更正（重要）**：本稿 §1 说「单 stage 不借专家槽、单卡 lane 无 refill 成本」——
对现码不成立。单卡 lane 批量读同样借用专家缓存尾部 `[first_now, slots)` 放 chunk 缓冲
（generate.cpp: `if (chunk > 0) { p.first = slots - part_slots(...) }`，只有多 GPU 自有缓冲分支才置 -1）。
所以交错模式**不能**按本稿设想直接跳过 refill/lend（每次暂停 refill ~300ms 也不可行）。
实际方案：借用整段读取期间**持续持有**，改用新增的 `ExpertCache::set_reserve_tail(first)`
把「新准入」钳在借出区之前（global 游标与 per-layer 配额两条 admit 路径都钳），
lend 时设、refill 时清。安全性论证（代码复核）：批窗口路径不 spawn adapt、
纯批阶段 pending 恒空 ⇒ 暂停窗口期间 host_res/缓存**只增不删**，且新增只落在
从未占用的 next_free_ 槽 ⇒ worker 恢复后本 chunk 已建 seq 的「槽 X 仍装专家 E」假设全程成立。

**C3（MoE 行合流）未动**——它的收益预估依赖每窗腿分解数据；腿分解遥测
（step-stats `legs` 字段）与 `--mtp-chain-floor` 实验开关在同一二进制里，待低峰重启带上。

---

## MTP 深度扫描定论与灰度（2026-10-31 晚，北京时间）

**受控五臂（lane B 普道，客户端聚合中位 tok/s；A2 起为修复宽窗内核后的数据）：**

| 臂 | 配置 | greedy×4流 | sampled×4流 | sampled×2流 | 链窗存活 |
|---|---|---|---|---|---|
| A0 | 现网默认（规划器自选） | 23.5 | 31.1 | 47.8 | 混合（4 槽组被 varlen 锁 L=1：4011/4011 窗） |
| **A2** | **floor=2, rows=8（安全预算）** | **51.1** | **55.9** | **61.8** | **全程 chain，零 chain_off** |
| A3/A4/A5 | floor=3/4/5, rows=12/16/20 | 死亡循环（见下） | | | 宽窗静默挂死→看门狗杀 |

**定论：并发下的 MTP 最优深度 = 2**（8 行预算内）；贪心 4 流 +117%、采样 4 流 +80%、2 流 +30%。
深度 ≥3 必须开宽窗（S=4 时 L=3 即 12 行），而宽窗在 mmvf 三处修完后**仍有下一个静默挂死点**
（症状：链形捕获后无声死、无异常行；v4/v5/diag2 一致）——**推迟**，另立课题（compute-sanitizer 定位 +
verify_wide_t_test 扩到 12/16/20 行覆盖；嫌疑清单见宽窗审计：图键 4bit 打包【已修】、last_pos_b_ 定长
【已修】、GDN host 闸门 exit【latent】、CPU iq 默认截 8 行【latent，任务分块保护】）。

**已灰度（lane B）**：`--mtp-chain-floor 2`（二进制 = build/strata，含 step-stats 腿分解、chain-floor、
E1-C1/C2 交错默认关、宽窗 mmvf×3 分块、图键 64 基、last_pos_b_ 扩容量）；lane A 保持默认，24h 观察后议推广。

**顺带的网关加固（rag-proxy，已生效）**：车道就绪门 `lane_ready()`（读 /v1/status.loaded）——
重载中的 lane **监听并 hold 请求**，TCP 探活看不见，曾把公网 chat 挂 25s+（model_routes 钉普道）；
现在钉道未就绪自动改投兄弟道，粘性复用同判；`"lane_ready_gate": false` 一键回退。
另发现 serve 两处 shutdown 竞态（death_note proc None【已修】、close() BrokenPipeError【未修，仅崩溃循环噪音】）
与批量 prefill 的 layer-1 稀有挂起（b7 既有，独立课题）。
