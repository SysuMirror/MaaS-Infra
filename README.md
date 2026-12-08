# SSE-Strata：长上下文 LLM 推理服务

> **一台 2×RTX 4090D 容器上的自建生产级推理服务**：双通道并行、256K→512K 长上下文、多模态、零停机运维。
> 目标很朴素——资源是固定的（一个 GPU Pod、**32 核 CPU 配额**、216 GiB 内存、一个公网端口），**服务质量靠工程挣出来**。
>
> 状态：**在线运行中** · 公网出口 `https://ai.ssemarket.cn` · 协议：OpenAI + Anthropic 双兼容
>
> **新同学 / 新 agent 请先读 [`.agent/goal.md`](.agent/goal.md)（项目目标）与 [`docs/项目背景与问题总览.md`](docs/项目背景与问题总览.md)（上手指南）。**
> 线上此刻跑的是什么：[`docs/reports/CURRENT-VERSION-2026-10-24.md`](docs/reports/CURRENT-VERSION-2026-10-24.md)。

---

## 它解决什么问题

想要自己的 LLM 服务，但只买得起/只分得到少量 GPU。直接部署开源推理引擎会遇到三堵墙：

| 墙 | 本项目的解法 |
|---|---|
| **并发墙**：单实例串行，多人同时用互相排队 | 卡内 4 批槽 + 双卡双通道 + 网关分流与 failover，三层并行 |
| **窗口墙**：原生 256k，用户粘贴超长文直接 400 拒收 | 网关窗口守卫 + 文档自动抽取截断；实验道已验证 512K；1M 路线在算内存账（RAG 检索组装保留可回滚） |
| **质量墙**：自建服务没人信——快不快、准不准、稳不稳全靠嘴说 | 自建压测台 + 标准数据集（NIAH / BABILong）+ 浸泡 / 崩溃注入 + 逐窗口引擎自观测，**每个数字有出处** |

这是个**团队实训项目**，三层递进：**① 学习（读懂链路与引擎源码）→ ② 改造推理引擎（当前主线）→ ③ 扩展模型**。

## 能力一览（全部实测，非宣传值；口径见各报告）

| 能力 | 实测 |
|---|---|
| 解码速度 | 快道独处 **98–107 tok/s**；普道 3 路并发 **119 tok/s**（聚合）；贪心默认后 TTFT −10.1%、ITL −7.4%（10-22） |
| 并发形态 | 每卡 4 批槽 × 2 卡（实测 S=4 为本卡最优）；门口排队不拒绝（TTFT 排队而非 429）；会话隔离经测试验证 |
| 长上下文 | 对外有效窗口 256K（网关守卫）；实验道 512K 实测单条 353k token 正确作答、2×199.5k 并发无退化（10-22）；文档自动抽取按预算头尾截断 |
| 协议与模态 | OpenAI `/v1/chat/completions` + Anthropic `/v1/messages`；流式；多模态（单图 ≤1024 token）；思考模式与预算守卫；PDF/DOCX/XLSX/CSV 自动识别 |
| 稳定性 | 浸泡 189 请求 0 错误；崩溃注入 418s 自愈；pod 重建自动拉起；lane 重启期间网关 failover 19 次改投 **0 个 502**（10-21） |
| 可观测 | 网关 `/health` `/concurrency`（每在途请求）；引擎逐窗口 StepStats / 计划不变量检查；全量推理留档 → MinIO（已 26k+ 条） |

**诚实的边界**（我们公开自己没做到的）：
- **prefill 全局串行**是最大瓶颈：单卡读 258k 提示词 ≈ 82 s，prefill 期间在途 decode 被饿到 ~10 tok/s。
  根因已定位到源码级（serve 锁 / 单线程读 / 专家缓存竞争），修复方案 M2/M3 在排期（见 `docs/plans/`）。
- **1M 未达成**：512K 是实验值且内存悬顶（剩 31 GiB）；RAG 时代的 1M 检索在散落事实档只有 BABILong 2/15，已关闭。
- **投机解码与采样耦合**：`temperature>0` 会让整组退回逐 token（62 vs 98 tok/s）；前端默认已改贪心，这是产品取舍。

## 架构

```
用户 ──https://ai.ssemarket.cn──► frps 中继 ──► Pod :8080
                                                │
                                    网关 rag-proxy（唯一公网面）
                  模型分流 · 窗口守卫 · 思考守卫 · 文档抽取 · failover · 推理留档
                      │                              │
            strata-a 快道 :8091              strata-b 普道 :8092
            GPU0 · 轻交互低延迟              GPU1 · 长上下文/批量
            （10-22 起兼作引擎实验道）        （对外主力，不因实验重启）
                  （引擎只听回环，外部不可达）
```

- **模型**：Qwen3.8-Flash-Next（IQ3_XXS 量化，24G 显存内），Strata 引擎（自编译 SSE fork）。
- **引擎参数要点**：MTP 投机解码（4 token 草稿链）· `--batch 4` 批槽 · 会话停车缓存 · `--pool-workers 13` + `taskset` 钉核防节流与踩核。
- **改造工作副本**：`~/SSEStraBed`（引擎源码 + `switch_engine.py` 切换/回滚工具链）；Python 服务层 `~/Strata/serve/` 改它不用重编引擎。

## 快速开始

```bash
# OpenAI 协议（模型名 qwen3.8-flash = 普道；qwen3.8-flash-fast = 快道）
curl https://ai.ssemarket.cn/v1/chat/completions \
  -H "Authorization: Bearer <API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.8-flash","messages":[{"role":"user","content":"你好"}],"stream":true}'
```

Anthropic 协议同端点 `/v1/messages`。多模态走标准 `image_url` base64。API key 由管理员发放。
超窗请求会被网关本地结构化拒绝（带实测计数），客户端需自行控制在 256K 内。

## 仓库结构

```
docs/        文档：定位与全景 / 部署 / 方案 / 测试报告 / 周报 / 工作日志
rag-proxy/   网关（分流/守卫/文档抽取/failover/留档）—— :8080 公网面
bench/       压测台：10 场景 / 速度矩阵 / NIAH / BABILong / 浸泡 / 崩溃注入 / 逐窗口基线
tools/       工具脚本（下载套件、MinIO 归档、批处理实验）
archive/     回滚补丁、二进制存档、源码快照
deploy/      supervisord 配置与引擎 profile/二进制（pod 重建自动拉起服务）
SSEStraBed/  引擎改造工作副本（C++ 源码 + 切换工具链）
YatTerra.md  运行平台（K3s 容器）规范副本
```

引擎原始 fork（`Strata/`）与模型权重不在本仓库（体积/许可原因）；复现要点见 `docs/deployment/`。

## 文档地图

| 想了解 | 去读 |
|---|---|
| 我们在做什么、做到什么程度（**先读这个**） | [`docs/项目定位与服务全景.md`](docs/项目定位与服务全景.md) |
| **线上此刻跑的是什么**（逐值快照） | `docs/reports/CURRENT-VERSION-2026-10-24.md` |
| 下一步要干什么（主线与排期） | `docs/项目定位与服务全景.md` §10、`docs/plans/ENGINE-OPTIMIZATION-PLAN-M0-M4-2026-10-21.md` |
| 最近一周干了什么 | `docs/周报/周报-2026-W43.md` |
| 部署全过程与踩坑 | `docs/deployment/STRATA-DEPLOYMENT.md`、`POD-ENV-NOTES.md` |
| 网关机制权威描述 | `rag-proxy/README.md`、`rag-proxy/技术文档-RAG网关-2026-10-08.md` |
| 1M 精度全量实测详版（RAG 时代） | `bench/1M上下文精度测试报告-2026-10-07.md` |
| 完整文档索引（含旧→新路径映射） | [`docs/README.md`](docs/README.md) |

---

*最后更新：2026-10-24。运行环境：YatTerra 平台 K3s GPU 容器（2× RTX 4090D / **32 核** / **216 GiB**）。*
