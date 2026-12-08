# 论文下载清单（2026-10-21）· prefill 并发 / PD 分离 / 长上下文服务

> 用途：给「并发阶段 prefill 串行」的改造找参考实现与可引用数字（报告 `docs/reports/PREFILL-CONCURRENCY-STUDY-2026-10-21.md`）。
> 本 Pod `raw.githubusercontent.com` 与 `arxiv.org` 均不可达（WebFetch 被拦、curl 超时），所以需要你从外网下载。
> **放这里**：`/home/cloud/docs/references/papers/`，文件名用下面的「建议文件名」，PDF 原样即可（不要解压/改写）。
> 优先级：**P0 = 直接决定我们方案怎么设计**；P1 = 佐证数字与边界条件；P2 = 拓展视野、暂不落地。

---

## P0 · 必读（4 篇）

| # | 标题 | 作者 / 机构 | 会议 / 年份 | 链接 | 建议文件名 | 我们要它回答什么 |
|---|---|---|---|---|---|---|
| 1 | **Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve** | Amey Agrawal 等，Georgia Tech + Microsoft Research India | OSDI 2024 | arXiv:2403.02310 · https://arxiv.org/abs/2403.02310 | `sarathi-serve-osdi24.pdf` | chunked prefill + stall-free batching 的**token 预算怎么定**、decode 不停顿的判据、uniform batch 的实现细节；2.6×/3.7×/5.6× 容量的实验条件 |
| 2 | **SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills** | Amey Agrawal 等 | arXiv 2023 | arXiv:2308.16369 · https://arxiv.org/abs/2308.16369 | `sarathi-chunked-prefills-2023.pdf` | 前作：为什么「decode 搭 prefill 的车」、chunk 大小与 TBT 的定量关系（Sarathi-Serve 的理论来源） |
| 3 | **DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving** | Yinmin Zhong 等，PKU | OSDI 2024 | arXiv:2401.09670 · https://arxiv.org/abs/2401.09670 | `disserve-osdi24.pdf` | PD 分离的**资源配比模型**与 goodput 定义；KV 传输开销的实测口径（我们判断「2 lane 值不值得拆」要用） |
| 4 | **DeepSeek-V3 Technical Report** | DeepSeek-AI | arXiv 2024（持续更新） | arXiv:2412.19437 · https://arxiv.org/abs/2412.19437 | `deepseek-v3-tech-report.pdf` | 大规模 MoE 的 EP/专家并行与 PD 分离部署经验；对照我们「专家主机分页」的取舍 |

## P1 · 强烈建议（4 篇）

| # | 标题 | 作者 / 机构 | 会议 / 年份 | 链接 | 建议文件名 | 我们要它回答什么 |
|---|---|---|---|---|---|---|
| 5 | **Orca: A Distributed Serving System for Transformer-Based Generative Models** | Gyeong-In Yu 等，Seoul National Univ. | OSDI 2022 | https://www.usenix.org/conference/osdi22/presentation/yu | `orca-osdi22.pdf` | iteration-level scheduling（continuous batching）的原始定义；我们批槽的「祖先」 |
| 6 | **Efficient Memory Management for Large Language Model Serving with PagedAttention** | Woosuk Kwon 等，UC Berkeley | SOSP 2023 | arXiv:2309.06180 · https://arxiv.org/abs/2309.06180 | `vllm-pagedattention-sosp23.pdf` | vLLM 的块管理与抢占（recompute/swap）；对照我们的停车快照与驱逐策略 |
| 7 | **SGLang: Efficient Execution of Structured Language Model Programs** | Lianmin Zheng 等，UC Berkeley | NeurIPS 2024 | arXiv:2312.07104 · https://arxiv.org/abs/2312.07104 | `sglang-radixattention-neurips24.pdf` | RadixAttention 前缀树 + overlap scheduler；我们的「前缀检查点」可以向树形复用升级 |
| 8 | **Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving** | Ruoyu Qin 等，Moonshot AI + 清华 | FAST 2025 | arXiv:2407.00079 · https://arxiv.org/abs/2407.00079 | `mooncake-fast25.pdf` | KVCache 池化与 PD 分离在真实负载下的收益（+75% 真实 / +525% 模拟）；判断我们的 8 GiB 停车缓存是否该走池化 |

## P2 · 选读（4 篇，不影响本轮决策）

| # | 标题 | 作者 / 机构 | 会议 / 年份 | 链接 | 建议文件名 | 我们要它回答什么 |
|---|---|---|---|---|---|---|
| 9 | **Splitwise: Efficient Generative LLM Inference Using Phase Splitting** | Pratyush Patel 等，Microsoft | ISCA 2024 | arXiv:2311.18677 · https://arxiv.org/abs/2311.18677 | `splitwise-isca24.pdf` | 用不同机器分别跑 prefill/decode 的机器级方案；与 DistServe 互补 |
| 10 | **Llumnix: Dynamic Scheduling for LLM Serving** | Biao Sun 等，阿里云 | OSDI 2024 | arXiv:2406.03243 · https://arxiv.org/abs/2406.03243 | `llumnix-osdi24.pdf` | 多实例间**动态迁移请求**；我们有 A/B 两条 lane，这是「跨 lane 调度」的参考 |
| 11 | **Prompt Cache: Modular Attention Reuse for Low-Latency Inference** | In Gim 等，Yale | MLSys 2024 | arXiv:2311.04934 · https://arxiv.org/abs/2311.04934 | `prompt-cache-mlsys24.pdf` | 模块化前缀复用；对应我们「检查点密度 + 停车快照」的设计 |
| 12 | **AlpaServe: Statistical Multiplexing with Model Parallelism for Deep Learning Serving** | Zhuohan Li 等，UC Berkeley | OSDI 2023 | arXiv:2302.11665 · https://arxiv.org/abs/2302.11665 | `alphaserve-osdi23.pdf` | 多模型/多副本在同一 GPU 池上的统计复用；对应我们「两条 lane 怎么分工」的问题 |

---

## 下载与放置约定

1. 目录：`/home/cloud/docs/references/papers/`（不存在就新建；这些 PDF 会进 MinIO 备份，不进 git）。
2. 文件名严格用上表「建议文件名」，我在报告里按这个名字引用，省得再对一遍。
3. 如果某篇 arXiv 页面只有 v1/v2，随便哪个版本都行；**Sarathi-Serve 与 DistServe 请优先 OSDI 正式版**（如果有 USENIX 的 PDF）。
4. 下载完在下面回一行「已到」即可，我会做三件事：
   - 逐篇提取「机制 / 假设 / 数字 / 适用条件」，写进 `docs/reports/PREFILL-CONCURRENCY-STUDY-2026-10-21.md` 的参考层；
   - 对照我们的引擎（`SSEStraBed`）标出可落地的钩子与不可照抄的前提；
   - 把结论补进书稿 09 章与 `docs/notes/agent-qa.md`。
5. 如果某篇拿不到（付费墙/撤稿），跳过并告诉我编号；P0 里 **1、2、3** 三篇是本轮方案设计的硬依赖。

## 已有、无需下载

- DeepInfer 源码快照（含 `scheduler.hpp` / `mtp_varlen.hpp`）：`/home/cloud/docs/references/deepinfer-2026-10-20/code/`。
- DeepInfer 部署 Q&A 摘录：`/home/cloud/docs/references/deepinfer-2026-10-20/qa.txt`。
- 本项目书稿 09 章（prefill 串行点与旋钮）：`/home/cloud/book/09-prefill-最大的瓶颈.md`。
- 本轮分析报告：`/home/cloud/docs/reports/PREFILL-CONCURRENCY-STUDY-2026-10-21.md`、
  `/home/cloud/docs/reports/WHY-NO-GAIN-2026-10-21.md`。