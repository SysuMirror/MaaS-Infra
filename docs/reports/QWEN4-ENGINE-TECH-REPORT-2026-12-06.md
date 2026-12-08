# Qwen4-35B-A3B 推理引擎改造技术报告

日期：2026-12-06 · 硬件：2× RTX 4090D 24GiB（GPU0/1 layer-split）+ 共享 GPU2 · 服务：ai.ssemarket.cn

---

## 1. 部署版本与配置

| 项 | 值 |
|---|---|
| 模型 | Qwen4-35B-A3B（40 层 / 256 专家 top-8 / hidden 2048 / GDN+QSA 混合 / 1M 上下文） |
| 量化 | **IQ3_XXS**（experts ~3bpw；trunk/embedding BF16/IQ4_NL） |
| 引擎 | Strata fork `legacy-0.1.61`，分支 `feat/sharedkv-radix`，build `cuda-compile-q4lite` |
| 生产 profile | `qwen4-iq3-2gpu` = **contiguous host KV**（分页 OFF）+ prompt-cache + SharedKV |
| 并行 | 双卡 layer-split（CUDA0 层 0-19 / CUDA1 层 20-39），batch 8，2 batch-groups |
| 投机 | 原生 MTP（Q4_0 sidecar）spec 4 |
| 公网 model_id | **qwen4-35ba3b**（rag-proxy :8080 → 引擎 :8093） |
| 正确性 | 17×23=391 / 3+5=8 / 10+5=15 / 2024 / 北京 全对 ✅ |

> 分页（PagedAttention host block pool）为省 host RAM 的优化，因 mode-1 KV bug 暂不启用（见 §6）。

## 2. 引擎改造清单（做了什么）

1. **专家驻留修复**：expert cache quota 按 owned 层（`cache_own_layers=split_at[0]`）而非全 40 层分配 → 两阶段 **100% 专家驻留、零门铃**（改造前 CUDA0 仅 61% 驻留、跑 host 门铃自旋图，nvidia-smi 假 99%）。
2. **融合批量 QSA**：流式 KV 下把 scores/topk/attention 融合 + 逐 slot resolve，替代 ~200 launch/step 的逐行串行。
3. **分块预填充 + 连续批处理**：piped+batch 默认 8192 chunk，预填充与解码交错 → 准入停顿 2319ms→267ms，预填充期间解码 20→91-218 rows/s。
4. **SELF_COMMIT / batch_mtp 门控修复**：PIPED_MTP 时不默认 SELF_COMMIT；piped MTP 不可用时重 gate batch_mtp，释放空转草稿器。
5. **原生多量化 MTP**：`native_expert_grouped` 支持 Q8_0/Q4_0/Q4_K/IQ/BF16 sidecar → 接受率 36%→63%，单流 112→152。
6. **前缀缓存**：prompt-cache + conversation-cache（park/restore）→ 缓存命中 TTFT 大幅降低（1M 106×）。
7. **SharedKV 零拷贝前缀共享**（host_delta 字节增量 + COW + donor-lock）：实验 opt-in。
8. **PagedAttention host block pool**（按需分配替代每会话连续 max_cells）：实验，**mode-1 bug 未修好**（§6）。
9. 自适应显存 `--kv-resident auto`、RoPE 共享、设备侧 split overlap。

## 3. 加速原理

- **MoE 解码是带宽 bound**：专家权重驻留 VRAM 消除 PCIe 门铃取数（最大杠杆）。
- **MTP 投机解码**：草稿头一次提多 token，接受率 63% → 单流吞吐↑。
- **连续批处理 + 分块预填充**：长 prompt 不阻塞在途解码 → 并发聚合↑、尾延迟↓。
- **前缀缓存**：agent 多轮/共享系统前缀复用 KV → TTFT 从秒级到毫秒级。
- **融合 QSA kernel**：减少 launch 开销与主机往返。

## 4. 当前速度（空载实测，contiguous）

**单流上限 203.7 tok/s**（纯解码峰值）；TTFT 短 prompt 0.04–0.33s。

| 并发 | 聚合 tok/s | 单路中位 | TTFT中位 |
|---|---|---|---|
| 1 | 177 | 180 | 0.05s |
| 2 | 269 | 138 | 0.10s |
| 4 | 376 | 97 | 0.17s |
| 8 | **702** | 92 | 0.31s |
| 16 | **716** | 91 | 3.64s |

**长上下文 TTFT（冷 / 缓存）**

| 上下文 | 冷 | 缓存 | 加速 |
|---|---|---|---|
| 32K | 0.69s | 0.07s | 9.6× |
| 128K | 1.86s | 0.12s | 15.7× |
| 262K | 9.95s | 0.18s | 55× |
| 512K | 22.19s | 0.31s | 72× |
| 1M | 58.78s | 0.55s | 106× |

## 5. 基准效果（contiguous 正确路径）

| 基准 | 分数 |
|---|---|
| AIME 2025 数学 | 60% |
| BFCL v4 工具调用 | 82.7%（超公开榜首 75%） |
| LiveCodeBench 代码 | 78% |
| RULER-NIAH 长上下文检索 | 100%（4K→256K） |
| HLE 知识 | 7.5%（真实难度） |
| ARC-AGI-2 抽象 | 0%（真实难度） |

对比图：`QWEN4-IQ3XXS-BENCHMARK-COMPARISON-2026-12-06.png`

## 6. 改造前后速度对比

![before/after](QWEN4-ENGINE-SPEED-BEFORE-AFTER-2026-12-06.png)

| 阶段 | 单流 | 8并发 | 16并发 |
|---|---|---|---|
| BF16 基线 (12-04) | 4.41 | — | — |
| IQ3_XXS 初版（改造前） | 112 | 420(假利用率) | — |
| 并发修复 (12-05) | 153 | 480 | 598 |
| MTP+融合优化 (12-05) | 152(解码228) | 438 | 557 |
| **当前 contiguous (12-06)** | **203.7** | **702** | **716** |

单流 4.41→203.7（**46×**，BF16→IQ3+全优化）；8 并发 420→702（**1.67×**）。

## 7. 已知问题与修复

- **SharedKV hang（已修复，commit a972c3b）**：根因 = park_slot 跳过 park 时 borrower 条目泄漏 → donor 被 donor-locked → 准入(is_donated)拒绝所有槽 → 1M 后 hang。修复 = park_slot 开头提前 materialize_self 释放 borrow。**压测验证**：128K cold 10.74s→warm 0.94s(11×)、borrow+suffix 正确、8 次槽覆盖 + 1M park + 后续短请求全部正常响应**无 hang**。SharedKV 保持开启（保留零拷贝缓存 TTFT）。
- **PagedAttention mode-1 KV bug（OPEN）**：paged 路径损坏 prompt KV（17×23 读成 107×23）。host_block 分配已修（kStepNKv ensure），但数据通路仍错；`qsa_kv_resolve` 仅 graph capture 期运行、真实 ensure 在 verify.cpp:3393，跨流(cs_/cs)问题待深修。生产用 contiguous 规避。
- **1M contiguous 偶发 OOM 崩溃**：1M 请求后引擎曾崩溃自动重载（host/VRAM 压力）；supervisor 自启恢复。长上下文压测需留意。
- BFCL/HLE 用精确匹配（无 LLM judge），为官方下界。

## 8. 结论

引擎改造把 Qwen4-35B 从 BF16 4.41 tok/s 提升到 IQ3_XXS 单流 203.7 / 8并发 702 / 16并发 716 tok/s，1M 缓存 TTFT 0.55s；推理能力保留（数学60%/工具83%/代码78%/检索100%）。生产以 contiguous 正确版对外（model_id qwen4-35ba3b）。分页省内存优化待 KV bug 修复后启用。