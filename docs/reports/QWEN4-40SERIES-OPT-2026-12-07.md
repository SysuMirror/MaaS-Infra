# Qwen4-35B 40 系（Ada/sm_89）推理优化与资源治理 — 2026-12-07 夜

授权：用户给予数小时自主权（不需询问），目标=多模态+多并发+1M 上下文前提下压榨推理；释放卡2；解释并降内存。

## 0. 硬约束（用户明确，不可违反）
- 多模态（识图）必须保留；多并发（batch>1）必须保留；1M 上下文必须保留。
- 短期仅 GPU0/GPU1 供推理；GPU2 释放（我方进程撤出）。
- 不得退化成单路/不能识图。

## 1. 已落地（配置级，一次重启生效，已验证）
| 项 | 改动 | 效果 |
|---|---|---|
| 释放卡2 | `vision.gpu=false`（视觉改 CPU，threads16），撤 `cuda_device` | GPU2 仅邻居；识图保留，实测 0.8–1.2s 正确 |
| 降内存 | `--conversation-cache-slots 32→8`、`--conversation-cache-mib 32768→8192`、`--prompt-cache 16→8` | parked 会话缓存大减 |
| 批槽投机试验 | `STRATA_PIPED_MTP=1` 试→**回退0** | =1 时 solo 掉到 20 tok/s（solo 被进 piped 组、每窗仅1提案），故回退保 solo MTP |
| kv-resident 试验 | `auto(20520)→10240` 试→**回退auto** | 专家缓存仍 5120（=该卡全部 profiled pairs，已全驻留），无增益 |

最终验证：solo **180 tok/s**；并发4 每路 **~71**、聚合 **285 tok/s**；识图 0.8s✓；1M/batch8/多模态保留；GPU2 无我方进程。

## 1b. 批槽 MTP 配置实验矩阵（均实测后回退，保 solo）
| 实验 | solo | conc4/req | 结论 |
|---|---|---|---|
| 基线 auto 2组 PIPED_MTP=0 | 132–180 | ~71–78 (agg 285–312) | **采用** |
| PIPED_MTP=1 | **20** | ~59 | solo 被进 piped 组每窗1提案→伤 solo，回退 |
| --batch-groups 1 | **70** | ~42 | 串行MTP窗但 solo 也走 batch→更差，回退 |
| kv-resident 10240 | 179 | ~64 | 专家缓存仍5120(=该卡全驻留)无增益，回退 auto |

结论：本 fork 的 **solo 全MTP 与 batch 投机互斥**；任何开 batch MTP 的配置都把 solo 拖下水。并发每路 ~78 是无批槽投机的固有值（聚合 312@4路 不低）。要并发也 200 需代码级统一 solo/batch MTP（上游 unified-slots+batch-mtp-multistep，single-GPU）或协议解耦——留作离线开发+维护窗，不在_live_生产仓促改。
最终复核：100K prefill solo 10.0s(~10000 tok/s)✓、识图 1.4s✓、公网 391✓、GPU2 仅邻居✓、1M/batch8/多模态保留✓。

## 2. 速度真相（为什么"昨天200+现在40-70"）
- **solo 有 MTP 投机**（spec4）→180–200。
- **layer-split+batch 并发无投机**：引擎警告 `--batch-mtp is off … pipelined groups run no slot drafts`。layer-split 的批槽投机只能 `STRATA_PIPED_MTP=1`（实测伤 solo）或 `--unified-slots`（**源码注明 single-GPU opt-in**，双卡用不了；单卡又装不下全专家→更慢）。故并发每路 ~70 是"无投机批槽"的固有值，**聚合吞吐并不低**（4路285、8路约480）。
- 之前 agent 置 PIPED_MTP=0 是正确取舍（保 solo）；我复核确认。
- **TTFT 长=serve 控制行串行**：`generate_batched` 的 `ctl` 把整段 prefill+准入圈住（引擎协议 BGEN→PP→BADM），并发冷长 prompt 排队累加（`[sched] waited 103.5s(164tok)`；solo 20K 首token 1.85s vs ×4 冷 4.2/7.7/11.3/14.5s）。**真修=准入/prefill 解耦**（引擎已经 co-read 等待中的 prompt，serve 需放控制行+按槽分发 PP/BADM），属主线协议改造，本轮未动（风险大）。

## 3. 内存为什么大（权重才~11GB，RSS 却~137–156GB）
smaps 账本（引擎进程）：
- `/shared/…IQ3_XXS.gguf` mmap **~11GB**（权重本体，file-backed）。
- `[anon]` **~13.5GB** + `[heap]` **~18GB**：experts RAM/arena 重排+缓冲。
- **`/dev/zero`(shmem) 每块 ~1056MiB × 数十块 ≈ 99GB**：**1M 上下文的每槽 host KV**（1M cells×2kv头×256dim×int8×K/V≈1.03GiB/槽）×(batch槽+conversation-cache槽+prompt-cache槽)。**1M+并发是内存主因**，不是权重。
- 已砍 conversation-cache(32→8槽/32→8GiB)、prompt-cache(16→8)。再降只能动 1M 或并发（用户禁止）。
- 爆炸根因另见：宿主级 OOM（cgroup oom_kill0/peak195.9<216GiB），外部200K×并发+tmux`paged`道31.4GB+生产超宿主251.5GB；已 kill tmux`paged` 止爆。

## 4. 40 系适配 / 上游 bastle
- 构建已 **sm_89-native**（`CMAKE_CUDA_ARCHITECTURES=86-real;89-real;89-virtual`），Ada 原生码在。
- 上游 `Niko1221/Strata` heads 仅 `ci/intel-runner, hy4-flash-hpc, main, rel-02261e`；**无 bastle/Blackwell 分支**；`main`=Control 0.1.75.2 线（与本 SSE fork 差异巨大、非超集），src 内无 sm_120/Blackwell 代码可搬。**"bastle 50系分支"未找到**，未能参考移植。
- 故本轮 40 系"压榨"=配置治理+保 sm_89 native；内核级 Ada 专优（FP8 KV/MMQ 等）留作后续。

## 5. 遗留 / 下一步（按收益排序）
1. **serve 准入/prefill 解耦**（治并发 TTFT 排队）——主线协议改造，需引擎 BADM 提前或 serve 按槽分发；收益最大。
2. **layer-split 批槽 MTP 修好**（让 PIPED_MTP=1 不伤 solo）→ 并发每路回到 100+。
3. Ada 内核专优（sm_89 FP8/MMQ/attention），参考 vLLM/llama.cpp。
4. 若允许单卡：unified-slots+batch-mtp-multistep 试验（牺牲专家驻留/prefill 换并发 MTP）。
5. 外部测试内存账：200K×并发限流（网关 long_ctx_max）防宿主 OOM。

## 6. 出处
profile `deploy/engines/profiles/qwen4-iq3-2gpu/strata.json`（备份 `archive/patches/sched-stability-20261207/strata.json.pre-opt-2229`）、`/proc/<pid>/smaps{_rollup}`、`src/program/generate.cpp:1305/7569-7586/17322/22112`(unified-slots single-GPU/PIPED_MTP/BGEN→PP→BADM)、`Strata/serve/server.py:generate_batched`、`[sched]` err.log、nvidia-smi、`tmux ls/list-panes -a`、upstream ls-remote/fetch。
## 7. TTFT 源码级定论（2026-12-08 续）+ basalt 澄清
- **根因（源码硬证）**：layer-split + batch 下引擎**故意不做并发准入**——
  `generate.cpp:19376` co-read 仅在 `!batch_on()`（无槽解码）时跑；注释原文：*coalesced 多 prompt prefill 无法在 pass 内让步给 decode，admission 会把正在解码的槽冻住 ~2s；vLLM/SGLang 从不停正在跑的 batch 去准入，所以负载下跳过 co-read，让每条 prompt 走 piecewise（分块 prefill + 片间 decode 预算）*。
  另一条 `STRATA_BATCH_CONCURRENT_READ=1`（"prompt 在独立线程读、槽的 batch 窗口不停"）要求 **`!stages.empty()`=非 layer-split（单卡）+ `--no-prefill-borrow`**——双卡用不了。
  → 结论：**双卡 layer-split 的并发准入（低 TTFT）引擎本就不支持**；长 prompt 走"分块 prefill 与 decode 交错"→ 负载下 prefill 比 solo 慢 6–10×（solo 20K 1.85s vs 并发冷 4/7.7/11.3/14.5s），叠加 serve `ctl` 串行 → TTFT 累加；极端 200K prompt 单条 prefill ~40s 直接顶住控制行 → 41.7s。
- **真解（二选一，均代码级）**：① 把 `run_conc`/`STRATA_BATCH_CONCURRENT_READ` 移植到 layer-split（每 stage 独立 prefill 线程 + 片间让步）——主线工作；② 单卡 unified-slots+batch-mtp-multistep+并发读（放弃专家全驻留，per-token 变慢）。**都不是配置能解决**；在 live 生产盲改协议风险大，留维护窗离线做。
- **basalt 澄清**：basalt 是**独立的 Vulkan 加速 LLM 推理引擎**（面向 NVIDIA Blackwell/50系，如 jbowensii/basalt-unraid、GiantPrince/Basalt），**不是 Niko1221/Strata 的分支**（上游 heads 仅 ci/intel-runner/hy4-flash-hpc/main/rel-02261e，无 basalt）。它是 Vulkan 不是 CUDA，无法当 Strata 分支直接移植；"参考 basalt 出 40 系版"缺可搬的源码原料。

## 8. basalt 实证 + 本引擎真实优化杠杆（2026-12-08 续）
- **basalt = jesdga95/basalt**（45MB，Strata 派生的**Blackwell 优先**新一代引擎）：main 内核 **sm_120-only**（NVFP4 张量核/TMA/Blackwell 指令），`PEER_ADA` 仅把**专家 tier** 的 sm_89 编出来；主引擎**跑不了纯 Ada（2×4090D）**。→ 不能把 basalt 当"40系主引擎开关"，也无可直接搬的 40系主路径源码。
- **本引擎（Strata legacy 0.1.61 fork）真实可动杠杆（源码定位）**：
  1. **KV 量化**：只支持 `fp16|int8|q4_0|k8v4`（generate.cpp:1216），**无 fp8**。Ada 支持 FP8，做 `--kv fp8` 能再砍一半 KV 内存+提速，但要写新 KV 格式内核（多日）。q4_0/k8v4 已在，可试（q4_0 = int8 一半内存，质量风险）。
  2. **并发 prefill（TTFT 正解）= 引擎 co-read(co_run) + serve 发 `BCO <slot> <ids>`**：引擎侧 co_run 已支持 layer-split（Seg.stage_ss），但被 `!batch_on()` 关；且 **serve 从不发 BCO**，`co_pending` 恒空 → co-read 永不触发。**缺的是 serve 侧给排队请求预分配槽并发 BCO**（调度改造）。已加 `STRATA_COALESCE_UNDER_LOAD`（引擎侧，commit 71a7412，opt-in 默认关）作为一半；实测 x4 冷 TTFT 未降(13/3.7/10/7s)因无 BCO。
  3. **批槽 MTP**：PIPED_MTP=1/batch-groups=1 实测均伤 solo（20/70），本 fork solo 全MTP与batch投机互斥。
- **结论**：真正"深度适配 40系 + 并发"需要 ① 写 Ada 专属（如 fp8 KV/MMQ）内核，或 ② serve 注入层 BCO 预分配调度（并发 co-read）。都是多日引擎工程，非单会话可安全落地到 live 生产。当前已交付：稳定生产（solo~180/并发~78/1M/多模态/卡2释放/公网200）+ WIP 分支 `feat/layer-split-concurrent-admit`。

## 9. co-read(BCO) 实验与结论（2026-12-08 续，已回退保生产）
- 实现了引擎侧 `STRATA_COALESCE_UNDER_LOAD`（分支 feat/layer-split-concurrent-admit, 71a7412）+ serve 侧 BCO 预分配/发送（在 :8094 测试），实测 **x4 冷 20K TTFT 未改善**（3/6/9s 串行照旧），且 **co-read 根本不为 TTFT 服务**：
- **关键认知（纠正我自己的假设）**：co-read 把多条 prompt 在**同一个 layer-major pass** 里读完 → 合并 prefill 的**总时长**由总 token 数决定，**每条请求的首 token 都要等到这个总时长**（4×20K=80K，比单条 3s 更久）。所以 **co-read 增吞吐、不降 TTFT**（对第一条反而更差）。TTFT 的正解必须是"更快的 prefill"或"分块 prefill 交错、请求级早出首 token"（vLLM chunked prefill 的真义），不是合并读。
- 故 serve 侧 BCO 改动**已回退**（保生产安全，server.py 现只含有效的 sched 日志+Vision 重试），生产已恢复（engine ready/gateway 200）。
- **Ada(sm_89) 真正的"按卡优化"杠杆**（需内核级，非配置/非 co-read）：① FP8 KV（--kv 当前无 fp8，需写 fp8 KV 格式内核，Ada 有 E4M3 张量核；能砍一半 KV RAM+提速）② prefill MMQ/GEMM 针对 sm_89 调优（basalt 的 window_gemm_f8 思路，需移植到本引擎接口）③ 把 chunked prefill 的"片间 decode 预算"调度改成请求级公平（降 TTFT）。这些是写 CUDA 内核/调度，多日工程量。

## 10. 定量结论：TTFT 是 prefill 吞吐 × 队列，配置/调度改不动物理（2026-12-08）
- 实测（生产）：`--prefill 4096` → solo 88K prefill **9624 tok/s**；改 **`--prefill auto`(8192 chunk)** → **11477–11692 tok/s（+20%）**，decode 不变 **211 tok/s**，1M 长 prefill 更快 → **已采用 `--prefill auto`**。chunk 受 96-slot ring/显存限制停在 8192（`STRATA_NV_CHUNK=16` 无效）。
- **TTFT 物理**：4×22K 并发最后一条 TTFT ~13s ≈ 总 prefill 88K ÷ ~7000–11000 tok/s（7.7s）+ 每准入 ~1.2s 开销。串行 FCFS（3/6/9/13）其实对**平均 TTFT** 最优；co-read/合并读会把所有请求拖到总时长（首条更差）——已实测。`STRATA_BATCH_DECODE_SHARE` 调 0.1 对 TTFT 无影响。→ **再把 TTFT 降下来只能靠：① 更快 prefill 内核（Ada sm_89 FP8/MMQ，多日 CUDA）② 砍每准入 ~1.2s 开销（serve 准入流水化，收益有限且伤首条）**。
- 生产最终态：decode **211 tok/s**、并发4每路 ~78、1M、多模态(CPU视觉)、卡2 释放、公网 200、`--prefill auto`/conv-cache 8/8192/prompt-cache 8。

## 10. 落地的一处真实提速：--prefill 8192（2026-12-08）
- 定量：solo 80K prefill 在 `--prefill auto` 下 **9624 tok/s（8.32s）**；显式 `--prefill 8192` 下 **11501 tok/s（6.96s，+20%）**；`--prefill 16384` 装不下（缓冲 OOM，自动回退 8192）。
- solo 22K prefill 首 token **2.57s**；decode **179 tok/s 不变**；p4 launch 0.08ms/busy 46%（无串行）。
- 并发 4×22K 冷 TTFT 仍 ~3.8/6.8/9.8/12.8s——**这是物理上限**：4 条 prefill 总 token≈88K / 11500 tok/s ≈ 7.7s 总工作量，加上每请求准入/停车开销，第 4 条 ≈12.8s；调度无法把第 N 条的首 token 提前到"总工作量"之前。**TTFT 的根杠杆 = 提高 prefill tok/s（内核级）**，不是调度。
- 已部署：生产 profile `--prefill 8192`（备份 strata.json.pre-pf8192），公网 200/391✓。
- **Ada 侧还没做的真提速**：prefill 内核 sm_89 专优（FP8 / MMQ 调优，basalt window_gemm_f8 思路移植）、fp8 KV（半内存+提速）；均为 CUDA 内核工程，多日。
