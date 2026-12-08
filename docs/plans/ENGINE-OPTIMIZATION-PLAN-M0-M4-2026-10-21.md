# 推理引擎改造方案（M0–M4）

> 写作时间：**2026-10-21**（北京时间）。适用对象：这条服务的所有人——组员、老师、以后接手的人。
> 配套阅读：代码底稿 `docs/plans/ENGINE-CODEBASE-AND-OPTIMIZATION-PLAN-2026-10-21.md`（带行号的代码知识库）、
> 可读版 `book/20-解码窗口的解剖.md`（慢在哪）与 `book/21-改造手册.md`（先动哪一行）。
> **本文是这三份文档里唯一一份"给人看、可以直接排期"的方案。** 前面那份是证据，这份是决定。

---

## 0. 一页纸

### 要解决的问题

对外服务现在能跑，但**并发一上来单请求就慢**（4 人同时用，每人 ~67 tok/s；1 人用 ~194 tok/s），
而且**长提示词首字要等几十秒到几分钟**。十个待解问题里，性能类问题（#1 prefill、#3 批槽、#9 并发速度）
全部落在引擎层，从 10-06 拖到今天没动过。

### 一句话结论

**GPU 不缺算力，缺的是活。** 解码时每层都要停下来等主机把"没进显存的专家"用 CPU 算完
（一帧 92.5 ms 里 70.0 ms 是 CPU、21.1 ms 是 GPU 空等）。所以改造方向不是"让 GPU 算得更快"，
而是三件事：**让主机少算**（提命中率）、**让主机算的换到快档**（PCIe/GPU）、**让 GPU 别停下来等**（拆门铃）。

### 五步走（细节在 §5–§9）

| 步 | 做什么 | 改代码 | 需要停服 | 预期收益 |
|---|---|---|---|---|
| **M0** | 4 个既有开关：网页默认贪心、`--pcie-frac 1.0`、`STRATA_PF_FUSED=1`、`--short-read 512` | 否（含 1 行前端默认值） | 3 项要重启 lane；前端不用 | 采样流量单请求 82 → ~194 tok/s 量级；prefill 少一次每层同步 |
| **M1** | `kStagingBlobs 16 → 32`（+30 MB），并针对命中率调参 | 一个常量 | 是（编译 + 重启） | 并发时更多未命中走 PCIe 快档，CPU 专家 5.38 → ≤3.5/层窗 |
| **M2** | 拆每层门铃：预取 / 双窗口流水 / 零拷贝 | 核心改动 | 是 | GPU 空等 23% → <10% |
| **M3** | decode 与 prefill 同窗（把已有 `read_windows` 旁路拓宽） | 重构 | 是 | 解码最长停顿 4.9 s → ≤0.5 s；TTFT 不再被独占 |
| **M4** | 行预算 8 → 16/32 | 三处 kernel | 是 | 8 槽时每请求仍保留 60% 单路速度（**可能不需要**） |

### 现在需要谁拍板

1. **网页默认值改不改贪心**（M0-1）——这是**产品决策**，不是技术决策：贪心更快但输出更死板。
2. **哪些步骤允许停服**，以及停服窗口（每 lane 重启 6–13 分钟）。
3. M2/M3 是周级投入，要不要现在排人力，还是先只做 M0/M1。

> **到 2026-10-21 为止，M0–M4 一步都没实施。** 本文所有收益都是**估算**或**实测外推**，
> 每一步都写明了验收判据和回滚方式——不写"应该会快"。

---

## 1. 现状：这套服务现在长什么样

### 1.1 拓扑

```
公网 https://ai.ssemarket.cn
        │  （中继终结 TLS，进来是明文 HTTP）
        ▼
┌───────────────────────────────┐
│ rag-proxy  :8080              │  RAG 已关闭（rag_enabled=false），现在是纯透传
└───────────────┬───────────────┘
                ├──────────────► lane A  :8091  GPU0  taskset 0-15   ┐
                │                                                  ├─ 同一个 Pod，216 GiB 内存
                └──────────────► lane B  :8092  GPU1  taskset 38-53  ┘  共享 32 核 cgroup 配额

两条 lane 跑同一份代码、同一个二进制：ssebed-0.1.38-b5（带 --mtp-varlen）
源码在 ~/SSEStraBed，二进制在 ~/deploy/engines/bin/mtpvarlen-20261021d/strata
```

- 两条 lane 各自加载一份完整模型（各占一张 4090D 24G），**显存不共享**。
- `taskset` 把每条 lane 钉在 16 个核上——这是理解后面所有 CPU 讨论的前提（不是 32 核）。
- 只有一个公网端口 8080；8091/8092 只在本机回环上。

### 1.2 两条 lane 当前参数（完全相同）

```
--pack …/iq3_xxs  --native …  --expert-profile …/expert-profile.bin
--expert-cache auto   --prefill auto
--spec 4  --spec-min-p 0.5  --mtp …/mtp/rt
--max-context 262144  --kv int8  --kv-resident 32768  --vision
--conversation-cache-slots 20  --conversation-cache-mib 8192
--vram-reserve-mib 1600  --ple-io ram
--pool-workers 13  --batch 4  --batch-mtp  --batch-groups 1  --mtp-varlen
环境变量：STRATA_STEP_STATS=~/logs/step-stats-{a,b}.jsonl
未设：--pcie-frac、--short-read、STRATA_PF_FUSED
```

### 1.3 红线（写在这里，因为后面每一步都要碰它们）

1. 服务对外在线。**任何停服操作（改引擎配置 / 换二进制 = 重启）必须先经用户同意。**
2. 压测只打 **lane A（8091）**；**不碰 lane B（8092）与公网流量**。
3. 配置文件里有明文 `api_key`，不进代码 / git / 文档 / 日志。
4. 改引擎走 `switch_engine.py dev` 的 build → test → run → rollback 流程，不手工 scp 二进制。

---

## 2. 诊断：慢在哪（三个结论，都能指到行）

### 结论 1：解码时 GPU 大部分时间在**等主机**

引擎自己打印的分项账（`strata batch:` 行，样本见 `~/Strata/strata-iq3_xxs-a.log:200`）：

```
92.50 ms/窗口 = run 90.86（CUDA0 GPU-reach wait 21.14 + CPU experts 70.00）+ commit 1.63 + emit 0.01
per layer-window: CPU experts 5.38, VRAM hits 18.36, PCIe 5.41
```

翻译成人话：**一帧的时间里，76% 是主机的 AVX2 线程池在算专家，23% 是 GPU 停在某一层等主机抬旗。**
GPU 真正在算的时间只有零头。

机制是**每层一次握手**（`src/core/verify.cpp:1755-1827`）：GPU 跑到第 l 层 → 停下 → 主机自旋等
（`:1768`）→ 同步把该层所有未命中专家算完（`:1797`）→ 给 GPU 置 flag（`:1811`）→ GPU 继续。
48 层就是 48 次。等待本身不慢，慢的是**等待期间主机在算的东西太多**。

> **由此得出一个反直觉的结论**：在这个系统上问"怎么提高 GPU 利用率"是问错了问题。
> GPU 不是算不动，是没活干。要砍的是**主机侧的专家量**和**串行握手**。

### 结论 2：一帧里有多少专家要走慢档，被三个上限卡住

每个未命中的专家有三条去处：显存直接算（最快）→ 走 PCIe 从锁页内存 DMA（次快）→
主机 AVX2 现算（最慢，且在关键路径上）。比例由 `--pcie-frac` 控制（默认基值 0.55，
启动时按实测带宽修正；lane A：`PCIe probe: 22.7 GB/s → pcie_frac 0.55`）。

但真正卡住并发的是三个**没人告诉你的硬上限**：

| 上限 | 位置 | 后果 |
|---|---|---|
| **`kStagingBlobs = 16`** | `include/strata/core/verify.hpp:357` | 一帧最多 16 个 miss 专家能走 PCIe，第 17 个起**全落 CPU 档** |
| `dma_src[64]` | `src/core/expert_source.cpp:3384` | 单层 DMA 源指针数组上限 64 |
| `kVerifyMaxT = 8` | `include/strata/kernels/verify_kernels.hpp:28` | 一帧总行数 > 8 静默截断 |

举个具体的：4 路并发、一帧 4 行 × 每行每层 10 个专家 = 40 次查找，假设一半未命中，
`--pcie-frac 0.55` 想送 22 个走 PCIe，**实际只送出 16 个**，剩下 6 个全砸在 CPU 上。
**`16` 这个数字不在任何文档里，只在源码里。**

### 结论 3：真实流量里的"采样"，把投机解码整组关掉了

`generate.cpp:5823`：`if (sl.active && sl.sampled) return one_token();` ——
**只要组里有一个非贪心槽，整组退回逐 token 老路径**，不跑验证窗口、不做投机。

而网页默认 `temperature 0.6`（`Strata/serve/webapp/src/store.js:9`），不是贪心。
于是真实用户流量几乎每个槽都是采样，投机**对真实流量 0 生效**。

实测对照（lane A，同模型同负载，每请求 tok/s）：

| 路径 | 1 槽 | 2 槽 | 3 槽 | 4 槽 |
|---|---|---|---|---|
| chain（贪心，走投机） | **194** | 121 | 82 | 67 |
| batch（采样，逐 token） | 82 | 71 | 18 | 25 |

**同一份代码，只因为采样参数不同，单请求差 2.4 倍。**

### 附带结论：prefill 独占 GPU，且每层同步一次

- `sp.run` 是同步调用，只在段边界让出（默认 2 chunk ≈ 16384 token ≈ 4.9 s），期间解码完全停摆。
- 生产走 MMQ 专家路径，**每层一次 `cudaStreamSynchronize`**（`prefill.cpp:2055`），48 层 = 48 次。
- 融合路径（去掉这个同步）在本包上**类型全覆盖**，只差一个环境变量 `STRATA_PF_FUSED=1`。
- "用解码窗口读 prompt"这件事**已经实现了**（`read_windows`，`generate.cpp:6554`），
  只是被 `--short-read 64` 限死——所以 M3 的估算是"拓宽既有旁路"，不是"从零重构"。

---

## 3. 目标

### 3.1 量化目标（按优先级）

| 目标 | 现状 | 目标 | 用哪个阶段 |
|---|---|---|---|
| 单请求解码速度（网页默认设置） | ~82 tok/s（采样路径） | **≥150 tok/s** | M0 |
| 4 路并发时每请求速度 | 67 tok/s（贪心）/ 25（采样） | **≥100 tok/s** | M0 + M1 |
| GPU 空等占比 | 23% | **<10%** | M2 |
| 解码被 prefill 打断的最长停顿 | 4.9 s | **≤0.5 s** | M3 |
| 长提示词 TTFT | 254K ≈ 81–91 s，8 并发可达 4.7 min | 先降到 1 分钟内、再谈并行 | M0(短读) → M3 |

### 3.2 非目标（明确不做，避免跑偏）

- **不追求"聚合吞吐翻倍"**：本机双实例聚合天花板 ~145–170 tok/s，这靠软件改不出来，只能加卡。
- **不换量化、不换模型**：Q2_0 质量不可接受，Coder 变体中文变差，都已否决。
- **不做对称共享专家池**：引擎不支持，`--peer-device` 是主从语义。
- **不为了数字牺牲服务可用性**：每一步都必须能在一次 `rollback` 内回到原状。

---

## 4. 总体策略：三把刀，按代价排序

| 刀 | 砍什么 | 落点 | 风险 |
|---|---|---|---|
| ① **少做** | 让主机算的专家变少 | 命中率、路由、驻留表 | 低 |
| ② **换档** | 主机算的换到 PCIe / GPU | `--pcie-frac`、`kStagingBlobs` | 中（PCIe 带宽有限） |
| ③ **并行** | GPU 不再停下来等主机 | 拆门铃、prefill 同窗 | 高（核心改动） |

**顺序的理由**（这是本方案最想让读者记住的一点）：

- ①② 是**已有代码的开关**，见效快、可回滚，先把"不用写代码就能拿到的收益"拿干净。
- ③ 才是真正把架构改对，但它需要观测手段来判断改动有没有效——
  而观测（`STRATA_STEP_STATS`）刚好这一周才接上，现在才第一次有资格做 ③。
- 反过来先做 ③ 是典型的"没仪表盘就拆发动机"：改完不知道快了没有，也不知道是不是变慢了。

---

## 5. M0：四个既有开关（不写代码，收益最大的一步）

> 目标：不改一行 C++，把"已经在代码里、只是没打开"的能力打开。
> 成本：3 项要重启 lane（各 6–13 分钟），1 项只发前端。

### M0-1 网页默认值：`temperature 0.6` → `0`（贪心）

- **改哪里**：`~/Strata/serve/webapp/src/store.js:9` 的 `DEFAULTS`。
  发布：`cd ~/Strata/serve/webapp && bash tools/deploy.sh`。
  **不用重启引擎**（server.py 每次请求重读静态文件）。
- **为什么**：现在网页用户默认走采样，而采样会把整组投机关掉（结论 3）。
- **预期**：网页默认用户单请求从 ~82 → ~194 tok/s 量级（1 槽 chain 实测 194）。
- **注意**：API 客户端省略 `temperature` 时**已经是贪心**（serve 配置里没有 `sampling` 块，
  引擎默认贪心），所以这一步只影响网页。
- **风险（产品层面）**：贪心输出更死板、长思考时更容易重复。**这是产品决策，必须先问用户。**
  备选方案：保留 0.6 作为默认，但在采样抽屉里加一个显眼的"极速模式（贪心）"开关。
- **验收**：网页默认发一轮对话，引擎日志里出现 chain 窗口（`kind=chain`），而不是 batch。
- **回滚**：改回 `0.6` 重新 `deploy.sh`，1 分钟。

### M0-2 `--pcie-frac 1.0`（把未命中的专家尽量交给 GPU 读）

- **改哪里**：`~/deploy/engines/profiles/ssebed/strata-{a,b}.json` 的 `args` 里加 `--pcie-frac 1.0`。
- **为什么**：CPU 档最慢，PCIe 档快一档；现在默认只送 55%。
- **但这是一次实验，不是结论**：PCIe 带宽只有 22.7 GB/s，送太多过去会让**窗口等 PCIe**。
  所以判据是 **`GPU-reach wait` 下降、`CPU experts` 下降，而 `step_ms` 不升**。
- **做法**：只在 lane A 上试，跑同一组压测（1/2/4 槽 × 输出 512 token），与当前基线对比。
  基线数据已存在于 `~/logs/step-stats-a.jsonl`。
- **风险**：PCIe 挤占导致窗口变慢；显存 staging 区压力上升（16 个 blob 先到上限，见 M1）。
- **回滚**：去掉参数重启（6–13 分钟）。

### M0-3 `STRATA_PF_FUSED=1`（prefill 走融合专家 kernel）

- **改哪里**：两个 profile 的 `env` 里加 `STRATA_PF_FUSED=1`。
- **为什么**：去掉 prefill 每层一次 `cudaStreamSynchronize`（`prefill.cpp:2055`）。
- **前提已验证**：本包所有层的类型都被融合 kernel 覆盖
  （d: 30 × Q2_0 + 18 × IQ4_NL；gu: IQ2_XXS 9、IQ2_XS 10、IQ2_S 10、IQ3_XXS 6、IQ3_S 13），
  `fused::available()` 要求 cc≥80，4090D = 8.9 满足。
- **验收**：启动日志出现 `prompt experts on the fused int8 kernels`；同等长度 prompt 的
  prefill 耗时下降；输出 token 与 MMQ 路径逐 token 一致。
- **风险**：融合 kernel 在长 prompt 上的数值差异（要求逐 token 一致性 + 长上下文回归）。
- **回滚**：去掉环境变量重启。

### M0-4 `--short-read 512`（把"用解码窗口读 prompt"的旁路拓宽）

- **改哪里**：两个 profile 的 `args` 里加 `--short-read 512`（默认 64，`generate.cpp:459`）。
- **为什么**：`read_windows`（`:6554`）已经能把 ≤N token 的文本段用解码窗口读，
  这段读法不独占 GPU。把 64 提到 512，等于让更多短内容（工具返回、消息段）走这条旁路。
- **验收**：长会话（多轮工具调用）的 TTFT 分布改善；decode 最长停顿下降。
- **风险**：读法不同带来的输出差异（应逐 token 一致），以及长段读入时的显存/缓存压力。
- **回滚**：去掉参数重启。
- **补充**：这一步同时是 M3 的**低成本探针**——如果 512 有收益，M3 的估算就有了实证支撑。

### M0 汇总

| 项 | 改动 | 停服 | 主要风险 | 决策人 |
|---|---|---|---|---|
| M0-1 | 前端默认 0 | 否 | 输出多样性 | **用户/产品** |
| M0-2 | `--pcie-frac 1.0`（先只在 A） | 是 | PCIe 挤占 | 技术 |
| M0-3 | `STRATA_PF_FUSED=1` | 是 | 数值一致性 | 技术 |
| M0-4 | `--short-read 512` | 是 | 一致性/缓存 | 技术 |

**M0 的验收口径**：4 槽 chain 每请求 ≥100 tok/s（压测台口径），且
`step_ms` 中位数不升、`GPU-reach wait` 不升。

---

## 6. M1：`kStagingBlobs 16 → 32` + 命中率

### M1-1 改一个常量

```cpp
// include/strata/core/verify.hpp:357
static constexpr int64_t kStagingBlobs = 16;   // → 32
```

- **为什么**：暂存区在 `Verifier::init` 里只分配一次（`verify.cpp:336`），单卡一份。
  每个 blob ≈ 1.87 MB，**16 → 32 只是 +30 MB 显存**（启动时还剩 1182 MiB）。
  不加它，M0-2 的 `--pcie-frac` 会被 16 个名额卡死。
- **还有第二步**：32 之后是 64（+90 MB）。但 64 已经碰到 `dma_src[64]` 的上限，
  所以**先做 32，观察后再决定 64**。
- **流程**：`switch_engine.py dev build` → `dev test`（CPU 回归）→ `dev run --lane a` →
  压测 → 对比 step-stats → 不达标 `dev rollback --lane a`。
- **验收**：`per layer-window` 的 `CPU experts` 5.38 → ≤3.5；命中 +5pp；`step_ms` 不升。
- **风险**：PCIe 通道压力（与 M0-2 叠加时要分步验证，不要同时改两个变量）。

### M1-2 命中率：让"该在显存的专家"留在显存

- **现状**：热窗口 `VRAM hits 36.30`，重载窗口只有 `18.36`。
  重载时命中率崩掉，是因为并发请求走的路由不同，驻留表（按衰减计数换入换出，`adapt_every`）
  跟不上。
- **可做的事**（按代价排序）：
  1. 观察期：把 `adapt_every` / `adapt_swaps` 调一档，看命中率与换入换出的代价；
  2. RouterLookahead（按下一层路由预测预取）——设计稿在代码底稿 §18；
  3. 更激进的驻留策略（需要新观测：逐层命中率，见 §12 观测补丁）。
- **验收**：重载窗口的 `VRAM hits` 从 18.36 提到 ≥25；`CPU experts` 同步下降。

---

## 7. M2：拆每层门铃（核心改动）

### 要解决什么

现在 GPU 每层都要停下来等主机把该层未命中的专家算完。三个可选的拆法：

| 方案 | 做法 | 代价 | 预期 |
|---|---|---|---|
| **预取**（最小改动） | 主机提前把第 l+1 层的未命中专家开始算/搬 | 需要预测路由（RouterLookahead）或"下一层也一起算" | wait 23% → ~15% |
| **双窗口流水** | 两帧错开半拍，GPU 算窗口 n 时主机算窗口 n-1 | 需要两套激活/暂存区（显存 ×2） | wait → <10% |
| **零拷贝/常驻** | 把 miss 率最高的专家钉死在显存，彻底不让主机参与 | 显存有限，只能覆盖一部分 | CPU experts 再降一档 |

### 为什么它排第三而不是第一

- 它是**唯一能真正改变结构**的方案，但也是唯一"改错了会让一致性出问题"的方案
  （门铃协议本质是 GPU/主机的内存序约定，`verify.cpp:1775-1811` 的 fence 顺序不能乱）。
- 没有 M0/M1 的数据，M2 做完也无法判断收益来自哪里。

### 验收

- **GPU-reach wait** 从 21.14 ms/窗口 降到 <10 ms（<10%）。
- 逐 token 输出与改造前一致（贪心路径，固定 seed）。
- 48 层 × 所有并发档位（1/2/4/8）都不崩、不漏算。

### 前置

- 观测：需要能按层看到 `wait` 与 `CPU experts`（现在只有整帧汇总）。
  这是 §12 的"观测补丁"，建议在 M2 之前落地。

---

## 8. M3：decode 与 prefill 同窗

### 要解决什么

`sp.run` 是同步的：读一段 prompt 期间，所有解码请求完全停摆（默认 4.9 s 一段）。
8 并发、每个人 238K 上下文时，TTFT 能到 4.7 分钟——用户感知上就是"卡死"。

### 三级路线（由便宜到贵）

1. **拓宽既有旁路**（M0-4 已经开了头）：`read_windows` 允许"用解码窗口读 prompt"。
   把可走这条路的段从 512 token 继续放大，覆盖更多真实请求（多轮会话的增量文本、工具返回）。
   **不改架构**。
2. **可推进的状态机**：把 `sp.run` 从"一次跑完一段"改成"每次窗口推进若干 chunk"，
   在 decode 窗口之间插入 prefill 工作。需要改 serve 与引擎之间的推进协议。
3. **真正同窗**：prefill 与 decode 共享同一批验证窗口（用 prefill 的 token 填满空闲行）。
   这是设计稿 `docs/plans/PREFILL-CONCURRENCY-PLAN-2026-10-21.md` 的目标形态。

### 验收

- 解码最长停顿：4.9 s → **≤0.5 s**（step-stats 里 `kind=prefill` 与 `kind=chain` 的时间线）。
- TTFT：254K 单请求 ≤ 90 s（现状 81–91 s，不能再差）；8 并发从 4.7 min → <2 min。
- 解码速度不下降超过 5%（同窗会抢带宽，允许小幅回退）。

---

## 9. M4：行预算 8 → 16/32（可能不需要）

- **是什么**：`kVerifyMaxT = 8`（`verify_kernels.hpp:28`）、`GMAX = 8`（`s2_expert_grouped.cu:1360`）、
  `MAXT = 8`（`kernels/cpu/expert.hpp:169`）三处 kernel 的每帧行数上限。
- **为什么排最后**：并发高时 `L_max = min(4, 8/S)` 已经把投机额度除掉了（4 路 → 2），
  **真正先卡住的是额度分配，不是行数上限**。M0/M2 做完后如果 8 槽仍然掉到单路的 30% 以下，再动这里。
- **代价**：三处 kernel 都要改（CUDA 的 grouped 专家 kernel + CPU 的 AVX2 kernel + 验证 kernel），
  且必须逐 token 一致性回归。
- **验收**：8 槽时每请求 ≥60% 单路速度。
- **判据**：如果 M0–M2 之后 8 槽已达标，**这一步直接取消**，不要为了改而改。

---

## 10. 排期与实施顺序

### 10.1 建议顺序（依赖关系决定，不是偏好）

```
M0-1 前端默认 ────┐
                  ├── 压测基线（4 槽 ≥100 tok/s?）
M0-2 pcie-frac ───┤        │
M0-3 fused ───────┤        ▼
M0-4 short-read ──┘    不达标 → M1-1 kStagingBlobs 16→32
                              │
                              ▼
                        M1-2 命中率
                              │
                              ▼
                       观测补丁（逐层/逐槽）
                              │
                              ▼
                        M2 拆门铃  →  M3 prefill 同窗  →  M4（可选）
```

### 10.2 时间估算（**估的，不是承诺**）

| 阶段 | 工作量 | 停机 | 风险 |
|---|---|---|---|
| M0 | 半天（含压测对比） | 3 次 lane A 重启（每次 6–13 min） | 低 |
| M1 | 1–2 天（改常量 + 回归） | 1 次重启 | 低–中 |
| 观测补丁 | 1–2 天 | 1 次重启 | 低 |
| M2 | 1–2 周 | 多次 | 高 |
| M3 | 1–2 周 | 多次 | 高 |
| M4 | 3–5 天（或取消） | 多次 | 中 |

### 10.3 每一步的固定动作（不要跳）

1. 在 **lane A** 上改；lane B 不动，保持对外可用（网关会自动把流量导到健康的 lane）。
2. `switch_engine.py dev build` → `dev test` → `dev run --lane a`。
3. 压测（`~/bench`，1/2/4 槽 × 512 token），记录 step-stats。
4. 与基线对比，**达不到判据就 `dev rollback --lane a`**，不留"半好"的版本在线上。
5. 达标后：写报告 → 更新 `docs/项目背景与问题总览.md` → 才考虑上 lane B。

> 注意：`switch_engine.py dev run` 的默认 lane 是 **b**（普道）。**不写 `--lane a` 就会打到对外普道。**

---

## 11. 验收与度量：两套数字，别混着用

同一个系统有两套口径，差 2 倍，回答的是不同问题：

| 口径 | 来源 | 4 槽典型值 | 什么时候用 |
|---|---|---|---|
| **逐窗口统计** | `STRATA_STEP_STATS=~/logs/step-stats-a.jsonl`（一窗一行 JSON） | chain 4 槽 ≈ 138 tok/s·每请求 | 判"窗口机制快不快"（改造有没有效） |
| **压测台客户端** | `~/bench`，流式时间戳 | chain 4 槽 67 tok/s·每请求 | 判"用户实际感受到多快"（对外汇报用这个） |

**纪律**：任何收益声明必须写清口径、时间、配置。报"4 路 138 tok/s"而不说是逐窗口口径，
等于报了一个用户永远看不到的数。

### 读 `strata batch:` 行时的两个坑

1. `per layer-window` 的三项（CPU experts / VRAM hits / PCIe）是**计数不是毫秒**。
2. `avg rows` **在两条路径上不是一个量**：
   - `batch_step`：每窗口行数（`bt_rows += S`，`generate.cpp:5683`），`三项之和 ≈ 行数 × 10`；
   - `chain_step`：每窗口**提交的 token 数**（每提交一个 `++bt_rows`，`:5894`），
     分母要用 `S × L`。按 `×10` 对账会得出 >100% 的命中率（我读到过"命中 220%"的假象）。

---

## 12. 风险清单与红线

| 风险 | 表现 | 缓解 |
|---|---|---|
| **停服** | 改参数/换二进制必须重启 lane，期间该 lane 的请求失败 | 先经用户同意；一次只动一条 lane；避开高峰；网关 failover 已就绪 |
| **PCIe 挤占** | M0-2 之后 `step_ms` 反而上升 | 用 `GPU-reach wait` 与 `step_ms` 双指标判断，不只看命中率 |
| **数值回退** | 融合 kernel 或改窗口后输出与旧版不一致 | 贪心 + 固定 seed 逐 token 对比；长上下文回归 |
| **内存** | 停车快照 + 长上下文把主机内存推到顶（现 176/216 GiB） | 改动前看 `free -g`；M3 会加重，需要预算 |
| **观测不足** | 改完说不清快了没有 | 先落地观测补丁（逐槽/逐层/逐段），再动 M2 |
| **打到普道** | 压测或切换误伤 lane B | 所有命令带 `--lane a`；压测只打 8091 |

**观测补丁**（建议排在 M2 之前，本身也是路线图 P0）：
批槽数组、逐槽进度、逐层命中率、prefill 排队详情、停车驱逐计数。

---

## 13. 需要拍板的事

1. **网页默认是否改贪心？**（M0-1）
   - 选 A：默认贪心（快 2.4 倍，输出更死板）
   - 选 B：默认保持 0.6，加一个"极速模式"开关
   - 选 C：不动前端，只对 API 客户端宣传贪心
2. **停服窗口**：M0 三项要 3 次 lane A 重启，是否有指定时段？
3. **M2/M3 的投入**：现在排，还是先只做 M0/M1 观察一周？
4. **验收口径**：对外汇报用压测台口径（67 → ?），内部判断用逐窗口口径——是否确认？
5. **M1-1 之后是否继续到 64**：取决于 32 的实测，先不做决定。

---

## 附录 A 现状参数对照（改造前基线）

| 旋钮 | 现在 | M0 之后 | 位置 |
|---|---|---|---|
| 网页默认 temperature | 0.6 | 0（待定） | `Strata/serve/webapp/src/store.js:9` |
| `--pcie-frac` | 未设（native 默认 0.55，实测修正） | 1.0（实验） | profile `args` |
| `STRATA_PF_FUSED` | 未设 | 1 | profile `env` |
| `--short-read` | 未设（默认 64） | 512 | profile `args` |
| `kStagingBlobs` | 16 | 32（M1） | `include/strata/core/verify.hpp:357` |
| `--pool-workers` | 13 | **不改**（taskset 16 核已饱和） | profile `args` |
| `--batch-groups` | 1 / 1 | 不改 | profile `args` |
| `--batch` | 4 | 不改 | profile `args` |

## 附录 B 命令速查

```bash
# 看当前状态（profile / supervisor / lane 健康）
python3 ~/SSEStraBed/deploy/switch_engine.py status

# 改完代码：编译 → CPU 回归 → 只切 lane A → 压测
python3 ~/SSEStraBed/deploy/switch_engine.py dev build
python3 ~/SSEStraBed/deploy/switch_engine.py dev test
python3 ~/SSEStraBed/deploy/switch_engine.py dev run --lane a     # 默认是 b，务必写 --lane a
python3 ~/SSEStraBed/deploy/switch_engine.py dev rollback --lane a

# 前端（不用重启引擎）
cd ~/Strata/serve/webapp && bash tools/deploy.sh

# step-stats 汇总（窗口耗时 / 接受率 / 上下文分桶）
python3 ~/bench/deepinfer/analyze_steps.py ~/logs/step-stats-a.jsonl

# 引擎自报分项账（人工看）
grep "strata batch:" ~/SSEStraBed/logs/strata-iq3_xxs-a.log | tail -5
```

## 附录 C 相关文档

| 文档 | 作用 |
|---|---|
| `docs/plans/ENGINE-CODEBASE-AND-OPTIMIZATION-PLAN-2026-10-21.md` | 代码知识库（逐行证据、§16–§24 的原始步骤） |
| `docs/plans/PREFILL-CONCURRENCY-PLAN-2026-10-21.md` | prefill 并发设计稿（M3 的形态） |
| `book/20-解码窗口的解剖.md` | 慢在哪：92.5 ms 的分解、门铃、三个硬上限、四行代码 |
| `book/21-改造手册.md` | 先动哪一行：M0–M4 的操作版 |
| `book/19-未解问题与路线图.md` §19.8 | 十个问题与 M0–M4 的对应关系 |
| `docs/reports/CURRENT-VERSION-2026-10-21.md` | 线上到底是什么（拓扑/二进制/参数/已知问题） |
| `docs/项目背景与问题总览.md` | 权威口径（背景、名词、问题清单、盲区） |

---

## 一句话收尾

这套系统的性能不是"显卡不够"，是**结构上让 GPU 每层都停下来等人**。
所以这份方案的顺序是：先关掉自己给自己加的枷锁（M0），再减少等人的工作量（M1），
最后才动"等人"这件事本身（M2/M3）。**每一步都有判据和回滚，不达标的版本不留在线上。**