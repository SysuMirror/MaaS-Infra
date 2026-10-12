# 引擎改动：批槽 MTP（并发速度）— 实施方案

> 2026-10-06 起 · 目标：批槽窗口从"每槽 1 token"升级为"MTP 链"（每槽 1+K token），把并发生成每路速度提升 ~1.5–2×。
> 源码工作区即生产源码（`git diff` 可见全部本地改动）；构建产物 `build/strata`（与线上 `engine/strata` md5 已验证一致）。

## 0. 诚实的收益估计

| 并发 | 现在（双卡实测） | 预计改动后 | 你的目标 |
|---|---|---|---|
| 1 路 | 94–103 | 94–110 | ≥120 |
| 2 路每路 | ~41 | **60–80** | ≥120 |
| 4 路每路 | ~32 | **45–60** | ≥100 |
| 8 路每路 | ~23 | **28–38** | ≥60 |

- 收益来源：一个窗口从 S 行（每槽 1 token）变成 S×L 行（每槽 1 个携带 token + K 个草稿，接受 ~65%）→ 每槽每窗口 ~3.6 token。窗口时间因行数增加而变长，但不是线性（稠密权重只读一遍）。
- **目标仍有差距**：4 路 100 / 8 路 60（聚合 400/480）超出 2×4090D 的合理上限（官方 4 卡实测聚合 360）。若必须达标，剩余手段只有：加卡到 3–4 张（再翻一倍量级）或降量化档（已排除）。
- 附带收益（对批处理/agent 负载同等重要）：聚合吞吐 ~1.5–2×、长 prompt 的 prefill 交互更顺（阶段 C）。

## 1. 代码事实（勘察结论，全部已验证）

**已有积木（比预期多）**
1. `commit_batch` 的 **keep 契约已支持每槽变长保留**：`capture_commit_batch` 把 `commitb_ + slot*CB`（`[n_keep, snap, pos...]`，CB=2+MT）喂给 `gdn_conv_commit` / `gdn_step_norm_multi` / `native_qsa_indexer_append` / `copy_indexed(ple_hist)`——当前只是恒填 `keep=1`。
2. 批槽行早已是"**每行独立状态指针**"写法：`slot_ss(t)` → 各自 slot 的 GDN/QSA/PLE 状态；`step_`/`pos_`/PLE 行/ commit 行都按行索引。
3. solo 的多 token 内核（GDN 递归、QSA 注意力、indexer、PLE）**按行向量化**，`run(T,...)` 已用于 1 个序列的 T 个连续位置。
4. `kVerifyMaxT = 8` 是编译期行数上限（缓冲/图都按它开）。
5. 图矩阵：`exec_bm_[base*16 + S]`（槽组起点 × 槽数），管线模式 `batch_launch/batch_poll` 已存在（`--batch-groups`）。
6. MtpDrafter 是**单序列**设计（自带 K/V ring，`draft(T, tokens, p, a, drafts)` 从接受行续草稿）。

**缺口（要写的）**
- 窗口不支持"每槽多条 token 的链"（`record_window` 的 batch 分支每行 1 token）；
- MT=8 < S×L（4 槽×5 = 20 行；需要扩容缓冲/图）；
- 每槽接受判定 + 每槽 commit（机制在，接线要写）；
- 每槽草稿（drafter 多实例/多槽）；
- serve 循环一窗发多 token（BT 协议）、迁移/停止/边界语义。

## 2. 设计

### 2.1 链窗口（核心）

行模型：窗口含 `R = S×L` 行，**行序 l-major**：`row r = l*S + s` →（slot = base+s, l）。位置 `p_s + l`，step 描述符按 slot 的连续 cell。

为什么 l-major 关键：批槽分支里所有"状态相关"的调用都是**按行升序执行**的（GDN conv/step 原地推进、KV append、indexer append、PLE history advance）。l-major 保证同一 slot 的 l 严格递增 ⇒ 链条自然正确（后一行读前一行写出的状态），同时不同 slot 互不影响。跨链并行、链内串行——与 solo 的语义完全一致。

- **稠密部分**（q8_1 量化、MMVQ、norm/RoPE、router、MoE、head、门铃）：一次覆盖 R 行（权重摊销不变）。
- **注意力**：按行调用（现状就是每行一次 `qsa_block_scores/topk/resolve/attn`）；`l` 行的查询能看到本窗口内该槽已 append 的更早 cell（当前块路径），与 solo 一致——**这是精确性验证的头号重点**。
- **缓冲**：MT 从 8 提到 24（支持 4 槽×5 行；8 槽×3 行），相关 device/host 缓冲按 MT 线性增长，需核算 VRAM（现余 428 MiB；不够就动 `--vram-reserve-mib`/缓存槽）。
- **图矩阵**：`exec_bm_` 键扩展为 (base, S, L)；启动时按需捕获（首次使用捕获，现状如此）。

### 2.2 每槽接受与提交

- 窗口结束后（末级 stage 的 `batch_out`）：对每槽 `a_s = 最长接受前缀`（同 solo：`window[l+1] == outv[l]`）。
- 填 `m_commitb_`：每槽 `[n_keep=a_s+1, snap=a_s, pos_{p..p+a_s}]` → 各 stage 的 commit 图（已支持）。
- 管线模式：commit 不再"贴着窗口自动发"（现在无需主机决策），改为**末级出结果 → 主机判定（微秒级）→ 各 stage 发 commit**；管线组间重叠保留。
- 采样：**v1 仅贪心**（服务端已有逐槽采样参数；非贪心槽回退 1-token 窗口）。耦合草稿采样后续再接。

### 2.3 每槽草稿

- drafter 多槽化：每槽独立 K/V ring + 每槽 draft 轮。v1 实现取巧——**每槽顺序跑一次现有单序列 drafter**（MTP 层很小，S 次小前向远小于主窗口成本）；ring 每槽要 VRAM，先给每个槽较小的 ring（如 8192 cells）并实测质量/速度。
- 接受率按槽独立统计（现有 policy 是每请求）→ v1 用全局默认 spec 长度，`spec_min_p` 按槽自适应后续再说。

### 2.4 serve / 协议

- 一窗多 token：每槽每个窗口输出多行 `BT <slot> <tok>`（协议本身是按 token 发，server.py 的 `generate_batched` 只需确认顺序解析——待读）。
- `BDONE` 时机、`BSTOP` 语义（当前窗口边界停止）、迁移（solo↔批槽）沿用现机制。
- 约束：`--batch N` 槽数与 `L` 的乘积 ≤ MT；默认配置 `--batch 4` + spec 4（5 行/槽 = 20 行）。

## 3. 阶段与验收

| 阶段 | 内容 | 验收 |
|---|---|---|
| **A** | 链窗口（无草稿）：喂已知 token 链，逐行输出与 solo 逐 token 一致 | 扩 `tools/batch_test.py`：同 prompt 单路 vs 4 槽链式，**逐 token IDENTICAL**（精确档 `STRATA_IQ_MT_MIN=1` + `--pcie-frac 0`）；状态哈希对账（复用引擎自带 `STRATA_STATE_HASH*`） |
| **B** | 每槽草稿 + 接受 + 多 token 提交 | 贪心输出与 solo 逐 token 一致；4 槽并发速度对比（目标 ≥1.5×） |
| **C** | serve 接入、并发矩阵复测、稳定性（断连/崩溃注入沿用现有测试） | `~/bench` conc/ctxconc + batch_test |
| **D** | （可选）采样态的草稿、prefill/批窗口交错（消灭长 prompt 冻结） | — |

每个阶段跑在**维护窗口**（引擎测试需独占 VRAM，服务需停）：停服 → 装新二进制 → 跑测试 → 通过则继续，否则回滚重启。构建 ~10 分钟，模型加载 3–5 分钟（页缓存热）。引擎测试可在单卡或双卡配置下跑。

## 4. 风险与回滚

- **VRAM**：MT 扩容与每槽 drafter ring；实测算账，必要时缩 ring / 减槽。
- **精确性**：链内注意力（当前块）、indexer top-k、commit 的 pos 序列——用 STATE_HASH 逐层对账。
- **管线复杂度**：接受判定插入管线会引入同步点；先做非管线（G=1）版本，通过后再接 `--batch-groups`。
- **回滚**：`engine/strata` 备份（现有 `.pre-batch` 之外再加 `.pre-mtp`）；配置回退即回到现状态。源码改动全在 git 工作区，可 `git diff` 审阅、`git checkout` 回退（注意保留现有一部分本地改动）。

## 6. 进展与实测约束（2026-10-06 更新）

**Stage A 通过**：链式窗口（slot-major 行布局、每槽携带 token + L-1 教师 token）在**精确档**下逐 token 与 solo 完全一致——单槽 L=5 ×2 组、双槽 L=3 ×2 组全 PASS（`tools/batch_chain_test.py`，`tools/stageA-window.sh` 停服自动跑）。自适应 `--pcie-frac` 下会偶发漂移（与 solo 对比每次可差一行；生产口径可接受，与现有批处理一致）。

**新发现的关键约束（v1 采用 R≤8）**：
- GPU 专家命中内核 `s2_expert_grouped.cu` 的 `GMAX = 8`（`static_assert(GMAX >= kVerifyMaxT)`），组 = 一个专家的所有窗口条目；超过 GMAX 的条目被**静默丢弃**（内核内 `min()`）。xs_q 等静态共享内存随 GMAX 线性涨（8 行 ≈ 22.5KB，24 行 ≈ 69KB > sm_89 静态上限 48KB，且占用率崩）——**不能直接提 GMAX**。
- 因此 **v1 限制：窗口行数 R = 每槽链长 L × 每组槽数 S ≤ 8**（生产配置 `--batch 4 --batch-groups 2` → S=2，L≤4；零内核改动）。解除限制的后续方案：让计划构建侧（`publish_plan` 主机侧 + `resident_plan_kernel` 设备侧）把 >GMAX 的组**拆成多个 ≤GMAX 的组**（数组容量足够，无需改内核）。
- 另：`max_t_`（verifier 行数上限）来自 `max(std::max(o.spec, o.batch))`（当前 =6），Stage B 需改为 `max(spec+2, S×(spec+1))`。

## 5. 立即开工顺序

1. 备份二进制 + verify.cpp/generate.cpp/mtp.* 快照；
2. 阶段 A：`verify.hpp/cpp` 行模型/缓冲/图矩阵 + `stage_batch/run_slots/commit` 接线；
3. 写 A 的测试驱动（batch_test 扩展 or 新增 `tools/batch_chain_test.py`）；
4. 构建 → 维护窗口验证 → 阶段 B。

## 7. P2 批量化 drafter（2026-10-06 实施）

**为什么**：Stage B 失败的性能根因 = chain_step 对每个槽各跑一次 `draft()`（每槽 1 次 round 图 + 0~2 次 step 图，
每次都是单行前向 + 主机往返）。S=4 时一个窗口 = 4~12 次串行启动 → GPU 等待 8.8→34.7ms、4.7 tok/s。

**实现（已编译，未部署）**：
- `MtpDrafter::draft_batch(S, L, tokens, pos, accept, drafts, min_p, n_drafts)`（`src/core/mtp.cpp`）：
  S 槽整链 **一张捕获图**（键 S*16+L）：① catch-up：S*L 行（行 k*L+j = 槽 k 的第 j 个 cell，R 来自各槽
  `r_owned_` staging，K/V 写各槽自己的状态）；② 每槽 1 行 full（接受行，行号走设备端 `bidx_[k]`，R/token 由
  `mtp_select` 从 catch-up 块内取出）；③ 链式步 j=1..L-2（每槽一行）。全程 **零内核改动**：`record_forward`
  新增按行槽映射（`row_slots_`），K/V append 与 attention 每行取该行的状态（与 verifier 批窗口同模式），
  其余 MMVQ/MoE/head 本来就是行批量化内核。
- 引擎侧 `chain_step`：删除每槽 draft 循环 → 每槽 R staging 一次拷贝 + **一次 `draft_batch`**；
  每窗口主机往返从 S×(1+steps) 次降到 1 次。
- `--batch-mtp` 时 `mtp.load` 的行容量从 `o.spec` 提升到 `kVerifyMaxT`（S*L ≤ 8 是硬约束）。

**首次 GPU 测试抓到并修复的 bug（重要教训）**：
- 症状：`free(): invalid next size (fast)` 堆损坏崩溃（solo 路径第二问即触发）。
- 根因：行容量 6→8 后，`draft()` 尾部清零循环 `for j<n..max_t_-2: drafts[j]=0` 按 `max_t_` 写，
  而调用方的 `drafts/dprob` 向量按 `o.spec`(6) 开 → 越界 1 个 int。**旧代码是靠 `max_t_ == o.spec` 的
  隐式巧合免于此 bug**。
- 修复：① 所有喂给 `draft()/draft_first()` 的输出缓冲一律按 `kVerifyMaxT` 开（solo 与 serve 请求路径）；
  ② 链长语义显式化：`set_max_drafts(S_mtp - 1)` 改为**无条件**设置（不再依赖 max_t_ 与窗口相等）；
  ③ 契约写进 `mtp.hpp` 注释（`drafts/probs` 必须容纳 kVerifyMaxT 项）。
- 未部署：生产仍跑 `strata.pre-chains`（md5 一致），配置无 `--batch-mtp`。

**验证门槛（下一窗口）**：`tools/stageB-window.sh`（停服→`batch_chain_live_test.py --slots 2` 逐 token 一致
→通过则部署+开 `--batch-mtp`）→ `~/bench` conc 1/2/4/8 对比基线（见 `runs/conc-p2-before`：96.5/77.0/118.1/131.3 聚合）。
**注意**：任何停服测试必须先征得用户同意（服务已对外）。

## 8. 上线、生产崩溃与回滚（2026-10-06 晚）

- **正确性 PASS**：`batch_chain_live_test.py --phases 1,2,3,4`（精确档）逐 token 与 solo 一致（S=1/2/3/4
  各 48 token），已部署（二进制 md5 与 build 一致）并开启 `--batch-mtp`（配置 `--vram-reserve-mib` 700）。
- **生产崩溃**：压测中引擎**反复崩溃重启 37 次**（exit 1、无错误输出；最后一行日志恒为
  `captured the batch window over slots [0, 3)` / `[0, 4) with a chain per slot`）。压测数字因此崩坏：
  1/2/4/8 路聚合 38/40/54/23（基线 96/77/118/131），8 路 TTFT 25-34s。
- **处置**：**回滚 `--batch-mtp`**（保留新二进制；未开 flag 时 `max_t_=o.spec`，行为与旧版一致），
  服务恢复稳定（复测 conc-2/4 = 61/131 聚合，与基线同量级）。
- **待定位**：崩溃只在"生产档"出现（自适应 `--pcie-frac`、可能有采样请求、与用户真实流量混跑），
  精确档（`--pcie-frac 0 --adapt-every 1000000`）全过。下一窗口用生产档复现（候选：采样槽回退路径、
  自适应专家计划在 8 行链窗口下的交互）。
- 配置注意：`--vram-reserve-mib` 曾被改为 **1600**（非本次改动，保留），下次引擎重启才生效。

## 9. 崩溃根因定论 + 修复 + 最终性能（2026-10-06 晚）

**根因**（证据链）：崩溃 = 链图**懒捕获时 VRAM 不足**（生产 `--vram-reserve-mib 700` 下"全部加载后仅 416 MiB 空闲"，
且自适应档提示路径借走 ~3.94 GiB 专家槽）→ `capture_batch_chain`/`run_slots_chain` 的捕获失败 → `return 1` 退出
（exit code 1、无显式错误行——与 37 条"最后一行是链窗口捕获"的崩溃记录完全吻合）。精确档测试全过是因为
`--pcie-frac 0` 不借那 3.9 GiB。

**修复（用户亲改 + 本次补强）**：
1. `chain_off` 降级（用户 16:04 改）：链窗口/批链草稿任一失败 → 打印原因、永久关闭链、**引擎绝不退出**（走 1-token 窗口）；
2. 本次补强（`generate.cpp`）：不链的场景（chain_off / L<2 / 采样槽回退）改走**流水线 `pump`**（此前链模式会绕过
   `--batch-groups` 流水线，8 路因此掉 12%）；链窗口前先 `pipe_drain()`，流水线组不与之在途重叠；
3. 诊断工具：`tools/crash_trace.c`（LD_PRELOAD：SIGSEGV/ABRT + `exit(1)` 钩子打调用栈）、`tools/chain_prod_repro.py`
   （生产档复现驱动）、`~/bench/soak_chain.py`（生产形态浸泡）；调试包装 `tools/strata-trace.sh`（收官时换回 `engine/strata`）。

**最终压测（`runs/conc-p2-chain-v2`，1/2/4/8 路聚合 tok/s）**：**106 / 94 / 149 / 153** —— 对基线
（96.5/77.0/118.1/131.3，`runs/conc-p2-before`）**全面 +10%~+26%**，全程零崩溃（draft 接受率 0.51-0.58）。
8 路（S=8 → L=1 不链）靠"回退走流水线"回到并超过基线。

---

## 10. MTP 专项实测（2026-10-06 晚 · 出口口径）

**硬事实：serve 模式强制 MTP。** `strata --serve` 若缺 `--spec T` / `--mtp DIR` / `--prefill CHUNK`，直接
`exit 2`（`src/program/generate.cpp:4180`，实测把 `--mtp` 从配置里去掉后引擎起不来、服务 502 数分钟）。
→ **不存在"关掉 MTP 跑基线"**；生产可对照的只有"**批槽是否用链式 MTP**"（`--batch-mtp`）。

**A/B**（`~/bench/mtp_ab.sh`，1K/8K × 1/2/4 路，长回答 256 token、贪心，`runs/mtp-ab/`）：

| 负载 | 链式批槽（现生产） | 去掉 `--batch-mtp` |
|---|---|---|
| 1K / 1 路 | 解码 **126.9**（聚合 81.8） | 解码 121.0（聚合 80.3） |
| 1K / 2 路 | 聚合 **71.9** | 61.5 |
| 1K / 4 路 | 聚合 134.6 | **170.4** |
| 8K / 1 路 | 解码 **140.8** | 130.1 |
| 8K / 2 路 | 聚合 **77.8** | 51.7 |
| 8K / 4 路 | 聚合 78.4 | **90.4** |

**读法**：1–2 路链式更好（把每窗口的固定开销摊薄）；4 路单点采样反而"去链更快"（与上午 `run.py`
口径的 4 路 118→149 矛盾）→ **样本波动大，未改生产**。候选优化：`chain_step` 里改成 S≤2 才链、
S≥4 直接 `one_group()`（跨卡流水线），下次窗口用多轮采样定论。

**草稿接受率**（`~/bench/parse_engine_log.py`，单路 256 token 长回答；1k 50–53%、8k 59–62%、32k 65%、
128k 59–66%、262k 64–68%、512k 58–69%、1M 60–85%）：接受率随上下文变长而升高（长上下文里草稿更容易命中）。

**解码速度与上下文无关**（出口实测单路）：1k 121 / 8k 141 / 32k 130 / 128k 120 / 262k 108 / 512k 122 /
1M 117 tok/s —— MTP 在长上下文同样有效，掉速来自 prefill（TTFT），不是解码。

---

## 11. Prefill 交错（#2 落地，2026-10-07）

**症状（实测基线，旧二进制）**：两个会话正在批槽里流式解码时，一个新请求带着 ~120k 全新提示词到达。
引擎在服务循环里**内联**读该提示词（`sp.run` 一次读完），期间所有批槽冻结：

- 基线（`~/bench/freeze_ab.py --label baseline-A`，直连 8090）：读取窗口 18.64 s，槽内流**最长断流
  19.45 s**、停滞合计 ~19.9 s（两个槽一样）；召回标记 YES。
- 引擎日志佐证：`prompt 119689 tokens = 0 reused + 119689 read in 17840 ms (6708.8 tok/s)`。

**改动**（`src/program/generate.cpp` 服务循环"parts"段，`#prefill-yield`）：批量读**分段**进行
（`STRATA_PREFILL_YIELD_CHUNKS` 个 chunk 一段，默认 2），段与段之间**让出**给批槽：

1. `refill` 归还借用的缓存槽（窗口必须看到完整专家缓存——现有设计不变量），
2. 跑 `chain_step`/`batch_step`（`STRATA_PREFILL_YIELD_STEPS` 个窗口，默认 12），
3. `lend` 再借回来继续读。

用的正是 parts 循环本来就在 part 边界（turn/root）执行的
"批量读 → refill → 窗口 → lend → 批量读"序列，只是更细。无活跃槽时不 refill（保持借出，零开销）；
串行流水线在让出前 drain；`drive.d.failed` 清零；busy 状态复原。回滚二进制：
`engine/strata.pre-yield`。

**让出成本（引擎 trace 实测，每段一次）**：

| 项 | 耗时 | 说明 |
|---|---|---|
| refill（归还借出槽） | **~304 ms** | PCIe 带宽瓶颈（每卡 ~3500 槽 × ~1.5 MB） |
| 12 个链式窗口 | ~340–370 ms | ~28 ms/窗口（3 槽，6 行/窗口） |
| lend（再借回） | 0.2 ms | 布局参数未变，不做 relayout |

**结果**（同参数三次运行，`freeze_ab.py`，直连引擎）：

| 版本 | 槽最长断流 | 120k 读取（引擎日志） | 召回 |
|---|---|---|---|
| 基线（旧二进制） | **19.45 s** | 17.84 s (6709 tok/s) | YES |
| yield chunks=4 / steps=1（首版） | 6.28 s | 17.84 s | YES |
| **yield chunks=2 / steps=12（定稿）** | **3.86 s** | 21.66 s (5578 tok/s, +21%) | YES |

**权衡**：长新提示词读取慢 ~+21~24%（每段 ~0.65 s 让出，7 段/120k），换来并发会话从"整段冻结
~20 s"变为"最长 ~4 s 断续"；引擎内批窗口速率（117–130 行/s）、命中率（98–100%）不变。
不变量核对：运行时 `admit()` 在缓存满时恒返回 `kNotResident`（启动 profile 填满后无运行时填槽），
adapt 交换只写 resident 受害者槽（借出区已标未驻留），故窗口与借出并存安全——但定稿仍走 refill 路径，
保守。

**调参**（env，重启生效）：`STRATA_PREFILL_YIELD_CHUNKS`（段大小，0=关闭交错回旧行为）、
`STRATA_PREFILL_YIELD_STEPS`（每段给槽的窗口数）。断流上限 ≈ 段读取时间 + 让出时间；
读取开销 ≈ (304 + steps×28) ms / 段。STRATA_TRACE=1 时每段打印让出的 refill/窗口/lend 明细。

**同期观察（待办）**：有一客户端持续打 ~110–120k 全新（`0 reused`）提示词；每个会话 park 出
~2.6 GB 快照，40 槽 / 16 GiB 停车位被打满（`evictions` 持续增长）→ 反复发生"新鲜巨提示词"会互相
驱逐停车快照。候选：给 park 加大最小空闲、或按提示词大小跳过 park。读取仍互相串行（ctl 一次一个
读），TTFT 排队问题未解决（需可恢复读的重构），本改动只解决"读期间解码冻结"。
