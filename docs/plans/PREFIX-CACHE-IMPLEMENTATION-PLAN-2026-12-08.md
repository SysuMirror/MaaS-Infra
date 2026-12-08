# Paged 块级前缀共享 —— 完整实施计划（等模块解耦后执行）

> 目标：多并发**同前缀长上下文**请求复用同一份 KV block（零拷贝 + refcount），
> 让"有缓存的多并发长上下文"全部命中，TTFT 从 3.7–11.6s 降到 ≈ 单条 prefill（~2s）。
> 本文件是 S3–S5 的完整计划；S1/S2 已完成并提交。模块解耦完成后按此执行。

---

## 0. 一句话现状
- **paged host 池已生产**（`STRATA_KV_PAGED_HOST=1`, pool 4M blocks, RAM ~100GB），每块有 `ref` 计数（注释 "sharing later"）。
- `--prompt-cache` 是**每会话 checkpoint**（快照续跑），**不是**全局 token-prefix 缓存 → 并发不同会话同前缀**不共享**，实测 4 路并发同 20K 前缀只有 1 路命中（其余 full 20025 read），TTFT 2–11.6s。
- `SharedKV`（`STRATA_KV_SHARE_PREFIX`）只共享 host K/V 的 **byte-delta 后缀**（实测 upto~30 token），不共享 20K 前缀；且会与 APC 冲突（二选一）。
- **已完成**：S1 内容寻址前缀索引（`include/strata/core/prefix_share.hpp`，18 单测过）；S2 池侧 borrow/register/release + **per-stage 索引**（`src/core/layer.cpp`，编译通过，opt-in `STRATA_PREFIX_SHARE`，未接线）。见 commit `6625067`/`b694d61`/`e393e3b`。

---

## 1. 目标与量化收益
| 指标 | 现状(并发同20K前缀) | 目标 |
|---|---|---|
| 并发 4 路同前缀 cached_tokens | 1/4 命中 16384，其余 0 | **4/4 命中 ≈20K** |
| 并发 4 路同前缀 TTFT | 3.7 / 5.9 / 8.0 / 9.3s | **≈2s/路**（只读各自后缀） |
| 8 并发算术正确性 | 8/8（paged 现态） | **保持 8/8×多轮，无串块** |
| 内存 | 共享块不额外占池 | 共享块只占 1 份（refcount） |
- 场景价值：同一 system prompt / 同一长文档 / agent 连续多轮 —— 真实热场景。

---

## 2. 原理（KV 共享）
前缀 token 的 KV 对**所有相同前缀的上下文完全相同**（attention 只看 KV 内容，与后续后缀无关）。所以前缀块一旦写入即**不可变**，可被任意多会话**只读**引用。方案 = vLLM Automatic Prefix Caching（APC）：
- **内容寻址 key**：块 b 的 key = `H(key_{b-1}, tokens[b*ps..(b+1)*ps))`（链式，O(1)，不存全前缀）。相同 token 前缀 → 相同 key 链 → 命中同一池块。
- **refcount**：池块 `ref` = 引用它的会话数；`free` 时 `--ref`，归 0 才回 `free_list`。
- **per-stage**：双卡共一个 host 池，同 token 前缀在两卡映射到**不同**池块（不同层 KV）→ 每 stage 一个索引（S2 已做）。

---

## 3. 数据流（一次同前缀请求）
```
prefill 入口 (pos0==0, 新会话):
  1. 取本会话本 stage 的 QsaState + prompt tokens
  2. matched = qsa_kv_prefix_borrow(ss, g, tokens, n, stage)
       对 b=0.. 查 prefix_idx(stage).lookup(key_b):
         命中且池块 ref>0 → host_block[b]=donor_pb, ref++, 继续
         否则 break
       → 写 host_block[0..k-1] (H2D 同流), paged_frontier=k-1
       → 返回 k*ps (matched cells)
  3. 只读后缀: 从 token k*ps 开始正常 prefill (传 pos0=k*ps, tokens+k*ps, n-k*ps)
     (前缀 KV 由 host 共享块经 resolve→VRAM 供给 attention, 不需重算)
  4. 读块时 qsa_kv_prefix_register(ss, g, tokens, n, stage): 新写块 key→pb 入索引
会话结束/换会话:
  5. qsa_kv_prefix_release(ss, g, tokens, n, stage): 本会话映射的块 --池ref；本会话最后一员且池ref将归0 → 索引 release(key)
     (qsa_kv_paged_free 已按 host_block 做 --ref；release 补"索引条目"清理)
```

---

## 4. 关键正确性点（必须实现对，否则串块）
1. **前缀块冻结**：共享块被某会话后续续写 token 落到同一块时必须 **COW**（新开一个池块 + copy 旧块 K/V），不能原地写——否则污染其它 borrower。判断：块 b 的 `ref>1`（被共享）且本会话要写它 → COW。
2. **VRAM page_table**：borrowed 块首次被 attend 时 `resolve` 从共享 host 块拷到 VRAM slot（已有机制）；不同会话各自 VRAM slot 指同一 host 池块 → 内容相同，OK。共享块的 VRAM slot **不可被写**（只读缓存），decode 追加只能写本会话的**私有**新块。
3. **流顺序**：`host_block` 是 device 内存，borrow 的 H2D 必须与后续 append/resolve **同流排序**（照抄 `qsa_kv_paged_ensure` 的 cudaMemcpyAsync 模式）；跨 stage 用 `OnDevice`（沿用 paged 5 修的 pump cross-stage 约定）。
4. **索引与池 ref 一致**：只用 `g_host_pool.ref` 作为权威计数；`prefix_idx` 的 Entry.ref 与其镜像同步（borrow 两者++，release 两者--）。任何一方失配 → 泄漏或提前释放。
5. **重复登记**：两个会话几乎同时写同一新块（race），`insert` 返回已被占的 pb → 本会话应改为 **借用** 已登记块（重映射 host_block[b]=ev）并释放自己刚写的块，或简单丢弃自己块（低效但正确）。
6. **free / idle**：`STRATA_KV_FREE_IDLE` 的 idle 释块**不得**回收 `ref>1` 的共享块；只回收 ref==1 且无会话映射的。
7. **与 SharedKV 二选一**：启用 APC 时强制 `STRATA_KV_SHARE_PREFIX=0`（两者都改 host 读地址，叠加语义不清）。
8. **lazy 池**：`STRATA_KV_POOL_LAZY` 已知动态 register 会毒化上下文（默认关）；APC 不依赖 lazy，用固定池。

---

## 5. S3–S5 实施步骤（逐处改 + 逐处验）

> 依赖：用户先完成"模块解耦"——**解耦后必须保留的接口契约**见 §7。解耦若改了 prefill/admit 的调用形状，先对齐本节锚点。

### S3 接线到 prefill 入口（功能核心）
- **S3.1** 入口定位：batch admit 的新 prompt 读起点（`generate.cpp` `sp.run(ids.data()+q, r-q, q)` 的首次 q=0；参考 `admit_slot`、`read_part`、`lent`/checkpoint 恢复路径 **19624** 附近）。**先只接"全新会话无 checkpoint 可恢复"这条最简路**，checkpoint/lent/co-read 路径暂不接（保正确）。
- **S3.2** 在首次读前：对本 slot 的每个 stage 的 `QsaState`（`bslot_ss[k][slot]->qsa_states[...]`）调 `qsa_kv_prefix_borrow(st, g, tokens, n, k)`，取**各 stage matched 的最小值** `m = min_k matched_k`（两 stage 必须同起点，否则回退 0）→ 设读起点 `q0 = m`。
- **S3.3** 前缀已由共享块提供：确认 resolve 对 borrowed 块从 host 共享块拷到 VRAM（读 `page_table` miss→copy 路径已按 host_block 读，borrow 已把 host_block 指 donor）。
- **S3.4** 读后缀过程中每封口一块 b≥k：`qsa_kv_prefix_register`（按 stage）。
- **S3.5** 会话结束/换会话：`qsa_kv_prefix_release`（按 stage，需 tokens——从 slot 的 `ids` 取）。
- **S3.6** COW：在 append 写块 b 前判 `g_host_pool.ref[host_block[b]]>1` → 新分配 pb'→copy→重映射→再写（只在 decode 追加 / 续写命中共享块时触发）。

### S4 VRAM / 图捕获 / 淘汰交互
- **S4.1** captured graph 读 `host_block` 是 device 内存（间接），borrow 的 H2D 在 capture 外、launch 前完成即可（沿用 ensure 的 capture 守卫）。
- **S4.2** LRU 淘汰只收 `ref==1`（S1 已保证）；borrowed 块不淘汰。
- **S4.3** 池 exhaustion：共享块省空间；`STRATA_KV_FREE_IDLE` 与 APC 叠用要保证 idle 不收 ref>1。（可选：先关 FREE_IDLE 跑 APC。）

### S5 验证（隔离 lane，绝不先动 live）
1. **单测**：S1 18 项（已过）；补 borrow/register/release 的池级 CPU 单测（构造假池）。
2. **隔离 lane（paged + STRATA_PREFIX_SHARE=1，maxctx 小）**：
   - 顺序：prime 20K → 单请求 cached≈20K、TTFT≈2s（现状已能）。
   - **并发同前缀 ×4/×8**：每路 `cached_tokens≈20K`、TTFT≈2s、`finish` 正常。
   - **算术 parity**：8 并发唯一算术 ×5 轮，全 8/8；**不同后缀同前缀**交叉验证（各自答案正确，无串块）。
   - **召回**：needle 200K 同前缀并发，各自 needle 正确。
   - **压力**：多轮（borrow→free→再 borrow）无泄漏（池 ref 回零、free_list 回收）、无 crash。
   - **关闭对照**：STRATA_PREFIX_SHARE=0 时行为与现状一致（回归）。
3. **生产灰度**：先在低峰把 `STRATA_PREFIX_SHARE=1` 开在一条灰度 lane（或生产但健康监控 + 一键回滚 env），观察 cached 命中率、算术探针、watchdog、OOM。
4. **硬门槛**：并发算术 0 容错；任一串块 → 立即回滚。

---

## 6. 风险与回滚
- **串块 / KV 污染**：最高风险（历史返工 5 次）。防线：前缀块冻结 + COW + refcount 一致性 + 并发 parity 硬门槛。
- **池 ref 泄漏/提前释放**：索引与池 ref 双计数失配。防线：单源权威（pool.ref）+ 单测 + 泄漏探针。
- **性能回退**：borrow 的锁/拷贝开销。防线：opt-in、命中才走、miss 零开销。
- **回滚**：一个 env `STRATA_PREFIX_SHARE=0` + 重启（不改代码即可回）。代码全 gated。
- **与解耦冲突**：解耦改了 prefill/admit 形状 → 先对齐 §7 锚点。

---

## 7. 依赖模块解耦的接口契约（解耦时要保住这些）
APC 接线依赖以下**形状**；解耦若改名/改签名，请保留等价接口或提前告知：
1. **每 slot 每 stage 的 QsaState 可从 admit 处拿到**（`bslot_ss[k][slot]->qsa_states[...]`，或解耦后的等价句柄）。
2. **新 prompt 读入口能拿到**：tokens 指针 + 总长 n + 可否设读起点 q0（而不是强制从 0 读）。
3. **per-block 封口回调**：读块 b 完成时能拿到 (b, tokens) 以登记（否则只能在整段读完后一次性 register，牺牲精确定位）。
4. **会话结束能拿到 tokens**（release 需要重算 key）。
5. **池 `g_host_pool.ref` + `free_list` 的语义不变**（block 级 refcount）。
6. **append 写块的入口可拿到 host_block[b]**（COW 判断用）。
- 反馈：解耦若把 prefill 的"读后缀"做成显式参数（推荐），S3 会更干净——直接传 `(tokens+m, n-m, pos0=m)`。

---

## 8. 工作量与里程碑
| 阶段 | 内容 | 粗估 |
|---|---|---|
| S3.1–S3.5 | batch 入口接线（最简全新会话路径）| 1–2 天 |
| S3.6 | COW（续写命中共享块）| 0.5–1 天 |
| S4.1–S4.3 | VRAM/图捕获/LRU/free-idle 交互 | 0.5–1 天 |
| S5 | 隔离 lane 验证矩阵 + 灰度 | 1–2 天 |
- 顺序：解耦完成 → 对齐 §7 锚点 → S3 最简路 → 隔离 lane 验 → 再扩 checkpoint/co-read 路 → COW → 灰度。

---

## 9. 出处
`src/core/layer.cpp`（HostBlockPool/ref、qsa_kv_paged_ensure/free、S2 helper）、`src/program/generate.cpp`（batch admit/prefill 17697–19630、`sp.run(ids+q,r-q,q)` 19437、checkpoint/lent/co_set）、`include/strata/program/conv_cache.hpp`（"one branch of history" 限制）、`include/strata/core/prefix_share.hpp`（S1 索引）、`docs/reports/QWEN4-40SERIES-OPT-2026-12-07.md` §9-10（缓存并发实测数字）、memory `qwen4-paged-batch-fix`（paged 5 修与串块史）、`docs/plans/PREFIX-CACHE-SHARED-BLOCKS-2026-12-08.md`（初版设计）。