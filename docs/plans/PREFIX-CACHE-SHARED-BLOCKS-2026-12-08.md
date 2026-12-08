# Paged 块级前缀共享（跨并发，vLLM APC 式）— 设计与实现

目标：多并发**同前缀长上下文**请求共享同一份 KV block（零拷贝、refcount），
让"有缓存的多并发长上下文"全部命中，TTFT 从 2–11s 降到 ~单条 prefill。

## 现状（代码级）
- paged host 池：`src/core/layer.cpp` `HostBlockPool`：固定块 `free_list` + **每块 `ref` refcount（注释 "sharing later"）** + 每会话 `map.host_block`（逻辑块→池块）+ `paged_frontier`。`qsa_kv_paged_ensure` 按需**新分配**池块（ref=1），`qsa_kv_paged_free` 按 ref-- 归还。
- `--prompt-cache N` 是**每会话 checkpoint**（快照续跑），**不是**全局 token-prefix 缓存 → 并发不同会话即使同前缀也不共享。这就是并发只 1/N 命中的根因。
- `SharedKV`（`STRATA_KV_SHARE_PREFIX`）只做 host K/V 的 **byte-delta 后缀共享**（upto~30tok），不做 20K 前缀的块级共享。

## 设计（全局 APC，opt-in `STRATA_PREFIX_SHARE=1`）
1. **全局前缀 radix**：`trie<token_block_key → {pool_block_list, refcount, last_used}>`，按 `page_size`(=4) token 一块做键；键=该块起点的 rolling token 序列（用块内容的 hash 链：`key_b = H(key_{b-1}, tokens[b*ps..(b+1)*ps))`，O(1) 查/插，避免存全前缀）。
2. **prefill 入口**（`Prefill::run` / batch prefill）：对新会话 pos0=0：
   - 计算请求 prompt 的块键链；在 radix 里找**最长匹配前缀** `k` 块（且所有池块仍 ref>0）。
   - 把 `map.host_block[0..k-1]` 指到 donor 的同一批池块，`ref[pb]++`，`paged_frontier=k-1`，`page_table` 相应标记可复用（VRAM 命中则不动，miss 则 resolve 从共享 host 块拷）。
   - 从 token `k*ps` 开始正常 prefill（只算后缀）。
   - prefill 过程中每封口一个块 b（page_size token 写完），把 `(key_b, pb)` 登记进 radix（ref 已含本会话 1）。
3. **释放**：会话 reset/free 时 `ref[pb]--`；radix 条目随 ref 归零移除（或 LRU）。跨会话共享的块在所有 borrower 释放后才回 free_list。
4. **一致性**：共享块**只读复用**（前缀 KV 对所有上下文相同，attention 结果一致）；owner 写后缀到**自己新块**，不碰共享块 → 无 COW 需求（前缀一旦写入即不可变）。若某块被后续 token 写入（同会话续写），必须 COW（新块+copy）——即"前缀块冻结"。
5. **并发正确性**：radix 全局、加锁（`g_host_pool.mu` 或独立锁）；ensure/free 已按池锁。borrow 时在锁内 ref++。

## 分步落地
- S1：radix 数据结构 + 键链（块 hash 链），opt-in 关时零开销。编译单测。
- S2：prefill 入口 borrow 最长前缀（host_block 指 donor，ref++），只读后缀。
- S3：封口登记；free 时 ref-- 与 radix 清理；跨会话释放。
- S4：COW（会话在前缀块上续写时）+ VRAM page_table 交互（共享块 resolve 命中）。
- S5：隔离 lane：并发同 20K 前 N 路全部 cached_tokens≈20K、TTFT≈单条；算术 8/8×N 多轮 parity；再切生产。

## 风险 / 边界
- paged + 双卡 layer-split：`map.host_block` 每会话每卡独立；radix 键需涵盖两卡块（或按 stage 分 radix）。
- 与 `STRATA_KV_FREE_IDLE`（空闲释块）、lazy 池（`STRATA_KV_POOL_LAZY`，已知动态 register 会毒化上下文，默认关）交互：共享块不能进 idle-free 的直接回收，须等 ref=0。
- 与 SharedKV(host_delta) 叠加：二者都改 host 读地址，需二选一或明确优先级（建议 APC 管前缀块，SharedKV 关）。
- 正确性硬门槛：并发同前缀 + 不同后缀，答案必须各自正确、无串块（参考 paged batch 5 修的历史串块教训）。

## 出处
`src/core/layer.cpp`（HostBlockPool/ref、qsa_kv_paged_ensure/free）、`src/program/generate.cpp`（Prefill::run / prompt-cache 参数 1280-1321）、`docs/reports/QWEN4-40SERIES-OPT-2026-12-07.md` §9-10（TTFT/缓存实测）、memory `qwen4-paged-batch-fix`（paged 5 修与串块史）。