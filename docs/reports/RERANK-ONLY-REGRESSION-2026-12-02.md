# 1M rerank-only 回归与深埋针 bug 修复（2026-12-02）

> 日期：2026-12-02（北京）
> 对象：网关 `rag-proxy` 的 rerank-only 检索（`retrieve_mode=rerank`，11-30 恢复 1M 的方案）
> 结论：**修复了一个“单条巨型消息整轮被排除出检索池”的结构性 bug；修复后 437K 字符 / ~311K token 的深埋针可正确召回**。

## 1. 测试方法

脚本 `tools/rerank-only-regression.py`，打公网网关 8080、模型 `qwen3.8-flash`（普道 B）：

| case | 文档 | 预期 |
|---|---|---|
| A | 291,513 字符，样本 0700 的序列号 QX-7391 埋在 7.8% 深度 | 回答 QX-7391 |
| B | 142,997 字符，三条措辞几乎相同的校准记录，只有 1200 是 CAL-8821 | 回答 CAL-8821 |
| C | 291,513 字符，针在样本 1800；同一 session 追问负责人 | QX-5512 / 王工 |
| D | **437,273 字符（≈311K token，超过原生 262K）**，同 A 的针 | 触发 rerank 组装并召回 |

## 2. 结果

### 修复前

- A/B/C：**3/3 PASS**，但 prompt_tokens 只有 207,587 / 103,067——**都在原生 262K 以内，网关直接透传，没有走 rerank 组装**；
- C 的同会话追问用了 **372 s**（当时普道 24 在途，疑似排队/停车驱逐）；
- **D：FAIL**。`est_prompt_tokens=311,347` 触发了组装，但留档显示 `memory_tokens=0、retrieve_ms=0.0、turns_total=turns_recent=1`：
  检索块为空，只保留最近 65,538 token，模型只看到样本 5630–9000，自信地答了“0700”。

### 根因（结构性 bug）

- `recent_window()` 对**单条超预算消息**会截尾保留（注释明确说“被剪掉的部分仍可被检索召回”）；
- 但 `build_memory_block_rerank` 的检索池按 **`turn`** 排除最近窗口——一份一次性粘贴的大文档是**一个 turn**，
  整轮被排除，头部/被剪掉的部分永远进不了检索池；
- 于是“最近窗口 + 空检索块”被当成正常组装，`mode=assembled` 但旧上下文全部丢失——比 400 更危险。

### 修复

- `recent_window()` 额外返回 `trimmed_kept`（被截尾消息的保留文本）；
- 检索池改为 **按 chunk 是否在逐字窗口内** 排除：被截尾的消息只有保留段算“最近”，
  头部 chunk 可被检索；整条被移出窗口的消息（巨型回合保留短单元时）也可检索；
- 新增 `_chunk_in_recent()` 统一 rerank-only 与向量两条路径；`test_chunking.py` 增加“单条巨型消息”用例。
- 部署：`rag-proxy` 已重启（备份 `rag_proxy.py.bak-20261202-deepneedle`），公网 health 200。

### 修复后（同一 case D）

| 指标 | 修复前 | 修复后 |
|---|---:|---:|
| 结果 | FAIL（答 0700） | **PASS（答 QX-7391）** |
| prompt_tokens | 116,676 | 204,578 |
| `memory_tokens` | **0** | **50,504** |
| `retrieve_ms` | 0.0 | 7.3 s |
| 检索候选 / 选用块 | 0 / 0 | 172 / 65 |
| `trimmed_recent_msgs` | — | 1 |
| 总耗时 | 87.6 s | 51.8 s（普道当时仍忙） |

## 3. 结论与边界

- rerank-only 对**单条粘贴文档**的深埋针现在可用；这次修复补上了 11-30 恢复方案里没覆盖的形态。
- A/B/C 的“3/3”只证明**原生窗口内**的长 prompt 正常，不是 1M 能力；真正的 1M（>262K）测试是 case D。
- 同会话追问 372 s 的问题未解：需在安静窗口区分“排队”与“停车驱逐/重读”，并看 `parked/evictions`。
- 本轮测试都在普道高负载时进行（12–24 在途），延迟数字包含排队；严格性能数字需安静窗口。
- 修复只改检索池的排除规则，不改分块/重排/预算；回滚 = 恢复备份并重启网关。

## 4. 出处

- 脚本：`tools/rerank-only-regression.py`；日志：`~/logs/rerank-only-regression-*.log`
- 留档：`/infer/rag?id=20261202-134949-82083b`（修复前）、`/infer/rag?id=20261202-141130-c16095`（修复后）
- 代码：`rag_proxy.py` 的 `recent_window` / `_chunk_in_recent` / `build_memory_block_rerank`；`test_chunking.py`
- 相关：`docs/plans/PREFILL-CONCURRENCY-PLAN-2026-10-21.md`（长上下文）、11-30 notes（rerank-only 恢复）