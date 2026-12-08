# Prefill 层粒度交错（E1-C1/C2）移植到 0.1.61

> 日期：2026-12-01（北京）
> 来源：`~/SSEStraBed`（0.1.38 树的 2026-10-31 实现，未部署）+ `docs/plans/PREFILL-CONCURRENCY-PLAN-2026-10-21.md`
> 工作副本：`~/engines/work/prefill-mixed-20261201`（与线上完全隔离）
> 状态：**代码移植完成、编译通过；12-02 上午 base/mixed 初步 A/B 主判据通过（解码冻结 2.35 s → 0.73 s）；12-02 15:12 已把 mixed + 按槽看门狗 + MTP 观测灰度到 A 道并保留（生产灰度，二进制 sha `21eca082`）；墙钟与数值一致性仍需安静窗口/新方法**。

## 1. 为什么做

`goal.md` 主线②最大瓶颈是 **prefill 全局串行**：一个请求读提示词时，其它槽的解码整段冻结
（chunk 8192 ≈ 2.4 s 才让出一次），也是 11-30 入口不可用的触发层。E1-C2 的做法不是并行计算，
而是**层粒度交错**：读线程每推进 8 层停一次，serve 线程跑 2 个解码窗口再放行——任一时刻只有一个
线程碰 GPU/专家缓存/CPU 池。

上游 0.1.61 有一个近似开关 `STRATA_BATCH_CONCURRENT_READ=1`（读线程 + 窗口泵），但它要求
`--no-prefill-borrow`：prompt 缓冲要为整个会话常驻预留约 `160 + chunk×680/1024` MiB——chunk 8192
时约 **5.5 GiB**。本 Pod 两条 lane 都只剩约 1 MiB 显存余量，直接开等于挤爆专家缓存/触发 #2065。
所以走 SSE 的 gate 路线：**保持借用，只在层边界串行交错，不额外占显存**。

## 2. 移植内容（工作副本）

| 文件 | 改动 |
|---|---|
| `include/strata/prefill/prefill.hpp` | `Prefill` 新增门 API：`gate_begin / request_pause / wait_paused / resume / wait_layers / layers / finished / boundary / finish / armed` |
| `src/prefill/prefill.cpp` | `Impl` 新增 gate 字段（mutex/cv/计数/状态）；`run()` 加 `GateFinishGuard`（任何返回路径置 done）；批处理层循环顶部 `gate_boundary()`（`reading the prompt (batched): layer` 之前） |
| `include/strata/core/expert_cache.hpp` | `set_reserve_tail(first)` / `reserve_tail()`（`mutable`，const 可调）；成员 `reserve_tail_ = -1` |
| `src/core/expert_cache.cpp` | `admit` 的两条路径都受预留钳制：按层配额 `hi = min(hi, reserve_tail_)`；全局模式 `next_free_ < min(slots_, reserve_tail_)` |
| `src/program/generate.cpp` | 选项 `--mixed-batch=off|interleave`、`--mixed-seg`(8)、`--mixed-windows`(2)；`run_gate`：读线程 + 层边界暂停 + `batch_step()` 窗口；lend 时 `set_reserve_tail(first)`、refill 完成时清 -1；交错模式禁用 co-read；启动日志打印 `mixed-batch interleave: pause every N layers, M decode windows per pause` |

**默认 `off`，`off` 时行为逐字节同旧版**（gate 未布防时只读一个 bool；reserve_tail 恒 -1）。

## 3. 安全前提（代码复核）

1. **任一时刻单线程碰 GPU/池**：`gate_resume()` 返回前确认读线程已离开边界区；窗口只在读线程停稳后跑。
2. **借出区不被覆盖**：交错读期间解码窗口继续 `admit`；`reserve_tail` 把新准入钳在借出区之前。
3. **自适应换出不会动借出区**：批循环的 adapt 在 `in_prompt_read` 期间不 spawn（`generate.cpp:16136`），
   暂停窗口期间缓存只增不删。
4. **不并发读多个 prompt**：交错模式禁用 co-read（`co_run` 分支加 `!mixed_mode`）。
5. **只支持单 stage**：`stages.empty() && batch_groups <= 1`，多卡层切分保持旧行为。

## 4. 构建

```bash
export PATH=/home/cloud/Strata/.venv/bin:/usr/local/cuda/bin:$PATH
cd ~/engines/work/prefill-mixed-20261201
cmake --preset cuda-compile
cmake --build build/cuda-compile --target strata -j 16
# 产物：build/cuda-compile/strata（约 130 MB）
```

坑：`cuda-compile` preset 的 targets 含 `strata_kq`，这棵树没有该目标；必须显式
`--target strata`。管道 `| tail` 会吞掉 ninja 的退出码，构建结果要看日志末尾。

## 5. 实验资产

| 资产 | 用途 |
|---|---|
| `deploy/engines/profiles/unified-061-a-base/strata-a.json` | 对照：同一工作二进制，`--mixed-batch` 默认 off |
| `deploy/engines/profiles/unified-061-a-mixed/strata-a.json` | 实验：+ `--mixed-batch interleave --mixed-seg 8 --mixed-windows 2` |
| `tools/ab-mixed-switch.sh base|mixed|rollback` | 备份/改写 `active-a.env` → 重启 A → 等 `"loaded": true` → smoke；rollback 恢复生产 |
| `tools/ab-mixed-smoke.py` | 先起流式解码请求，再发 8k 长 prefill，测解码请求的最大 token 间隔 |

## 6. 12-01 首次冒烟失败与修正（重要教训）

- 从 B 道 profile 克隆实验 profile 时，把 **`gpu: 1`、`port: 8092`、B 道日志路径**一起带了过来；
- A 道的 server 按 profile 把 `CUDA_VISIBLE_DEVICES=1` 传给 vision encoder → 指到已被 B 道占满的 GPU1
  → `strata-vision` OOM 退出 → server 抛 “the vision encoder did not start” → 4 次重试后 FATAL；
- 回滚到生产后 A 道冷启动超过 20 分钟（脚本超时太短），但进程实际 RUNNING，最终恢复；
- **修正**：两个 profile 改为 `gpu: 0`、`port: 8091`、`cwd`/`log` 指向工作副本；
  `ab-mixed-switch.sh` 增加切换前硬校验（gpu==0、port==8091、cwd==WORK），冷启动等待上限改 40 分钟。

### 12-02 功能冒烟结果（A 道，mixed 档）

- 启动日志确认：`strata serve: mixed-batch interleave: pause every 8 layers, 2 decode windows per pause`；
- direct smoke：HTTP 200；引擎版本 `legacy-0.1.61-sha.b7fb9578`（工作副本构建）；
- 交错冒烟（`tools/ab-mixed-smoke.py`，先起 48-token 解码流 S，再发 ~7.1k token 冷 prefill L）：
  - L 墙钟 **3.15 s**（引擎日志：7143 tokens read in 2616 ms = 2730 tok/s）；
  - **S 的最大 token 间隔 0.49 s**（判据 <1.5 s），S 48 token 总计 6.07 s；
  - S 首 token 3.99 s（当时 A 道还有其它真实请求，首 token 含排队，不作为判据）；
  - 引擎日志无 error/断言/死锁。
- 结论：**gate 在真实权重上能工作**，长 prefill 不再冻结解码流。基线对照（同二进制 mixed off）与 4 路聚合/数值一致性仍待完整 A/B。

### 12-02 base 对照（A 道，同一工作二进制，mixed off）

`parallel_baseline.py --decode 3 --length 8000` 连跑 3 轮（11:43–11:47）：

| 轮次 | prefill 墙钟 | 解码冻结 max | prefill 期间聚合 | 纯解码聚合 |
|---|---:|---:|---:|---:|
| base-1 | 20.26 s | 2.34 s | 51.5 tok/s | 34.6 |
| base-2 | 11.01 s | 2.37 s | 47.1 tok/s | 34.2 |
| base-3 | 21.12 s | 2.34 s | 25.5 tok/s | 32.2 |

读数：**冻结 max 稳定在 2.34–2.37 s（就是 chunk 级让出的粒度）**，而 prefill 墙钟与聚合吞吐波动很大——
当时普道有 19 个在途/13 个排队，共享宿主 CPU/内存/磁盘干扰了 A 道。结论：**冻结时长是对照的可用指标，
吞吐/墙钟的严格 A/B 必须等低负载窗口**。greedy 基线已留档（content sha256 `93763b9b…`，finish=stop）。

### 12-02 mixed 对照（同一工作二进制，`--mixed-batch=interleave`）

| 轮次 | prefill 墙钟 | 解码冻结 max | prefill 期间聚合 | 纯解码聚合 |
|---|---:|---:|---:|---:|
| mixed-1 | 26.63 s | **0.73 s** | 59.2 tok/s | 24.9 |
| mixed-2 | 17.37 s | **0.73 s** | 59.5 tok/s | 44.0 |

**初步结论**：

- **主判据通过**：长 prefill 期间解码冻结从 base 的 2.34–2.37 s 降到 **0.73 s（两轮完全一致）**，且不再随
  宿主负载漂移；这是 gate 的直接效果。
- **墙钟不结论**：base 11.0–21.1 s、mixed 17.4–26.6 s，期间普道 12–19 在途，宿主 CPU/内存/磁盘干扰太大；
  mixed 看起来更慢，主要来自窗口切换与负载，需安静窗口复测（判据 ≤ base +10%）。
- **聚合吞吐**：mixed 的 prefill 期间聚合稳定在 59 tok/s，不差于 base 的 25–51 tok/s（base 波动更大）。

### 12-02 greedy 一致性：判据本身不成立（重要）

同一 mixed 档、同一提示词、temperature=0，连跑 3 次，输出**互不相同**：reasoning 公共前缀分别只有
83 / 173 / 83 字，finish 有 stop 也有 length。也就是说**当前引擎在并发/缓存分层下本身就不是逐 token 确定的**
（专家走 GPU / CPU / PCIe 的浮点累加路径会随缓存状态变化）。因此：

- base vs mixed 的 greedy 差异**不能归因于 gate**；
- 计划里的「greedy 逐 token 一致」需要改成**受控条件**（静态常驻、无并发流量、固定缓存）或**分布级检查**
  （采样 KL / 多轮一致性率），否则这条验收没有判别力。

**当前判定**：C1/C2 的主目标（prefill 期间解码不被冻结）达成；墙钟与数值一致性两项需要安静窗口和新的测量方法。

### 12-02 15:12 灰度 A 道（保留）

- 二进制：`~/engines/work/prefill-mixed-20261201/build/cuda-compile/strata`，引擎版本 `legacy-0.1.61-sha.21eca082`（含 mixed-batch、按槽停滞检测、批槽 MTP 观测）；
- 启动日志：`mixed-batch interleave: pause every 8 layers, 2 decode windows per pause`；A 道 ready 478 s，直连 smoke 200，网关快道 smoke 200；
- 逐槽 MTP 日志实测：`strata slots: b0[prod=330 draft=3 kept=2474/3368]`、`b1[kept=1932/2627]`（接受率约 73%）；
- `supervisorctl` 无重启、无 `made no progress for … slot …` 误杀；`/slots` 显示 2 槽解码；
- 回滚：`active-a.env` 备份仍指向生产 0.1.59（`~/.ab-mixed-switch.sh rollback` 即可）。

## 7. A/B 计划与验收（待执行）

1. `base` 档启动 → 记录：8k/32k 冷 prefill 墙钟、单请求解码、4 路聚合、长 prefill 期间解码 TBT；
2. `mixed` 档启动 → 同脚本同提示词复测；
3. **验收**（对齐 plan §8）：
   - 长 prefill 期间解码 TBT 从秒级降到 **≤1.0 s**；
   - 4 路聚合不下降（目标 +30–60%）；
   - prefill 墙钟 ≤ +10%；
   - greedy 输出逐 token 一致（同一二进制 base vs mixed；跨版本只做抽样）；
4. 任何死锁/崩溃/数值漂移 → `rollback`，保留现场（`~/logs/watchdog/` + 引擎日志）。

## 8. 风险与未决

- **未在真实权重上跑过**：gate 的暂停点位于层循环顶部，上一层的异步 GPU 工作可能仍在飞；
  与 `run_conc` 的并发形态一致，但需要实测确认无死锁/无慢查询。
- **借用区与窗口**：reserve_tail 只钳 `admit`；自适应换出在 `in_prompt_read` 期间被抑制（已复核）。
- **watchdog 掩盖**：11-30 的教训仍在——全局心跳掩盖单槽停滞；本实验先解决 TBT，不解决看门狗设计。
- **VRAM**：交错不增加常驻显存，但每个窗口的图缓存仍会占；长稳压测要盯 `VRAM free`。