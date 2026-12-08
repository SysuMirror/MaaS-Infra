# 引擎侧按槽停滞检测（修复 11-30 的“全局心跳掩盖”）

> 日期：2026-12-02（北京）
> 工作副本：`~/engines/work/prefill-mixed-20261201`（0.1.61 + 12-01/12-02 补丁）
> 状态：**已随 mixed 灰度到 A 道（2026-12-02 15:12，二进制 sha `21eca082`）**；`strata slots:` 逐槽行已在生产日志出现，无按槽误杀；B 道尚未部署。

## 1. 为什么

11-30 事故里，引擎自带的停滞看门狗**一次都没有触发**：它的心跳是**全局计数器**（`Progress::beats`），
只要别的批槽还在正常解码，整组心跳就一直在涨，卡在 prefill 的那个槽永远不会被看见。结果两条 lane
分别停了 41,987 s / 41,557 s，直到人工发现。

本次把“按请求/按槽的进度”作为独立信号加进 `Progress`，看门狗同时检查它——**不再依赖全局心跳**。

## 2. 改了什么

| 文件 | 改动 |
|---|---|
| `include/strata/core/progress.hpp` | `Progress` 新增：`prompt_beats/prompt_ms/prompt_busy`（提示词读进度）与 64 个槽的 `slot_beats/slot_ms/slot_produced/slot_state`（0 空闲 / 1 已准入或读提示词 / 2 解码中）；新增 `progress_prompt_begin/end/advance`、`progress_slot()` |
| `src/prefill/prefill.cpp` | `Prefill::run` 进入时置 `prompt_busy`，结束守卫清掉；标准批处理层循环与 layer-major 层循环每层 `progress_prompt_advance()` |
| `src/program/generate.cpp` | 新增 `note_slots()`：每个批窗口结束把每槽 `active/produced` 交给 `progress_slot()`（produced 不涨就不更新 `slot_ms`——这就是“卡住”的定义）；看门狗线程每秒独立检查：**解码槽 60 s 无新 token** 或 **提示词读 600 s 无新层** → 立即 `stall_report` 并 `abort`，由 server 自动拉起 |

关键点：

- 解码槽的判据用 `BSlot::produced`（真实生成数），与全局 beats 无关；
- 读提示词的槽（produced=0）不参与“解码槽”判据，改用 `prompt_ms`（每层推进一次，600 s 是磁盘 IO 的上限，与原有 `STRATA_WATCHDOG_IO_S` 一致）；
- 看门狗原有的全局检查保留，两者互补。

## 3. 验证

- `tests/progress_slot_test.cpp`（新增，纯头文件）：prompt begin/advance/end、槽状态 1→2、produced 不涨时
  `slot_ms` 不更新、槽释放归零、越界槽不写——**OK**；
- `cmake --build build/cuda-compile --target strata` 编译通过（二进制在
  `build/cuda-compile/strata`）。

## 4. 未部署与风险

- 需要在 lane 重启窗口把工作二进制换上才能生效；当前生产 A=0.1.59.1、B=0.1.61，都还没有这个补丁。
- 潜在误报：
  - 被 BSTOP 停止、等 BDONE 的槽若超过 60 s 未结束，会被判停滞——属于异常，接受；
  - Metal 后端的 `Prefill::run` 也会置 `prompt_busy`，但本补丁只在 CUDA 的层循环里推进；跨平台构建需要
    在 Metal 的 chunk 回调里补 `progress_prompt_advance()`（本 Pod 不构建 Metal，先记下）；
- 阈值可用环境变量调：`WATCHDOG_S`（全局/槽，默认 60）、`WATCHDOG_IO_S`（提示词，默认 600）。

## 5. 附带：批槽 MTP/链状态日志（同日）

goal.md 的另一个盲区是「批槽 MTP 链是否启用、每槽草稿/接受」。本次一并补上：

- `BSlot` 新增 `mtp_checked / mtp_kept`，在两条链窗判定路径（单窗前缀提交、`pmtp_verdict`）按槽累计；
- `note_slots()` 每 5 秒打印一行：`strata slots: b0[prod=N draft=K kept=J/M] b1[...]`；
  `draft>1` 表示该槽在走多候选链，`kept/M` 是该槽累计接受/提议；
- 编译通过（`build/cuda-compile/strata`），未部署；上线后可直接从引擎日志看每槽链状态与接受率。

**进一步：把逐槽 MTP 变成 API（同日）**

- 引擎每 5 秒在 **stdout** 打机器可读行：`INFO slots b=0 prod=… draft=… kept=… checked=…`；
- serve 的 stdout pump 拦截并解析进 `slot_mtp`（不进请求 FIFO），`slots_status()` 在槽忙时把这些字段
  合并进 `/slots` 与 `/v1/status.concurrency.slots`：`mtp_draft / mtp_kept / mtp_checked / mtp_rate`；
- `parse_slot_info()` 有单测（合法/非法/越界），`test_slots` 5/5；
- **已生效（12-02 15:53，A 道 sha `4c84f84d`）**：生成中 `/slots` 实测
  `b0 mtp_kept=8909/mtp_checked=11986/mtp_rate=0.743`、`b1 8169/10848/0.753`，与引擎日志
  `strata slots: b0[prod=169 draft=0 kept=8909/11986] …` 一致；空闲槽不合并旧值。

## 6. 部署时发现并修正的集成 bug（12-02 下午）

第一次把新二进制灰度到 A 道后发现：引擎日志里**没有** `strata slots:` 行，而且按槽看门狗拿不到逐槽进度。
原因：`note_slots()` 被插在了流水线路径的一个 `return true` 之前，而正常批窗口走的是 `batch_step`
自己的返回点（`generate.cpp` 的另一处 `return true`），根本不会调用它。

修正：把 `note_slots()` 放到 `batch_step` 真正的返回前（每个窗口一次）；流水线路径的调用保留。
重编后二进制 sha 前缀 `21eca082…`，再次灰度 A 道；验证点：

- 引擎日志出现 `strata slots: bN[prod=… draft=… kept=…/…]`；
- `/v1/status` 的 `concurrency.ctl_holder`/`slots` 与日志一致；
- 无 `made no progress for … slot …` 误杀，`supervisorctl` 无重启。

## 7. 下一步

- 与 12-01 的 mixed-batch 补丁同窗口上线到 A 道，做一次“人为卡槽”注入验证（暂停 prefill 线程/注入 sleep），
  确认 60 s 内自停并留下 `stall report`；
- 若验证通过，再随 B 道升级推广。