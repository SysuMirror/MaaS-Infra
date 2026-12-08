你是接手「SSE-Strata 引擎层优先（layer-major）并行改造」的工程师。目标不是"把 prefill 塞进 decode 窗口"这种小修，而是把执行方式改成：

> 第 0 层：请求 1…N 的第 0 层一起算；第 1 层：请求 1…N 的第 1 层一起算；……
> 一层权重只上岗一次，同一层的专家取用做并集、所有请求共用。

这个方向是对的，但**深度 N 不能拍脑袋**：N 越大，每层专家并集越大、缓存命中率越低，可能反而更慢（详见方案文档 §3.2 的表）。你的任务是把这条路的**前提条件**做出来、把 S 扫描曲线测出来，用数据决定 N。

本任务**允许修改引擎源码、构建新二进制、在 lane A 上做实验**；**不允许未经用户明确同意重启/切换任何线上进程**。

## 0. 先读（1 小时）

1. `~/.agent/goal.md`
2. `~/docs/plans/引擎为什么慢-与改进方案-2026-10-21.md`（**必读 §3 与 §4**：层优先的设计、带宽墙、四件根本改动）
3. `~/docs/plans/PREFILL-CONCURRENCY-PLAN-2026-10-21.md`
4. `~/docs/plans/ENGINE-OPTIMIZATION-PLAN-M0-M4-2026-10-21.md`（M4 行预算就是本任务第 1 件）
5. `~/book/20-解码窗口的解剖.md`
6. `~/SSEStraBed/include/strata/sched/sched.hpp`（已有调度骨架，**未接线**）

## 1. 红线

- **重启/切 lane/换二进制必须先经用户明确同意。** 工作方式：改代码 → 构建 → CPU 测试 → 报告 → 等批准 → 才 `dev run --lane a`。
- **只碰 lane A（:8091）**；lane B（:8092）与公网一律不动；压测只打 8091。
- `switch_engine.py dev run/rollback` 的 `--lane` **默认是 b**，必须显式 `--lane a`。
- 不读/不打印/不提交任何 `api_key`；密钥不进代码/git/文档/日志。
- 不改 `~/deploy/supervisord.conf`、集群 manifest；不写 `/shared`。
- 改文件自己动手；只读检索可用 subagent，最多 2 个并发。
- 北京时间：`TZ=Asia/Shanghai date`。

## 2. 现状（已核实）

- 解码窗口**已经是层优先的缩小版**：一个窗口里 S 个槽一起过全部 48 层，每层一次门铃（`src/core/verify.cpp:1755` 起），CPU 池处理该层所有行。
- **但 S 被三类硬常量卡在 8**：
  - `kVerifyMaxT = 8`（`include/strata/kernels/verify_kernels.hpp:28`），`--batch` 也在 `generate.cpp:2961` 被它卡住；
  - CUDA 分组专家 `GMAX = 8`（`src/kernels/cuda/s2_expert_grouped.cu:1360`）：同一专家超过 8 行会**静默截断丢行**；
  - CPU 专家 `MAXT = 8`（`include/strata/kernels/cpu/expert.hpp:169`）：每 token 一份 `ff[MAXT][FF]`，大了放不下。
  - verify 图按 T 预实例化（`include/strata/core/verify.hpp:305,337`）。
- prefill 是独立路径（`src/prefill/prefill.cpp`），逐层 `cudaStreamSynchronize`（`:405,1052`），与解码是**粗粒度分时**（`generate.cpp:6767-6800` 的 prefill-yield，`refill/lend` 一次约 300 ms PCIe）。
- 调度骨架：`include/strata/sched/sched.hpp` 有 `Sequence / WorkItem / Window / Policy` 与 `mixed` 开关，**但全仓库没有任何 `sched::Policy` 的使用，也没有 `src/sched/` 实现和 `tests/sched/`**。
- 专家缓存：生产 4 路时命中率 88.6%；VRAM 装 17%–26% 的专家。

## 3. 目标设计（按依赖顺序）

### 3.1 层优先全局窗口

- 一个层窗口 = 该层所有活跃序列的行（decode + prefill）；
- 一次 router → 一次专家并集规划 → 一次取用/计算 → 一次门铃；
- prefill 行与 decode 行同构：都是行，只是 prefill 只回写 hidden、不出 token；
- 窗口深度 S 运行时可配，并由调度器按"延迟下限 + 命中率"决定。

### 3.2 调度器解耦

- 实现 `src/sched/`（`Policy` 的纯逻辑），接进 `generate.cpp`；
- `generate.cpp` 只做 I/O 适配与执行器调用；
- 单测放 `tests/sched/`，无 GPU 可跑；
- 行为开关：`STRATA_LAYER_SCHED=1` 开新路径，默认关。

## 4. 里程碑与门禁

### P0 测量与建模（1–2 天，不改代码）

1. 用 `native_experts.txt`（真实 blob 1.3–2.3 MB）与 `expert-profile.bin` 离线算：
   给定 S=4/8/16/32/48，每层并集、预估命中率、每步字节、每步时间、聚合/每请求吞吐。
   产出 `~/docs/reports/LAYER-SCHED-MODEL-2026-10-21.md`。**这是你后面所有实验的预测基线。**
2. 在 lane A 现有 b5 上（不改代码）测当前 S=2/4/8 的：每请求 tok/s、聚合、TTFT、命中率、每层 CPU/PCIe/等待分项。
3. 报告里明确写出"预测的最优 S 区间"。

### P1 解锁行预算（最底层，3–6 天）

- 把 `kVerifyMaxT` 从"编译期 8"改成"运行时可配的上限"（例如最大 32/64），verify 图按需实例化；
- CUDA 分组：同一专家超过每组上限时**拆成多组**而不是截断（改 `grp_start` 的生成逻辑，`GMAX` 作为每组容量保留）；
- CPU 专家：去掉 `MAXT` 的栈上 `ff[MAXT][FF]` 依赖，改为按块处理（每块 ≤8 token），保证结果逐位一致；
- `--batch` 上限跟着放开。
- 门禁：
  - 现有回归测试全过；
  - S=4/8 时输出与旧实现**逐 token 一致**（20 条 prompt，贪心）；
  - S=8 的 TTFT/ITL 与基线差 ≤2%；
  - **S=16 能跑通且不丢行**（这是解锁的证明：用一个"同一专家被 16 行选中"的构造用例验证）。

### P2 层优先窗口 + 调度器接线（5–8 天，flag 默认关）

- 实现 `Policy`，接入主循环；`STRATA_LAYER_SCHED=1` 时：所有活跃序列按层推进、prefill 以行进窗；
- prefill 去掉独立 `Prefill::read` 的整段遍历，改为逐层推进（可先保留旧的作为 fallback）；
- 门禁：
  - 贪心输出与基线逐 token 一致（decode 严格；prefill logits ≤1e-5）；
  - flag 关闭时行为与 P1 一致；
  - 30 分钟浸泡无错误、显存不涨、无门铃超时。

### P3 S 扫描与结论（3–5 天）

- 在 lane A 上扫 S=4/8/16/32（P2 的构造负载：N 条持续对话 + 1 条长 prompt）：
  - 每请求 tok/s、聚合 tok/s、TTFT、卡顿 p95、**实测命中率**；
  - 与 P0 模型预测对比，解释偏差。
- 产出 `~/docs/reports/LAYER-SCHED-RESULT-2026-10-21.md`，必须给出：
  1. 最优 S 区间与理由；
  2. "48 路是否可行"的明确结论（可行/不可行/需要什么前提）；
  3. 与基线的收益对比表；
  4. 失败点与回退方式。
- **不要为了得到好看的数字而换负载或改口径。**

### P4（不在本次范围）

专家计算 GPU/CPU 分流、门铃流水、放置求解、通用化。P3 报告写完即停。

## 5. 工作方式

- 源码副本：`rsync -a --exclude build --exclude build-tests --exclude logs ~/SSEStraBed/ ~/SSEStraBed-parallel/`，在副本里改、构建。
- 命令：
  - `python3 ~/SSEStraBed/deploy/switch_engine.py dev build`
  - `python3 ~/SSEStraBed/deploy/switch_engine.py dev test`
  - 切 lane **必须先问用户**：`... dev run --lane a ...`
  - 回滚：`... dev rollback --lane a`
- 新行为一律环境变量/参数后面，默认关；小步提交、可回滚；构建号遵守 `BUILD.json` 约定。

## 6. 明确不要做

- 不要动 lane B、公网、supervisord。
- 不要直接在 S=48 上硬跑；先解锁、先建模、先扫 S。
- 不要用"截断行"换吞吐（GMAX 的静默丢行是 bug 级行为）。
- 不要顺手改量化/几何/采样默认值。
- 不要为了过门禁改测量脚本。
- 不要开始通用化 G1/G2。

## 7. 汇报与收尾

每个里程碑一条消息：做了什么、数字、与门禁差距、下一步需要用户批准什么。

结束后：`~/bin/note --agent "..."`；结论进 `~/docs/notes/agent-qa.md`；报告与补丁备份 MinIO（桶 `qwen-3.8-flash`，先 list 不覆盖，系统 python3，日志 `~/logs/`）；失败路线写进 memory 的"已否决方案"。

## 8. 停止条件

- P0 模型/基线没出来，不要动代码。
- P1 的"16 行不丢行"用例不过，不要进 P2。
- P2 正确性门禁不过，不要测性能、不要提切换。
- 任何重启/切 lane，停下来等用户明确同意。
- 如果 P3 证明最优 S 就是 4–8，**如实写**——这也是有效结论，说明下一步该做命中率/GPU 专家分流，而不是继续加深批。