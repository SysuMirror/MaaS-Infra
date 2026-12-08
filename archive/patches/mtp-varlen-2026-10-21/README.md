# 自适应验证窗口（`--mtp-varlen`）源码存档

日期：2026-10-21  
状态：**已部署两条 lane**（A=8091、B=8092 均 `ssebed 0.1.38 build 5`，sha `4e5ce24d…`）  
二进制存档：`../binaries/strata-ssebed-0.1.38-b5-mtpvarlen-20261021/`  
报告（前因后果、实验数据、失败版本根因）：`~/docs/reports/DEEPINFER-VARLEN-2026-10-21.md`

## 为什么有这个存档

`SSEStraBed/` 在父仓库 `.gitignore` 里（`.gitignore:99 /SSEStraBed/`），**构建产物对应的源码不会进 git**。
build 5 是第一条上生产的自改引擎，必须留一份可直接重编的源码快照；只存二进制不够——
换一台机器、换一次 CUDA/编译器就要重编。

## 内容

| 文件 | sha256 | 说明 |
|---|---|---|
| `varlen_budget.hpp` | `56784036…c353e` | 新库：`StepCurve` / `LinearCost` / `UniformPlan` / `AcceptanceTracker` |
| `varlen_budget.cpp` | `6d5b1938…caf6b` | 实现：分桶中位数 + 插值 + 末段外推、PAVA、规划器 |
| `varlen_budget_test.cpp` | `85b36591…5ef2e` | 纯 CPU 单测（11 组，无需 GPU） |
| `step_stats.hpp` | `cd5d0ac9…72c2e` | 新：`STRATA_STEP_STATS` JSONL 写入器（chain / prefill） |
| `generate.cpp` | `a1189e81…843cc` | 改过的引擎主文件（完整副本，按文件全量存档） |
| `BUILD.json` | — | build 5 清单（同 `../binaries/…/BUILD.json`） |

二进制：44 702 760 B，sha256 `4e5ce24dac34a8dcc9c5adb34eda03c87d46ae75d7654a8794a7f3710bfbdea6`。

## `generate.cpp` 的改动点（相对 build 1）

行号对 `generate.cpp`（8091+ 行）当前版本：

| 行 | 内容 |
|---|---|
| 5589-5591 | `StepStatsWriter step_stats(std::getenv("STRATA_STEP_STATS"))`：未设环境变量时零开销 |
| 5754 | `StepTimeEstimator chain_cost(200, 20)`：滑动窗口 200 个样本、最多 20 个分桶 |
| 5756 | `AcceptanceTracker chain_acc[batch]`：逐位置接受率 EMA |
| 5763-5766 | `draft_depth` / `draft_slots` 状态：**上一轮每槽产生的草稿数** |
| 5775-5780 | 槽位集合变化（新请求进/出）时把深度重置为 1：草稿不连续 |
| 5795-5804 | `plan_uniform` 选出 `L`，然后 `L = min(L, depth + 1)` —— 核心约束 |
| 5811 / 5818 | `one_token()` / `one_group()` 路径同样把深度重置为 1 |
| 5871 | `chain_cost.add(S * L, chain_ms)`：把实测耗时喂回曲线 |
| 5942-5944 | 草稿轮结束后 `draft_depth = L` |
| 5883 | `step_stats.chain(S, S*L, L-1, accepted, chain_ms, keepv, posv)` |

## 硬约束（重编/改动前必读）

`src/core/mtp.cpp:1142-1196` 的 `draft_batch(S, L, …)` **只按本轮 L 生成草稿**，
`j >= L` 的位置被清零；`generate.cpp` 只把 `j < L` 的草稿搬进 `sl.drafts`。
所以：

- 窗口**加宽不能超过上一轮的草稿深度**，否则校验的是 0 草稿（build 3 的 p1 从 0.54 塌到 0.21）；
- **"按 L_max 多造草稿"不可行**：`mtp.cpp:1163-1177` 的追赶行会写到接受位置之后的 cell，
  把草稿链污染（build 4 的 p0 从 0.83 塌到 0.14）；
- 缩短不受限。build 5 取 `L ≤ 上轮深度 + 1`（斜坡）。

## 重编 / 自测

```bash
cd ~/SSEStraBed
# 纯 CPU 单测（不需要 GPU、不需要 finch/引擎权重）
g++ -O2 -std=c++20 -Iinclude src/spec/varlen_budget_test.cpp src/spec/varlen_budget.cpp -o /tmp/vbt && /tmp/vbt
# 全量构建（用 venv 里的 cmake/ninja；系统没装）
~/Strata/.venv/bin/cmake --build build -j 32
```

单测输出末行必须是 `varlen_budget tests: OK`。

## 回滚

把 `~/deploy/engines/profiles/ssebed/strata-{a,b}.json` 的 `exe` 指向
`~/SSEStraBed/build/strata`（build 1，sha `3d3f3c9d…`）并去掉 `--mtp-varlen`，然后
`supervisorctl -c ~/deploy/supervisord.conf restart strata-a|strata-b`。
`--mtp-varlen` 是**新增开关**，不带它时行为与 build 1 完全一致（默认零变化）。