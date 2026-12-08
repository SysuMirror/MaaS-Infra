你是接手「SSE-Strata 推理引擎通用化 + 自适应放置」的工程师。这个项目在一台对外在线的 GPU 容器上跑着一个 1M 上下文的大模型服务，你的任务分两段：**先把"自动最优放置"这件事用离线实验验证清楚（半天～一天），再写一个只读的模型勘察脚本（G0）**。两段都**不碰 GPU、不碰服务**。

## 0. 先读（约 30 分钟，按顺序）

1. `~/.agent/goal.md`（项目使命与当前阶段）
2. `~/docs/项目背景与问题总览.md`（架构、名词、硬约束、可观测性盲区）
3. `~/docs/plans/GENERIC-ENGINE-AND-AUTO-PLACEMENT-PLAN-2026-10-21.md`（本次任务的总方案，尤其 §0、§1.2、§4、§5、§6）
4. `~/docs/reports/CURRENT-VERSION-2026-10-21.md`（线上现状：两条 lane、二进制、参数、实测）
5. `~/book/06-引擎启动与内存计划.md` 与 `~/book/07-专家三级存储与命中率.md`（槽位公式、三级存储、命中率实测）

## 1. 红线（违反任何一条都算任务失败）

- **服务对外在线。任何重启、改引擎配置、换二进制的操作，必须先得到用户明确同意。** 你的两段任务都不需要这些。
- **只允许碰 lane A（快道 :8091）**；lane B（普道 :8092）和公网流量一律不动。压测只打 8091。
- 不要读、打印、复制、提交 `~/deploy/engines/profiles/*/*.json` 或 `~/Strata/strata-iq3_xxs-*.json` 里的 `api_key`。
- 不要改 `~/deploy/supervisord.conf`，不要改集群 manifest。
- 所有"今天/本周/落款"用北京时间：`TZ=Asia/Shanghai date`。
- 改文件必须自己动手，**不要派 subagent 去改文件**；只读检索可以用 subagent，最多 2 个并发。
- 动手前先 `ls`/`realpath` 核实路径，不要把"没读过"当成"不存在"。
- 不要执行任何写 `/shared` 的操作（只读盘）。

## 2. 已核实的三条事实（别重新推导，直接用）

1. 引擎只认 `qwen4exp`：`gguf_reader.hpp:610`；只从 GGUF 读 `expert_count`/`expert_used_count` 两个几何量（`generate.cpp:2087-2115`）。
2. 现有放置是**数槽**：`slots = (free − reserve − mtp_bind) / max_blob`，再按离线 profile 截断（`generate.cpp:3196-3218`）。有 profile 时 `open_sized()` 会按每个 `(layer, expert)` 的真实 blob 大小开槽，同显存约多装 30%（`generate.cpp:3290-3306`）。
3. 规划器 `strata-plan`（`src/plan/plan_main.cpp`）存在但**主引擎从不调用**，几何写死 Qwen。本任务不是去用它，而是先验证"换一个目标函数能多赚多少"。

## 3. 任务 A（优先）：离线复算放置，回答"G2 求解器值不值得做"

**目标**：在同一个显存预算下，比较几种"选哪些专家常驻、每个槽开多大"的策略，量化收益。全程纯离线，不启动引擎。

### 3.1 输入（已核实存在）

- 专家布局：`/home/cloud/Strata-data/packs/iq3_xxs/native_experts.txt`
  - 头行：`# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard] ... total 42912972800`
  - 每行一个 `(layer, expert)`，共 24,576 行；`blob_bytes` 即该专家真实权重块大小（实测范围 1,305,600 – 2,329,600 B）。
  - 必须先做完整性校验：行数 == 48×512，`sum(blob_bytes) == 42,912,972,800`，每层 512 行。
- 热度排序：`/home/cloud/Strata/data/expert-profile.bin`（196,632 B）
  - 格式：magic `STRP`，随后 `<5I` = (version, n_layer, n_expert, slots, n) = (1, 48, 512, n, n)，偏移 24 开始是 n 个 `<HH` 的 `(layer, expert)`，**按优先级从高到低排列**；之后是 48×512 个 int32 的表（值 = 名次，-1 表示未排名）。
  - 注意：它是**名次**，不是概率。需要概率时用 `p ∝ rank^-α`，并做 α ∈ {0.5, 1.0, 1.5} 的敏感性分析，在报告里明说这是代理量。
- 参考实现：`/home/cloud/Strata/tools/make_profile.py`（`read_profile` / `write_profile`，可直接复用解析逻辑）。

### 3.2 要比较的策略

设预算 `B` = 可用于专家槽的显存字节（GiB 表示，说明是 1024^3）。扫 `B ∈ {6, 8, 10, 12}` GiB。

- **S0 引擎无 profile 的退化基线**：`K = floor(B / max_blob)`，取 profile 前 K 个。
- **S1 引擎有 profile 的真实基线（重要）**：按 profile 顺序走，每个按**真实 blob 大小**开槽，装到装不下为止（对应 `open_sized()`）。
- **S2 收益/字节贪心**：`score(l,e) = p(l,e) / blob_bytes`，全局贪心装入。
- **S3 S2 + 每层下限**：先给每层保底 `q ∈ {1, 8, 64}` 个槽，再按 S2 填满。

> 关键：**S1 才是线上现状**，S2/S3 相对 S1 的增量才是 G2 的真实价值。S0 只用于解释历史命中率 2.97% 那类现象。

### 3.3 指标（每个策略 × 每个预算都要报）

- 常驻专家数、常驻字节、实际占用（= Σ 真实大小）；
- 每层常驻数量的 min / 中位数 / max（看是否"前几层吃满、后面饿死"）；
- 预测覆盖率 `C = Σ_选中 p / Σ_全部 p`（分 α 报）；
- 未命中工作量代理 `W = Σ_未选中 p · c_cpu(size)`，其中 `c_cpu ∝ 计算量`，先用 `size` 或 `rows × size` 的简单代理，写清假设；
- S2/S3 相对 S1 的 `C` 提升（百分点）与 `W` 下降（百分比）。

### 3.4 交付物

1. `/home/cloud/tools/placement_replay.py`：纯标准库 python3，参数化（`--budget-gib`、`--alpha`、`--floor`），确定性输出；开头注释写清输入格式与假设。
2. `/home/cloud/docs/reports/PLACEMENT-OFFLINE-2026-10-21.md`：方法、校验结果、四张表（按策略/预算）、敏感性、结论。
3. 结论必须明确回答：**G2 求解器是否值得做？** 判据建议：
   - 若 S2/S3 相对 S1 的预测覆盖率提升 ≥ 3pp，或 `W` 下降 ≥ 10% → 值得，并给出建议的每层下限 `q`；
   - 若差异 < 1pp → 不值得单独做求解器，改为"默认打开每层配额"这一条现成开关的收益评估（仍要给出数字）。
4. 附带产出：把 S2 在某个推荐预算下的选中集合，写成 `STRP` 格式 profile（复用 `make_profile.py` 的 `write_profile`），放到 `~/docs/reports/placement-s2-B10.bin`，**仅作证据，不要部署**。

## 4. 任务 B：G0 模型勘察脚本（只读）

**目标**：任意 GGUF → 一份"能不能被通用引擎描述"的报告。

- 位置：`/home/cloud/strata-next/tools/model_inspect.py`（新建目录；不要放进 `~/Strata` 或 `~/SSEStraBed`，避免和生产构建混在一起）。
- 纯 python3 标准库解析 GGUF v3（magic、版本、metadata KV、tensor info）；支持多分片（同一模型的 `-00001-of-00002` / `-00002-of-00002` 合并张量表）。
- 输出 JSON + 人读摘要，字段至少包括：
  - `arch`、`n_layers`、`n_embd`、`n_head`、`n_head_kv`、`rope`（含 `dimension_sections`）、`n_ff`、`expert_count`、`expert_used_count`、`expert_ff`、`n_shared_expert`；
  - **每层类型**：dense / moe / 其它（按张量存在性推断，不按 `layer % 4`）；
  - **张量角色映射**：用候选名表匹配 attn.q/k/v/o、ffn.router、ffn.{gate,up,down}_exps、共享专家、embed、output、norm；列出未匹配张量；
  - **量化直方图**（按 `ggml_type` 统计张量与字节数）；
  - **体量拆分**：dense 字节 / 专家字节 / 其它；
  - **阻断项清单**：检测到 PLE、MTP、视觉、SSM/GDN 等非通用组件时单列，标明"需要 legacy adapter"。
- 验证：对
  `/home/cloud/Strata-data/models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` 与 `-00002-of-00002.gguf`
  跑一遍，要求：**未知张量 0 个**（现模型是 oracle）；再对 `mmproj-Qwen3.8-Flash-Next-BF16.gguf`、`~/Strata-data/mtp/mtp-q2_0.gguf` 跑，确认能识别为 sidecar 并给出阻断项。
- 交付：脚本 + `/home/cloud/docs/reports/GENERIC-INSPECT-2026-10-21.md`（一页：字段表、三个 GGUF 的结果摘要、发现的不一致）。

## 5. 明确不要做

- 不要启动 / 重启 / 切 lane / 压测任何引擎；
- 不要改 `~/SSEStraBed`、`~/Strata` 里的任何源码或配置；
- 不要开始 G1（ModelSpec 代码）、G2（求解器实现）、G3；
- 不要为了"跑通"去安装新包（纯标准库足够；确实需要时报给用户）；
- 不要在报告里写密钥、内网 token、完整命令行凭据。

## 6. 汇报格式

完成后用一条消息汇报，包含：

1. 五个要点以内的结论（含关键数字：S1 vs S2/S3 的覆盖率与 `W` 变化）；
2. G2 的 go / no-go 与理由；
3. 交付文件路径（脚本、报告、profile 证据文件）；
4. 你发现的、与本任务假设不符的事实（如果有，优先说）。

## 7. 收尾动作（按项目规矩）

- `~/bin/note --agent "一句话总结（含关键路径与结果）"`（北京时间已内置换算）；
- 把"问题 + 结论 + 出处"追加到 `~/docs/notes/agent-qa.md`；
- 两份报告与脚本备份到 MinIO：桶 `qwen-3.8-flash`，前缀 `docs/reports/2026-10-21/` 与 `tools/2026-10-21/`；凭证 `set -a; . ~/.minio.env; set +a`，用**系统 python3**（`Strata/.venv` 里没有 minio）；**上传前先 list 前缀，不覆盖已有对象**，日志写 `~/logs/`；
- 如果任务 A 得出的是长期有效的结论（例如"G2 不值得做"），写一条 memory 到 `~/.claude/projects/-home-cloud/memory/` 并在 `MEMORY.md` 加一行索引。

## 8. 停止条件

任务 A + B 交付、报告写完、备份完成即停止。**不要顺手开始 G1/G2**——下一阶段是否启动，由用户根据任务 A 的数字决定。如果任务 A 中途发现输入文件与本文描述不一致（行数、总字节、profile 长度），先停下来报告，不要自行"修正"数据。