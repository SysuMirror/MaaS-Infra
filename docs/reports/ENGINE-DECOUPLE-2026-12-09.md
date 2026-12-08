# 引擎分支合并 + 服务层入库 + 模块解耦 —— 完成报告（2026-12-09）

> 任务：合并分支保留全部功能 → 提交服务层已部署改动 → 行为不变的模块解耦 → `ninja strata` 绿。
> **全程未上线、未重启、未改运行中 profile。** 北京时间 2026-12-09 01:12 完成。

---

## 1. 分支合并（引擎仓库 `~/engines/work/qwen4-bf16-20261204`）

**校验全过**：
- 线性链 `merge-base --is-ancestor`：master ⊂ feat/qwen4-bf16 ⊂ feat/sharedkv-radix ⊂ feat/layer-split-concurrent-admit，4/4 ✓
- `master..feat/layer-split-concurrent-admit` = **20 提交** ✓
- **b694d61（paged 生产 5 修）是 tip 祖先** ✓；`OnDevice`/`kv_copy` 代码在
  `src/program/generate.cpp`、`src/core/conversation_snapshot.cpp:440` 可见 ✓
- prefix-share S1/S2 = 6625067 / e393e3b（opt-in `STRATA_PREFIX_SHARE`，未接线）✓

**收敛**：四个本地分支全部 ff 到 `e393e3b`（`git branch -f`，HEAD 不动），单一完整基线。

**upstream/main (209be8e) 审查决定：不 cherry-pick。** 它是**无父提交的上游全量快照**
（root commit，10343 文件 / +117 万行，Niko1221 上游 Control 0.1.75.2 合并树），以不相关历史
graft 进来作参考，不是 fork  lineage 提交；cherry-pick 等于用上游整树覆盖 fork，违背行为不变。
fork 自身 21 提交（b44d674+20）全在 tip，无遗漏。保留 `upstream/main` 引用作上游跟踪。

## 2. 服务层提交（`/home/cloud`，master，8 个提交）

| 提交 | 内容 |
|---|---|
| b21bbc0f | gitignore 补全（修复末行拼接损坏；排除缓存/GB级数据/引擎副本）+ 根文档/agent skills |
| 6af00c76 | rag-proxy：infer_store/doc_extract/mcp_client + 4 个新测试 |
| 4ab0b539 | serve 后端：server/frontend/telemetry/dsml + fixtures + 4 个测试 + tokenizer/setup |
| 16119a79 | 前端：webapp 源码（AgentPanel/工作区/训练页等）+ web/ 发布产物 139 文件 |
| 84865514 | tools/deploy：**health-watchdog.py（生产在用，原未跟踪）**、探针/压测/lane 脚本/bench |
| 46a570ed | docs：plans/reports/周报/book 279 文件（**hy4-deploy-brief.md 内联 API key 已打码**） |
| 0abf1342 | face-service 代码、hy4/tokenizer、archive/patches（**9 份配置快照 api_key 已打码**） |
| （末笔） | gitignore 引擎解耦备份目录 |

- 每批提交前跑密钥扫描（sk-/ghp_/AKIA/Bearer/敏感赋值模式），命中逐一人工核实：
  2 处误报（环境变量名引用），**10 处真实内联 key 全部打码后才入库**。
- 内嵌独立 git 仓库（llm-lab/llm-study-lab/minillm-course）不作 gitlink：llm-lab 自身 44 项改动
  已在**其本仓库**提交（含未跟踪的 scripts/tests/tools 源码；发现 `llmlab/` 是 274M venv，已忽略）；
  llm-study-lab 本就干净；minillm-course 仅 .pyc 缓存变化，无源码损失。
- 大数据/缓存（models 135G、distill 34G、engines 9G、.codex 546M 等）全部 gitignore，不进库。
- **遗留提示**：`rag-proxy/.session-secret`（48B）在历史提交 c6e6722f 中已被跟踪——本次未新增、
  未改动，建议后续单独评估 untrack。
- 服务仓库最终 `git status` = **0 项**。

**profiles 备份（含 key，不进 git）**：`~/archive/profiles-backup-20261209/`
（profiles 全量 + active-a/b.env，436K，`diff -rq` 校验一致 ✓，已 gitignore）。

## 3. 模块解耦（3 个内聚边界，每步编译绿再下一步）

| 提交 | 边界 | 内容 |
|---|---|---|
| 76bf38b | **paged host 池单元** | `src/core/kv_host_pool.cpp`(328行) + `include/strata/core/kv_host_pool.hpp`(78行)：HostBlockPool/g_host_pool/chunk commit-release/host_pool_init/kv_paged_enabled + **ensure/free（含 paged 5 修的 owning-device 阻塞 H2D/D2H）** + prefix-share S2（per-stage 索引 + borrow/register/release）。layer.cpp 2263→1935 行，保留 gather/scatter/dump 与 SharedKV byte-delta；6 处 `g_host_pool.`→`kv_host_pool().` 机械替换 |
| d5c154f | **serve checkpoint 层** | `src/program/conv_checkpoint.cpp`(52行) + `include/strata/program/conv_checkpoint.hpp`：fnv1a/conv_state_sizes/checkpoint_save/failure_is_survivable/restore + CheckpointPool(STRATA_CKPT_POOL) + ParkPoolsBudget。generate.cpp 原位换 using 声明（可见性范围不变） |
| c80a5de | **checkpoint 线程池** | StageThreads(STRATA_CKPT_THREADS) 72 行逐字并入 conv_checkpoint.hpp。generate.cpp 24122→23935 行 |

**搬运保真验证**：每步用脚本比对 git diff 删除行 ⊆ 新单元文本——2a 335 行仅 7 行差异
（6 行访问器替换 + 1 行冗余 fwd 声明）；2b 132 行仅 fnv1a 默认参数从定义移到声明；2c 72 行零差异。
**无大爆炸重写、无语义改动。**

**明确不动的部分（及理由）**：batch admit/prefill 调度在 generate.cpp 是**深嵌套 lambda**
（`run`/`run_conc`/`co_run`，捕获 bs/bslot_ss/sp/o/stages 等大量局部状态），抽走必须把捕获改显式
参数 = 语义重写，违背「只搬代码」约束；且 `strata::prefill::Prefill` 本就是独立模块
（src/prefill/，libstrata_prefill.a），读入口已是显式 `(tokens, n, pos0)`。故 admit 编排原位保留。

### §7 接口契约逐项核验（解耦后锚点）

| # | 契约 | 锚点（解耦后仍在） |
|---|---|---|
| 1 | admit 处拿每 slot 每 stage QsaState | `generate.cpp:7440` `bslot_ss[k][slot]->qsa_states[...]` ✓ |
| 2 | 新 prompt 读入口 tokens+n+可设 q0 | `generate.cpp:19250` `sp.run(ids.data()+q, r-q, q, e)`；`prefill.hpp:230` `run(const int64_t* tokens, int64_t n, int64_t pos0, ...)` —— **已是计划推荐的显式读后缀形状** ✓ |
| 3 | 读块 b 封口回调 (b,tokens) | host-mirror 写块路径 `src/kernels/cuda/kv_stream.cu:176`（`pb = m.host_block[b]`）+ resolve ensure `layer.cpp:1277` 未动；S3 在此挂 register ✓ |
| 4 | 会话结束拿 tokens | serve 循环 ids / `ConvCheckpoint.ids`（conv_checkpoint.hpp）✓ |
| 5 | 池 ref+free_list block 级 refcount 语义 | 逐字搬入 kv_host_pool.cpp；`kv_host_pool()` 单例访问，语义不变 ✓ |
| 6 | append 写块入口拿 host_block[b] | 同 #3 锚点；COW 判断可经 D2H 读表（borrow/register 同款模式）✓ |

S2 borrow/register/release 现在有了正式头文件声明（kv_host_pool.hpp），S3 可直接 include 接线。

## 4. 编译（成功判据）

```
cd ~/engines/work/qwen4-bf16-20261204/build/cuda-compile-q4lite
export PATH=/home/cloud/Strata/.venv/bin:/usr/local/cuda/bin:$PATH
ninja strata
```
- 基线（合并后）：`ninja: no work to do` exit 0
- 2a 后：`[15/16] Linking CXX executable strata` **NINJA_EXIT=0**（仅既有警告）
- 2b 后：`[5/6] Linking CXX executable strata` **NINJA_EXIT=0**
- 2c 后：`[3/3] Linking CXX executable strata` **NINJA_EXIT=0**
- 终态复核：`ninja: no work to do` **FINAL_EXIT=0**；strata 130,651,120 B（inode 342360593）
- 附加验证：S1 `prefix_share_test` 独立编译运行 **ALL OK（18 项）**

## 5. 回退点 / 备份

- **引擎 git**：解耦前基线 `e393e3b`；每步一提交（76bf38b/d5c154f/c80a5de），任一步可
  `git revert` 或 `git checkout e393e3b -- src include cmake` 整体回退。
- **源码保险副本**：`~/archive/engine-decouple-backup-20261209/`（src/include/cmake/CMakeLists + HEAD.txt，17M）。
- **profiles**：`~/archive/profiles-backup-20261209/`（diff 校验一致）。
- 服务仓库：解耦前 HEAD = 18c6ab53，8 个新提交在其上，均可单独 revert。

## 6. 生产未动证据

- strata-a 引擎 PID **1692819**（13:55:57 UTC 起，elapsed 3h16m 全程不变），
  `/proc/1692819/exe → .../strata (deleted)` = **跑旧 inode**；磁盘二进制已换新但从未加载。
- serve server.py PID 1692777（:8093）、strata-vision 1692789、rag_proxy 1692967（:8080）启动时间均未变。
- 未执行任何 supervisorctl / kill / profile 修改；`deploy/engines/profiles/**` 只读备份。

## 7. 下一步（不在本次范围）

按 `docs/plans/PREFIX-CACHE-IMPLEMENTATION-PLAN-2026-12-08.md`：S3 接线（最简全新会话路）→
隔离 lane 验证矩阵 → COW → 灰度。解耦后的 kv_host_pool.hpp / conv_checkpoint.hpp 即 S3 的接口面。