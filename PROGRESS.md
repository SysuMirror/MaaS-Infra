# Strata 引擎优化计划 & 多 Agent 协作约束（2026-12-15）

> 改引擎前先读本文件：跑 `tools/engine-board status`，改前 `tools/engine-board check <path>`，先 claim 再动手。
> 配套 skill：`~/.claude/skills/engine-opt-board/SKILL.md`；任务表：`~/.agent/engine-board/tasks.json`。

## 基线
- 生产：`releases/current -> qwen4-opt-pleanon-20261216`（sha `80ffac73`，git `104589d91`；2026-12-16 02:22 CST 部署 PLE 匿名表修复 release，verify_contract 20/20、golden 5/6 rule+4/6 exact、n8 longout512 747.7/101.8；回滚 `qwen4-opt-kvpreempt-20261215` sha `9c867f2b`；上一版 `qwen4-opt-decouple-20261216` sha `8817319e` 出现 PLE 页缓存回收降速后已回滚并修复；strata 0.1.61，分支 `feat/decouple-serve-engine` @ `224b08a1c`（基于 `5fc95f5ea`；身份重写前旧提交 `6f5cbfe5a`/`d0f75a3f6`，旧 tip 保留 tag `orig-engine-decouple-opt-20261215`）；2026-12-15 22:55 CST 无流量窗口切换，verify_contract 20/20；回滚 `qwen4-dec-d0f75a3f6` sha `d268a3b1` / `qwen4-opt-p7` sha `091df444`）；profile `maas/llm/profiles/qwen4-uncensored.json`（已调：cache 65536MiB/128槽/min1024；2026-12-16 00:15 CST 并发 decode：batch 8/groups 2、layer-split 22、kv-resident 8192、STRATA_PIPED_DF2=0、STRATA_BATCH_SELF_COMMIT=1；2026-12-16 01:28 CST 并发长 prompt prefill：`--prefill 1024→6144`，4×29.8K wall 13.05→10.87s、prefill 10.1–10.9k→12.7–13.2k tok/s，golden 5/6 rule+4/6 exact、verify_contract 20/20；阶段数据 `wt/decouple-serve-engine/prod-bench-20261215/decode_opt_20261216/STAGES.md`）
- 生产代码：`/home/cloud/maas/llm/engines/strata/dev`，分支 `feat/layer-split-concurrent-admit` @ `c9db8e20e`（当前线上 release 来自 `wt/decouple-serve-engine` 分支；Python adapter 改动在主仓工作区 `engine_ipc.py` 未提交，备份在 `wt/decouple-serve-engine/prod-bench-20261215/engine_ipc.py.before-preempt-20261215`）
- 对比记录存档（机器可读，供后续做图）：`docs/reports/engine-bench/`（`README.md` 数据字典、`releases.csv`、`metrics_long.csv`、`compare_20261215_*.csv/.md`、`raw/` 原始 JSON、`manifest.json`；MinIO `qwen-3.8-flash/engine-bench-20261215/`）
- 并发 decode 优化阶段存档（2026-12-16）：`docs/reports/engine-bench/decode_opt_20261216/`（`STAGES.md`、`metrics.csv`、`raw/`、`manifest.json`；MinIO `qwen-3.8-flash/engine-bench-20261216-decode-opt/`）；报告 `docs/reports/OPT-CONCURRENT-DECODE-2026-12-16.md`
- DSV：`/home/cloud/engine-dsv41-dev`，分支 `feat/dsv41-1214` @ `ed88d3765`（未上线）
- 勿动：`/home/cloud/engine-baseline-*`（另一会话基线构建）、生产进程

## 工作树索引（一个 worktree 一个 writer；认领/完成时更新本表）

| Worktree | 分支 | 基点/HEAD | 负责工作 | Owner / 状态 |
|---|---|---|---|---|
| `/home/cloud/maas/llm/engines/strata/dev` | `feat/layer-split-concurrent-admit` | `c9db8e20e` | 集成分支 / 生产代码来源 | 集成 owner（非集成任务**勿改**） |
| `/home/cloud/wt/decouple-serve-engine` | `feat/decouple-serve-engine` | `c9db8e20e` → `224b08a1c` | **引擎解耦主线（DEC）+ OPT-3/OPT-4 性能优化（TTFT/KV 缓存/并发 decode）** | decouple-serve-engine（DEC-0 done；OPT-3/OPT-4 进行中；2026-12-15 提交（Sakjijdidji55 身份）`dceb86a1b`/`5d517dd46`/`d113ac762`/`5fc95f5ea`/`40279723d`；身份重写前旧 shas 保留 tag `orig-engine-decouple-opt-20261215`；**已部署生产** `qwen4-opt-kvpreempt-20261215`：BYIELD 抢占 + layer-split checkpoint 链修复 + cache 32768MiB/64槽/min1024 + batch 8/groups 4；verify_contract 20/20；报告 `docs/reports/DEC-ENGINE-DECOUPLE-2026-12-15.md`、`docs/reports/OPT-ENGINE-2026-12-15.md`、`wt/decouple-serve-engine/prod-bench-20261215/CLEAN_COMPARE.md` / `opt_20261215/`；2026-12-16 00:15 CST 并发 decode 配置优化（无引擎重编）：piped batch 去 DFlash2 草稿 + self-commit + groups2 + layer-split22 + kv-resident8192，8 路并发短 160tok 359.9→551.0 agg tok/s（+53%），稳态 512tok 437.3→753.4（+72%），n=4 241.4→491.5（+104%）；数据 `wt/decouple-serve-engine/prod-bench-20261215/decode_opt_20261216/`；2026-12-16 01:28 CST prefill chunk 6144 已部署，4×30K prefill 10.1–10.9k→12.7–13.2k tok/s；DEC 继续抽取 session_io/checkpoints/parking(ParkConversation+ParkSlot)，CMake 拆为 34 个独立 STATIC 模块库 + `strata-mod-<name>` 独立 smoke 二进制（`ninja strata-serve-modules`）；commits `5477a440d`/`f03c465e2`/`defb42777`/`9be476691`/`4d94534da`/`c1e265754`/`d191e5a0b`；新增 prefill_windows 模块与 engine 子系统 smoke 二进制；架构文档 `docs/ENGINE-ARCHITECTURE.md`） |
| `/home/cloud/engine-dsv41-dev` | `feat/dsv41-1214` | `ed88d3765` | P2-2 DSV 插件基础层（DSV-1..4） | 暂停，等 DEC-4/5/6 契约 |
| `/home/cloud/engine-baseline-e393e3b` | baseline clone | `e393e3bbf` | 旧生产基线只读参考 | 另一会话（勿动） |

对应构建目录（每个 worktree 独立，切勿共用/并发 ninja）：
- `/home/cloud/wt/decouple-serve-engine-build`（decouple-serve-engine 专用，首次需 cmake 配置）
- `/home/cloud/maas/llm/engines/strata/build/cuda-compile-q4lite`、`.../build/cuda-w16`（dev 用）
- `/home/cloud/engine-dsv41-build/cpu-check`、`/home/cloud/engine-baseline-build`（各自专用）

## 优先级（1、3 为 P0；2 为 P2）

### P0-1 通用引擎完全解耦（DEC）
目标：Core 模型无关 + Kernel Registry + Model Plugin；行为不变、每步编译绿。

| ID | 任务 | 依赖 | 路径 |
|---|---|---|---|
| DEC-0 | 基线冻结与护栏 | — | docs/reports/ |
| DEC-1 | `ServeEngine` 类 + `EngineState`/`RequestState` 状态收编（RAII 顺序不变） | DEC-0 | `src/program/generate.cpp`、`serve/engine/` |
| DEC-2 | 启动段剩余抽取 → `serve/startup/*` | DEC-1 | `src/program/serve/startup/` |
| DEC-3 | 运行段抽取 → `serve/runtime/{parking,prompt_paths,batch_window,admit,spec_decode,request_loop}` | DEC-1 | `src/program/serve/runtime/` |
| DEC-4 | Model Plugin 接口实体化（ModelSpec+WeightLoader+ForwardGraph+ModelOps）+ Qwen4 插件 | DEC-1 | `model_plugin.hpp`、`src/models/qwen4/`、`builtin_plugins.cpp` |
| DEC-5 | KernelRegistry 接通执行路径 + 参考兜底 + fast-path parity | DEC-4 | `kernel_registry.hpp`、`builtin_plugins.cpp`、`qwen4/layer.cpp`、`src/kernels/` |
| DEC-6 | 解除 `-DSTRATA_GEOMETRY` 编译期几何，清 2560/48 层等硬编码 | DEC-4 | `cmake/strata_geometry.cmake`、`geometry*.hpp`、`core/{layout,expert_source,session}` |
| DEC-7 | 收编 qwen35（q36_engine）为插件/复用 serve runtime | DEC-4/5 | `src/models/qwen35/`、`include/strata/qwen35/` |

### P0-3 Qwen4 引擎性能优化（OPT）
硬约束：多模态识图、并发（batch>1）、1M 上下文必须保留；零精度损失。

| ID | 任务 | 依赖 | 路径 |
|---|---|---|---|
| OPT-0 | 性能基线/回归门禁固化（p7 数值、golden、needle/并发 A/B） | — | `tools/verify_opt_p1.py`、`tools/bench_*`、`docs/reports/` |
| OPT-1 | Decode：专家带宽 bound（fused MoE/MMVQ/rows1/DFlash2 接受率） | OPT-0 | `src/kernels/`、`verify.cpp`、`src/speculative/`、`qwen4/layer.cpp` |
| OPT-2 | Prefill：GDN/HC/QSA/PLE/调度瓶颈 | OPT-0 | `src/prefill/`、`src/kernels/cuda/`、`qwen4/layer.cpp` |
| OPT-3 | 调度/并发/准入/投机（TTFT 排队、solo/batch MTP、PIPED_DF2、batch 配比） | OPT-0 | `generate.cpp`、`src/program/serve/`、`verify.cpp`、`engine_ipc.py` |
| OPT-4 | KV/内存/检查点（paged CoW、prefix-share、park/restore、1M 并发预算） | OPT-0 | `src/kv/`、`src/core/{session,expert_cache,expert_source,pinned}.*`、`conv_checkpoint/` |
| OPT-5 | profile/env 调优（生产配置，需用户同意窗口） | OPT-0 | `maas/llm/profiles/qwen4-uncensored.json`、`active-a.env` |
| OPT-6 | 发布验收（不可变 releases + 20/20，需用户同意重启） | OPT-1..5 | `maas/llm/releases/`、`verify_contract.py` |

### P2-2 DeepSeek-V4.1-Flash-1214 插件适配（DSV）
依据 `docs/plans/DSV41-1214-PLUGIN-ADAPT-2026-12-15.md`；不搬上游旧引擎，等 DEC-4/5/6 契约后做。

| ID | 任务 | 依赖 |
|---|---|---|
| DSV-1 | 权重绑定 + 量化内核复用（pack 角色映射、expert cache、MLA parity） | DEC-4/5 |
| DSV-2 | Forward 图接入通用调度（共享压缩 KV/indexer/稀疏 attention/Engram/ViT） | DSV-1、DEC-1/3 |
| DSV-3 | DSpark 投机 + 并发 + 双卡 layer-split | DSV-2 |
| DSV-4 | Serve profile + 不可变发布验收 | DSV-3 |

## 多 Agent 防冲突规则
- **热文件串行（同一时刻只一个 writer）**：`src/program/generate.cpp`、`cmake/strata_gpu_engine.cmake`、`src/models/plugin/builtin_plugins.cpp`、`src/core/verify.cpp`、`src/models/qwen4/layer.cpp`、`include/strata/core/*.hpp`、生产 profile/`active-a.env`。非集成任务只产新文件 + 最小 hook patch，由集成 owner 接线。
- **一个 worktree 一个 writer**：并行任务 `git worktree add /home/cloud/wt/<task> -b feat/<task> c9db8e20e`；`dev` 是集成/生产分支，勿多人同改。每个 worktree 用独立 build 目录，禁止两个 ninja 共用同一 build 目录。
- **认领流程**：`tools/engine-board claim <ID> --owner <名> --worktree <路径> --branch <分支>` → `check` 零冲突 → 开发 → `release <ID> --done --note "commit; 测试"`。有 CONFLICT 停手协调。
- **不要碰**：别人认领路径/worktree、`engine-baseline-*`、生产进程；不 `merge/cherry-pick upstream/main`。
- **Git**：不改全局 `~/.gitconfig`；提交必须用 `Sakjijdidji55` 身份：`git -c user.name=Sakjijdidji55 -c user.email=182387746+Sakjijdidji55@users.noreply.github.com commit`（2026-12-15 用户更正，勿再用 howtomakeaname）。

## 门禁
1. **编译绿**：本 worktree build 目录 `ninja strata` exit 0（`-Werror=return-type`；重构做行保全/逐字校验，行为不变）。
2. **单测/隔离烟测**：CTest；GPU 仅 GPU2（先看 `/shared/pressure/pressure.json`）：`/usr/bin/python3 /home/cloud/tools/smoke_engine.py --exe <bin> --gpu 2 --port 8099`；优化跑 `tools/verify_opt_p1.py` + needle/并发 A/B。
3. **上线（需用户同意窗口）**：停 `health-watchdog` → 新 `releases/<ver>/`（含 `BUILD.json`+`RELEASE.json`，`chmod 555`）→ 重启 `strata-a` → `verify_contract.py` 20/20 → 起 watchdog。**禁止原地覆盖已有 release 目录**。
4. **留档**：`~/bin/note --agent "…"` + `~/docs/notes/agent-qa.md`；重要文档/快照备份 MinIO `qwen-3.8-flash`；密钥不进 git/文档。

## 已否决 / 不要重试
- 专家放置策略求解（+0.12pp）、`--pcie-frac` 自适应、`--max-rows 16`、`--kv-resident`、`--kv k8v4`、单卡 `--unified-slots`、2×4090D `STRATA_PIPED_MTP=1`、48 路并发。
- 直接搬上游 dsv41 / `ds4_iq` / `ds4_gg_cpu`；`upstream/main` merge/cherry-pick。
- 原地编译覆盖生产二进制；无状态收编直接抽运行段（改析构顺序）；大爆炸式重写。
