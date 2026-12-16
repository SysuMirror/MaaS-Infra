# DEC-0 基线冻结与回归护栏（2026-12-15）

> 目标：为「Strata 通用引擎解耦（DEC-1..DEC-7）」提供**行为不变**的对照基线：冻结代码/二进制、
> 采集生产流量画像与 golden 样本、固定隔离构建目录与门禁命令。全程不重启生产、不改运行中 profile、
> 不把密钥/用户原文写入产物。

## 1. 代码与二进制基线（只读留档）

| 项 | 值 |
|---|---|
| 开发 worktree | `/home/cloud/wt/decouple-serve-engine` |
| 分支 / 提交 | `feat/decouple-serve-engine` @ `c9db8e20e`（基点 = 生产 `qwen4-opt-p7` 对应代码） |
| 基线 tag | `dec-baseline-20261215`（engine 独立仓库，指向 `c9db8e20e`） |
| 专用构建目录 | `/home/cloud/wt/decouple-serve-engine-build`（禁止与 `dev`/其他 worktree 共用 ninja） |
| 构建参数 | `Release`、`STRATA_ENABLE_CUDA=ON`、`STRATA_GEOMETRY=q4_lite`、`CMAKE_CUDA_ARCHITECTURES=86-real;89-real;89-virtual`、`STRATA_BUILD_TESTS=ON` |
| 生产 release（只读参考） | `releases/current -> qwen4-opt-p7` |
| 生产 `strata` sha256 | `091df4445706ea496a0883f6b7c4f5d52955fa1f5aa42bbf580111706be5d754`（60,677,248 B，strata 0.1.61） |
| 生产 `strata-vision` sha256 | `acae4a1dfbaa94f28f267a49e7818afeed9fc1e190c98ee073df3635cf386c87` |
| 生产 profile（脱敏） | `maas/llm/profiles/qwen4-uncensored.json`：仅保留 args/模型路径/显存与并发参数；**api_key 已剔除** |
| 模型元数据（生产 trunk40.gguf） | `qwen4exp`，40 层 / emb 2048 / 16:2 heads / expert 256 top-8 / ff 512 / ssm 128×16×32 / hc 4 low-rank 256 / indexer 4×128 block 4 top-k 2048 |

## 2. 生产流量画像（只读汇总自 `logs/infer.db`，不含用户内容）

采集于 2026-12-15 12:07 UTC（北京时间 20:07）。仅统计 `/v1/chat/completions` 聚合分位数：

| 指标 | 近 24h | 近 168h |
|---|---:|---:|
| 请求数 / 成功 / 失败 | 9006 / 8292 / 714（7.93%） | 49002 / 47417 / 1585（3.23%） |
| prompt_tokens p50 / p95 / max | 92,223 / 768,681 / 889,044 | 48,001 / 366,164 / 925,494 |
| cached_tokens p50 / p95 | 30,363 / 760,780 | 5,694 / 340,581 |
| completion_tokens p50 / p95 | 371 / 2,292 | 350 / 2,500 |
| TTFT ms p50 / p95 | 187.9 / 18,577.8 | 113.9 / 15,784.6 |
| total ms p50 / p95 | 5,299.7 / 65,645.3 | 5,388.3 / 47,831.3 |
| decode tok/s p50 / p95 | 91.8 / 232.0 | 144.9 / 240.4 |
| prompt tok/s p50 / p95 | 226.0 / 5,983.9 | 846.7 / 6,037.1 |

> 回归口径：解耦/重构步行为不变，应保持同一 golden 输出与 smoke 算术/多轮/并发结果；性能优化步用
> `verify_opt_p1.py --bench` 与 needle/并发 A/B 做同机同日对照。上述生产分位数受在线并发与长上下文
> 混合影响，只作为量级参照，不作为单请求门限。

## 3. Golden 与回归工具

- **Golden 样本**：`/home/cloud/logs/opt_golden_baseline.json`（6 条贪心 `temperature=0, seed=42`
  规则+逐字输出基线；sha256 `e3dee20c82c80c6690d3d7ecdc822640a56a5a3573b488d6906b6407e03bcea8`）。
  副本：`docs/reports/artifacts/dec-baseline-20261215/golden_baseline_6prompts.json`。
- **采集脚本**：`tools/verify_opt_p1.py`（`--save-golden` 固化、`--bench` 跑 solo/2/4 并发 + 混合长 prefill）。
- **隔离烟测**：`/usr/bin/python3 /home/cloud/tools/smoke_engine.py --exe <bin> --gpu 2 --port 8099`
  （仅 GPU2、低显存、`--max-context 4096`、`--kv-resident 4096`；先看 `/shared/pressure/pressure.json`）。
- **DEC 回归台**：`/usr/bin/python3 /home/cloud/tools/dec_regress.py --exe <bin> --gpu 2 --port 8098 --batch 2 --out <json>`
  （单模型加载内跑算术+确定性、多轮、短 needle、2 路并发四项；仅合成 prompt，报告含 exe sha256 与每项输出）。
- **基线二进制快照**：`/home/cloud/archive/snapshots/20261215/strata-baseline-c9db8e20e`（本 worktree 基线源码构建）。
- **对外契约**：`/usr/bin/python3 /home/cloud/tools/verify_contract.py`（仅在上线窗口、切 release 前使用；本轮不改生产）。
- **平台总验**：`maas/llm/runtime/.venv/bin/python /home/cloud/tools/run_all_tests.py`。

## 4. 工作树隔离与防冲突护栏

- `~/bin/engine-board status`：本轮认领 `DEC-0`、`DEC-1`（含后续 DEC 主线），worktree
  `/home/cloud/wt/decouple-serve-engine`；与其他 worktree（`dev`、`engine-dsv41-dev`、`engine-baseline-*`）无路径冲突。
- 每个 worktree 独立 build 目录，禁止并发 ninja 共用；编译在 `/home/cloud/wt/decouple-serve-engine-build`。
- 不触生产：不 `supervisorctl`、不 kill 生产进程、不原地覆盖 `releases/`；线上二进制与 `:8093`/`:8080` 保持原样。
- 重要节点写 `~/bin/note` 与 `~/docs/notes/agent-qa.md`；代码产物/快照按需备份 MinIO `qwen-3.8-flash`（密钥不入库）。
- 脱敏：`baseline.json` 中 profile 仅保留非密钥字段；流量统计仅聚合数字。

## 5. 产物清单

- `docs/reports/artifacts/dec-baseline-20261215/baseline.json`（机器可读基线）
- `docs/reports/artifacts/dec-baseline-20261215/golden_baseline_6prompts.json`
- 本报告。

## 6. 回退点

- 引擎源码：tag `dec-baseline-20261215` / commit `c9db8e20e`；任何重构提交均独立可 `git revert`。
- 生产 release：`releases/qwen4-opt-p7`（未动）。
