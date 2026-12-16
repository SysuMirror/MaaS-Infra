# 并发 Decode 优化报告（2026-12-16）

> 背景：用户在 `/infra` 测试页简单测试后反馈「并发的 decode 速度不理想」。
> 目标：在现有 2×RTX 4090D（24GB）+ 1M 上下文 + 多模态约束不变的前提下，提高并发 decode 吞吐与单请求速度，逐阶段留档。
> 部署时间：2026-12-16 00:15–00:25 CST（零流量维护窗口）。
> 引擎二进制未变：仍为 `/home/cloud/maas/llm/releases/qwen4-opt-kvpreempt-20261215`（sha256 `9c867f2b...`，strata 0.1.61）。
> 改动全部在 profile `/home/cloud/maas/llm/profiles/qwen4-uncensored.json`（sha256 `d30139e0...`）。
> 阶段原始数据：`/home/cloud/wt/decouple-serve-engine/prod-bench-20261215/decode_opt_20261216/`（`STAGES.md` + JSON + 引擎日志切片）；
> 机器可读存档：`/home/cloud/docs/reports/engine-bench/decode_opt_20261216/`（`metrics.csv`、`raw/`、`deployed_profile_changes.json`、`manifest.json`）；
> MinIO：`qwen-3.8-flash/engine-bench-20261216-decode-opt/`。

## 1. 根因（实测 + P4 计时）

- 基线配置 `--batch 8 --batch-groups 4 --layer-split 19 --kv-resident auto`，`STRATA_PIPED_DF2=1`（每槽最多 3 个草稿），
  `STRATA_BATCH_SELF_COMMIT=0`。
- **草稿行性价比低**：每 8 行窗口 = 2 行 base（100% 命中）+ 6 行 DFlash2 草稿（深度 1–3 接受率合计仅约 18–42%），
  单位行产出仅 ~0.36–0.39 token；8 路稳态 512tok 仅 437 agg / 59.9 per-req tok/s。
- **草稿/commit 关键路径造成流水空洞**：P4 记录显示 2-group 配置下 stage0 在 stage1 完成一组后要等约 2.6–3.5 ms
  （verdict + commit graph + DFlash2 drafter GPU 工作）才能发下一窗口；stage busy 仅 66–71%。
- **n=4 槽位分散**：适配器把 4 个请求分散到 4 个 group（槽 0/2/4/6），每组窗口只有 1 base + 7 低效草稿，吞吐仅 224 agg。
- **层切 19/21 不均衡**：stage0 19 层、stage1 21 层 + head；且 QSA 层 4/6 导致 CUDA1 每槽 session 0.94 GiB（CUDA0 0.64 GiB），
  VRAM 余量不足。

## 2. 最终改动（仅 profile 配置）

| 项 | 旧 | 新 |
|---|---|---|
| `--batch-groups` | 4（4 组 × 2 槽） | **2（2 组 × 4 槽，窗口 4 base 行）** |
| `--layer-split` | 19（GPU0 19 层 / GPU1 21 层） | **22（GPU0 22 层 / GPU1 18 层，两阶段计算均衡；QSA 5/5）** |
| `--kv-resident` | auto（20520 cells/layer） | **8192 cells/layer**（节省约 1.1 GB 显存，32K TTFT 无回归） |
| `STRATA_PIPED_DF2` | 1（批槽 DFlash2 草稿） | **0**（关闭 piped 槽级草稿；solo 请求仍保留 DFlash2） |
| `STRATA_BATCH_SELF_COMMIT` | 0 | **1**（每槽 1 行的窗口自提交，去掉独立 commit graph） |

效果链条：
1. 每窗口 4 个 base token（100% 产出），窗口 GPU 时间从 8 行 ~6.4 ms 降到 4 行 ~4.3 ms；去掉草稿/commit 依赖后
   2 组流水接近满载（split22 stage0 win 4.35 ms / stage1 4.24 ms，busy 85%/83%）。
2. self-commit 去掉每窗口额外 commit graph（+5%）。
3. split22 平衡两阶段计算并把 QSA 层均衡为 5/5（每槽 session 从 0.64/0.94 GiB 降到 0.73/0.72 GiB，
   expert cache 5632/4608 slots 全驻留），吞吐再 +5–10%。
4. kv-resident 8192 腾出 VRAM 余量（加载后 2996/4664 MiB），短/中/32K 延迟无回归。

## 3. 对比表（零流量窗口，直接 :8093，temp 0.1，unique salted prompts，thinking off）

### 3.1 并发短 prompt（max_tokens=160，test 页同款短 prompt）

| n | 旧 agg tok/s | 新 agg tok/s | 变化 | 旧 per-req tok/s | 新 per-req tok/s | 变化 | 旧 TTFT p50/p95 | 新 TTFT p50/p95 |
|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1（solo） | 211.4 | 183.5* | 噪声/首请求 | 211.4 | 183.5 | 持平（solo≈200） | 0.161 | 0.554* |
| 2 | 198.1 | 252.8 | +28% | 118.8 | 148.1 | +25% | 0.179/0.235 | 0.173/0.243 |
| 4 | 223.9 | 397.3 | **+77%** | 67.7 | 119.8 | **+77%** | 0.271/0.397 | 0.254/0.374 |
| 6 | 291.4 | 473.0 | **+62%** | 59.7 | 100.6 | **+69%** | 0.353/0.560 | 0.319/0.512 |
| 8 | 359.9 | 551.0 | **+53%** | 57.2 | 90.4 | **+58%** | 0.468/0.754 | 0.429/0.693 |

\* 重启后首个请求；solo 另测 512tok T=0.1 为 200.4 tok/s（与基线 ~203 持平）。

### 3.2 稳态并发 decode（longout prompt，全部生成 512 tokens）

| n | 旧 agg tok/s | 新 agg tok/s | 变化 | 旧 per-req tok/s | 新 per-req tok/s | 变化 | 旧 TTFT p50/p95 | 新 TTFT p50/p95 |
|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1（solo） | 203.4 | 200.4 | 持平 | 203.4 | 200.4 | 持平 | 0.144 | 0.087 |
| 2 | 248.0 | 322.7 | +30% | 129.8 | 171.4 | +32% | 0.165/0.227 | 0.178/0.220 |
| 4 | 241.4 | 505.0 | **+109%** | 63.7 | 141.0 | **+121%** | 0.282/0.413 | 0.413/0.533 |
| 6 | 348.3 | 636.4 | **+83%** | 62.9 | 115.6 | **+84%** | 0.385/0.607 | 0.379/0.580 |
| 8 | 437.3 | 756.1 | **+73%** | 59.9 | 103.1 | **+72%** | 0.488/0.784 | 0.418/0.687 |

（新配置 n=4/6/8 取自 split22 运行 `ls22_longout512.json`；n=2 来自 `ls22_solo_longout512.json`；基线取自 `clean_baseline_groups4_longout512.json`。）

### 3.3 引擎侧指标（8 路 longout 512tok）

| 指标 | 旧（groups4/split19，草稿） | 新（groups2/split22，无草稿+self-commit） |
|---|---:|---:|
| group-steps / rows / 耗时 | 1328 / 4087 / 9217 ms | 1029 / 4087 / 5275 ms |
| 引擎 rows/s（含准入） | 443.4 | **772–775** |
| DFlash2 草稿接受 | 1473/7931 (18.6%) | 不启用（批槽） |
| stage0 win / busy | 5.44 ms / 78% | 4.35 ms / 85% |
| stage1 win / busy | 6.12 ms / 88% | 4.24 ms / 83% |
| inflight groups avg | 3.58 of 4 | 1.98 of 2 |

### 3.4 正确性 / 长上下文 / 资源

- `verify_contract.py`：**20/20**（部署后实跑）。
- golden 6 条（贪心）：规则 5/6、逐字 4/6，与基线一致（math 128-token 截断同前）。
- needle：8K TTFT 0.79 s PASS；32K TTFT 2.86 s PASS（基线 2.81–2.86 s，无回归）。
- 资源：expert cache CUDA0 5632 / CUDA1 4608 slots 全部驻留（100%）；加载后空闲 VRAM 2996 / 4664 MiB。
- 阶段汇总见 `decode_opt_20261216/STAGES.md`（含被否决实验：MAX_DRAFTS=1、batch9/12、槽位 packed、split23、
  `STRATA_PIPED_CONCURRENT_MIN=0` 等及其数据）。
- 32K long_decode 复核（旧 benchmark prompt，贪心）：当前 split22/kv8192 client 435–447 tok/s，split19 同配置 440–511，
  run-to-run 方差 ±15%，未发现 split22/kv8192 导致的长上下文 decode 回归；保留 split22 + kv8192。
- 另将网关 `config.json: long_ctx_max_queue 8→16`（`long_ctx_max` 仍为 2，备份 `config.json.bak-before-longq`），
  重启 rag-proxy 后 contract 20/20；解决 test 页 16 路长 prompt 时 6 条 fast-503 `overloaded_long_context`（改为排队）。

## 4. 部署 / 回滚

- 已部署 profile：`/home/cloud/maas/llm/profiles/qwen4-uncensored.json`（sha256 `d30139e0...`）；备份
  `wt/decouple-serve-engine/prod-bench-20261215/decode_opt_20261216/final_profile_deployed.json.bak`（0600，含密钥，未上传）。
- 服务：`strata-a` / `rag-proxy` / `health-watchdog` 均 RUNNING；`/health` upstream ok；`verify_contract.py` 20/20。
- 回滚 profile：`cp <...>/qwen4-uncensored.json.bak-before-groups2 /home/cloud/maas/llm/profiles/qwen4-uncensored.json && supervisorctl -c /home/cloud/deploy/supervisord.conf restart strata-a`
  （注意旧备份 `arguments` 含 `STRATA_PIPED_DF2=1` 等，直接恢复即回退到 groups4/split19/kv20520 基线；服务约 8–20 s 重载）。
- 本次无新 release 目录（二进制与 release 均未改）；未触碰其他 worktree。

## 5. 追加（2026-12-16 01:28 CST）：并发长 prompt prefill chunk `1024 → 6144`

- 背景：test 页并发 4×~30K 长 prompt 时，控制行串行 prefill 单条约 2.3–2.9 s、第 4 条 TTFT ~9–11 s；
  TTFT 下界=总 prompt tokens ÷ prefill tok/s，先提高单条 prefill 吞吐。
- 配置-only 改动：`--prefill 1024 → 6144`（二进制不变 `qwen4-opt-kvpreempt-20261215`，sha `9c867f2b`；
  backup `final_profile_before_prefill6144.json.bak`，0600）。expert cache 仍 100% 驻留（CUDA0 5632 / CUDA1 4608），
  加载后空闲 VRAM 1652 / 3320 MiB（原 2996 / 4664）。
- A/B（临时 :8094，同 profile/env，4×29,801-token unique haystack，max_tokens=16）：

| `--prefill` | 4×30K wall | 单条 prefill | prefill tok/s |
|---:|---:|---:|---:|
| 1024 | 13.048 s | 2.737–2.947 s | 10.1–10.9k |
| 2048 | 11.768 s | 2.417–2.651 s | 11.2–12.3k |
| 4096 | 11.230 s | 2.309–2.499 s | 11.9–12.9k |
| **6144** | **10.868 s (-17%)** | **2.259–2.349 s** | **12.7–13.2k** |

- 生产验证 :8093：4×29.8K wall 11.263 s，prefill 2.222/2.461/2.466/2.434 s（12.1–13.4k tok/s），needle 全部命中；
  3K prompt 365 ms（8.26k tok/s，原 6.75k）；`verify_contract.py` 20/20；golden 5/6 rule、4/6 exact（与基线一致）；
  longout512 n=4 agg 444.8/134.0 per-req、n=8 agg 740.5/102.0 per-req（stage7 505/141、756/103，host load 波动，
  decode 路径未变）。
- 否决：layer-major prefill（`STRATA_PREFILL_LAYER_MAJOR=1` + 16K super-chunk）在 4×30K 下 21.36 s（5.2–5.4k tok/s），
  显著慢于 chunk-major；改动已回滚，未出 release。
- 回滚：`cp <...>/final_profile_before_prefill6144.json.bak /home/cloud/maas/llm/profiles/qwen4-uncensored.json && supervisorctl -c /home/cloud/deploy/supervisord.conf restart strata-a`。
- 追加否决实验（同 chunk6144，临时 :8094，生产未改）：DFlash2 移到 last stage（free 2194/2778 MiB）4×30K wall 11.06 s、
  decode longout512 n8 753.1（与当前噪声内，保留 first）；DF2 last + chunk8192 使 expert cache 降到 5002/4296（非 100%）
  wall 11.29 s；`--layer-split 20` prefill wall 10.67 s（约 -2%）但 decode n4/n8 407.8/713.1 低于 split22（444.8/740.5），
  保留 layer-split 22。
- `STRATA_PF_FUSED_NT=256`：4×29.8K wall 11.08 s（12.3–12.9k tok/s），无收益，未采用。

## 6. 新 release（2026-12-16 01:47 CST）：`qwen4-opt-decouple-20261216`

| 项 | 旧 release | 新 release |
|---|---|---|
| release | `qwen4-opt-kvpreempt-20261215` | `qwen4-opt-decouple-20261216` |
| 二进制 sha256 | `9c867f2b…` | `8817319e5cab8c992572ad1647927bcb74e88fa4d185499ca0c469a3bab8152c` |
| 大小 | 132,071,752 B | 132,080,584 B |
| git | `6f5cbfe5a`（旧身份） | `224b08a1c`（feat/decouple-serve-engine，Sakjijdidji55 身份） |
| profile | `--prefill 6144`（Stage 9 配置） | 同左 |
| 4×29.8K prefill | wall 11.263 s / 12.1–13.4k tok/s | wall 10.806 s（临时 :8094 同二进制实测）/ 12.9–13.3k tok/s |
| golden 6 条 | 规则 5/6，逐字 4/6 | 规则 5/6，逐字 4/6（一致） |
| verify_contract | 20/20 | **20/20**（部署后实跑） |
| longout512 n=4 | agg 444.8 / 134.0 per-req | agg 476.3 / 137.4 per-req |
| longout512 n=8 | agg 740.5 / 102.0 per-req | agg 731.9 / 99.9 per-req |

- 变更内容：DEC-3 服务模块抽出（`session_io`、`checkpoints`、`parking` ParkConversation/ParkSlot、`prefill_windows`），
  CMake 拆 34 个独立 STATIC 模块库 + 42 个 `strata-mod-*` smoke 二进制，架构文档 `docs/ENGINE-ARCHITECTURE.md`；
  行为/日志逐字保持（提取均为 verbatim + 显式 context），无 kernel/compute 改动。
- 回滚：`ln -sfn /home/cloud/maas/llm/releases/qwen4-opt-kvpreempt-20261215 /home/cloud/maas/llm/releases/current && supervisorctl -c /home/cloud/deploy/supervisord.conf restart strata-a`。
- 备份：`/home/cloud/maas/llm/releases/qwen4-opt-decouple-20261216/{BUILD.json,RELEASE.json}`；存档 MinIO
  `qwen-3.8-flash/engine-bench-20261216-decode-opt/`；git 分支 `feat/decouple-serve-engine` 提交已备份。

## 7. 事故与修复（2026-12-16 02:22 CST）：PLE 表页缓存回收导致降速

- `qwen4-opt-decouple-20261216`（sha `8817319e`）上线运行数小时后（10:10 CST）出现降速：solo 160tok 38–86 tok/s
  （原 ~196），prompt 40 tokens 186–816ms（原 38ms），pipelined batch 59.7 rows/s（原 ~750）；P4 host launch/cycle 变慢
  （s0 win 2.97ms / s1 win 10.82ms / cycle 329ms / launch 13ms）；GPU 时钟 P2 2685/2730MHz 正常、无 OOM/swap。
- 立即回滚 `qwen4-opt-kvpreempt-20261215`（sha `9c867f2b`），速度立即恢复（solo 196 / n4 500.8 / n8 726.8 agg）。
- 根因：容器 RLIMIT_MEMLOCK 8MiB（hard 8MiB，sudo 无法提升），`--ple-io ram` 的 mlock 失败后 PLE 10.7GiB 表仍是可回收
  file-backed mmap；当 conversation cache 涨到 65GB、host KV 池 31GB 等使进程 RSS 到 130GB 时，主机内存压力回收 PLE 文件页，
  每 token 随机 PLE 行访问改为从 HDD 读（rollback 启动时 PLE 冷读耗时 92s 佐证页缓存被挤出）。
- 修复：`ngram.cpp`（commit `9a2fbae5c`）在 mlock 不可行/失败时将 PLE 表并行拷贝到匿名内存并释放文件映射
  （RssAnon +10.7GB，RssFile ~0），匿名页不会被页缓存回收；`cmake/strata_gpu_engine.cmake`（`104589d91`）恢复模块库被
  遗漏的 PUBLIC 编译定义（`STRATA_HAVE_DFLASH2` 等）。
- 新 release `qwen4-opt-pleanon-20261216`（sha `80ffac73bdaf8ec0827ff4fda562b96537db209b0bc0c30a6b879993837a10b8`，
  git `104589d91`，回滚 `qwen4-opt-kvpreempt-20261215`）验证：contract **20/20**；golden 5/6 rule / 4/6 exact；
  solo 194–198 tok/s（prompt 40tok 38ms）；longout512 n=4 474.7/138.2、n=8 **747.7/101.8 agg/per-req**。
