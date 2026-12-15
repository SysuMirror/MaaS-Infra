# 引擎性能优化（2026-12-15）：TTFT 抢占、KV 缓存链修复与 8 槽并发

> 目标：固定现有机器（2×RTX 4090D 24GB，layer-split 19/21）不变，扩大并发、降低 TTFT、优化 KV 缓存命中与并发 decode。
> 生产切换窗口：2026-12-15 22:42–22:55 CST（停 `rag-proxy`/`health-watchdog`，确认零流量后测试；结束后恢复并跑契约）。
> 当前生产 release：`/home/cloud/maas/llm/releases/qwen4-opt-kvpreempt-20261215`（`releases/current` 指向它；
> `strata-qwen4-0.1.61-sha.9c867f2b`，sha256 `9c867f2b240b037c3bad6ab205c21cb7cd9cbaa24736a4db091665b2cb0ad577`；
> 基线为 `qwen4-dec-d0f75a3f6` sha `d268a3b1` / `qwen4-opt-p7` sha `091df444`）。
> 引擎提交：`40279723d`（Sakjijdidji55 身份重写后；原提交 `6f5cbfe5a` 保留 tag `orig-engine-decouple-opt-20261215`；worktree `/home/cloud/wt/decouple-serve-engine`，分支 `feat/decouple-serve-engine`）。
> 原始结果：`/home/cloud/wt/decouple-serve-engine/prod-bench-20261215/opt_20261215/`。

## 1. 改动一览

### 1.1 服务层协作式 prefill 抢占（TTFT，`engine_ipc.py`）

文件：`/home/cloud/maas/llm/adapters/strata_serve/engine_ipc.py`（基于当时主仓未提交版本增量修改；diff
`opt_20261215/engine_ipc_preempt.diff`，改前备份 `prod-bench-20261215/engine_ipc.py.before-preempt-20261215`；新增单测
`maas/llm/adapters/strata_serve/test_preempt_yield.py`）。

- 引擎本来就实现了 `BYIELD <slot>` / `YIELDED <slot> <q>`（读 prompt 到 chunk 边界让出、把已读前缀存进 slot）；
  缺的是服务层调度。此前一个长 prompt 持有 `ctl` 锁直到整个 prefill+admit 完成，短请求 TTFT 被拖到整个长 prefill 时长。
- 新增 `_CtlPriorityLock.shortest_waiter_tokens()` 与 `_control(..., yield_state=...)`：
  - 长 prompt（默认 ≥4096 tokens）在读 prompt 且尚未出 token 时，若有明显更短的请求在等 `ctl`
    （默认 ≤4096 tokens 且 ≤长 prompt 一半），发 `BYIELD <slot>`；引擎在下一个 chunk 边界返回
    `YIELDED <slot> <q>` + `DONE cancel` + `BADM <slot> 0`（solo `GEN` 路径只有 `YIELDED` + `DONE`）。
  - 服务层保留该 slot（`slot_busy=true`，`slot_info.phase="yielded"`），释放 `ctl` 让短请求先跑；
    以剩余 token 数作为优先级重新排队；重新拿到 `ctl` 后对**同一 slot** 重发 `BGEN`，引擎从 slot 里的部分前缀续读。
  - 同时覆盖 solo `GEN` 路径（懒预留空闲 slot 作为 yield park）和 batch `BGEN` 路径。
  - 每请求默认最多让出 4 次（`STRATA_CTL_PREEMPT_MAX_YIELDS`），防止连续短请求饿死长请求；
    `STRATA_CTL_PREEMPT=0` 可一键关闭（重启服务进程生效，不需要回退引擎）。
  - 其他旋钮：`STRATA_CTL_PREEMPT_MIN_PROMPT`（4096）、`STRATA_CTL_PREEMPT_MAX_WAITER`（4096）；
    让出前剩余 ≥2048 tokens（引擎自身要求剩余 > chunk）。
- 单测：`test_preempt_yield.py` 2 项（admit 路径 + solo 路径，模拟协议验证短请求先完成、长请求同 slot 续读、
  `ctl`/slot 清理）通过；真实引擎 `admit` 路径日志确认 `yielded prefill at 14336/31728 ... slot 2`。

### 1.2 KV 组件：layer-split checkpoint 链在 park 时被清空的 bug（命中率/TTFT）

文件：`src/program/generate.cpp`（提交 `40279723d`；身份重写前 `6f5cbfe5a`，树内容相同）。

- 现象（证据）：新配置下 4 个共享 9401-token 长 system prompt 的兄弟对话（`cache_probe.py --siblings-only`），
  第 2–4 个都 `cached_tokens=0`、TTFT 1.09–1.23s；引擎日志每次都出现
  `checkpoint at 9371 unavailable (found=0 stage_parts=0/1 lent_slot=-1); falling back to cold read from token 0`
  （live 日志中也只偶发 `borrowed`）。
- 根因：`park_source`（STRATA_PARK_ASYNC/park_drops）把要移入 parked image 的 checkpoint 从 `cs.stage0` /
  `cs.parts[k]` 压缩删掉后，没有同步压缩 `cs.complete`（按原始位置记录的 complete/rest 标志）。
  `MergeBack` 调 `conversation_checkpoints_merge` 时 `whole/other` 计数对不上，返回 false → `checks.clear()`；
  当前请求的 `resume` 仍指向 9371，但链已被清空 → `c==nullptr` → 冷读。只影响 layer split + `STRATA_PARK_ASYNC=1`
  的主动 park 路径，所以此前只能靠 parked conversation 快照恢复，跨会话共享根/轮次 checkpoint 大量 miss。
- 修复：压缩 `cs.stage0`/`cs.parts` 时记录 `kept_complete`，同步重建 `cs.complete`；merge 后检查链完整保留。
- 验证：
  - 修复后兄弟对话：第 2–4 个 `cached_tokens=9371`（热后 9396）、`prompt 9401 = 9371 reused + 30 read`、
    TTFT 0.375/0.470/0.411s；再访 warm 0.191–0.250s、`cached_tokens=9396`、0 fallback。
  - 独立 64K 冷读+重复：cold TTFT 5.843s，repeat TTFT **0.062s**（cached 63,383/63,388，仅读 5 token）。

### 1.3 KV 缓存容量/保留策略（profile 参数）

`/home/cloud/maas/llm/profiles/qwen4-uncensored.json`（备份 `opt_20261215/qwen4-uncensored.json.bak-before-opt`）：

| 参数 | 旧 | 新 |
|---|---:|---:|
| `--conversation-cache-mib` | 16384 | **32768** |
| `--conversation-cache-slots` | 32 | **64** |
| `--conversation-cache-min-tokens` | 512 | **1024** |

- 动机（线上日志证据）：旧配置 32 槽/16 GiB 下 1 小时内 `evictions` 从 0 涨到 52，几乎每次 park 都驱逐一条；
  大量 538–984 token 的短对话也占满 slot。调大预算/slot，并把 <1024 token 的短请求排除出停车（重读成本 ~0.1–0.2s，
  不值得占 slot）。
- 实测（`cache_probe.py`，44 个 ~3.25K token 的独立对话）：全部 44 个保留，**evictions=0**；含兄弟对话后
  parked=59 条、bytes≈21.6 GB，主机 MemAvailable 仍 ~111 GiB（安全）；重访 14 个对话
  `cached_tokens=3233–3265/3253–3285`，TTFT **0.19–0.27s**（冷读 0.50–1.01s）。

### 1.4 并发 decode：8 槽 + 4 个流水组（profile 参数，引擎未改计算核）

| 参数 | 旧 | 新 |
|---|---:|---:|
| `--batch` | 6 | **8** |
| `--batch-groups` | 3 | **4** |

保持 `--draft dflash2 --spec 8 --layer-split 19` 与 `STRATA_PIPED_DF2=1` 不变，新增 2 个槽位/1 个流水组。
- 加载：8 槽+8 个 DFlash2 slot drafter 均成功；专家 cache 槽位未缩水（CUDA0 4864 / CUDA1 5376）；
  CUDA0 / CUDA1 加载后 `cudaMemGetInfo` 空闲 4844 / 1140 MiB（仍 > `--vram-reserve-mib 700`）。
- 稳态并发 decode（`opt_probe.py`，每请求 512 输出 token，并发 1/4/8）：
  - n=1: 216.2 tok/s（单请求 226.4）；n=4: 318.5 tok/s；**n=8: 513.5 tok/s**（单请求 73.8，最低 67.7；
    TTFT p50/p95 0.544/0.848s）。
  - 同配置前一轮（旧二进制同 profile）：n=6 415.4 tok/s、n=8 516.0 tok/s —— 8 路聚合比 6 路高约 **+24%**，
    单请求 decode 仅从 78.1 降到 73.4–73.8 tok/s。
- 流水线统计（P4_TIMING，8 槽/4 组）：inflight groups 平均 3.0–3.6/4（旧 6 槽 3 组约 2.0/3），
  stage1 busy 75–87%、stage0 68–72%；单窗口 stage0 4.6–5.4ms、stage1 5.6–6.0ms。
- 短请求并发阶梯（`prod_bench.py --mode concurrency`，160 输出 token）波动很大：新配置三次测得
  n=8 393.1 / 330.2 tok/s、n=12 335.7 / 361.7 tok/s，基线 clean_new n=8 355.7 / n=12 416.0 tok/s；
  单次短测不足以证明短 burst 的整体吞吐提升，但 8 槽显著降低排队 TTFT（n=8 p95 0.73–0.97s vs 基线 2.40s；
  n=12 p95 3.39s vs 2.85–2.95s，最后一批仍受 8 槽上限限制）。稳态 512-token 结果更可靠。
- 遗留瓶颈：窗口间仍有 ~4–5ms gap（主要等 DFlash2 草稿/阶段调度），stage1 略慢于 stage0；
  可继续试 `STRATA_PIPED_DF2_RPG`、草稿深度、layer-split/drafter 配比，但需单独 A/B。

## 2. 关键实测数据（清零流量窗口）

### 2.1 长 prefill 期间短请求 TTFT（BYIELD 生效）

`preempt_probe.py`：t=0 提交长 prompt，t=0.3s 提交短请求（算术题，校验答案）；admit 模式另有 900-token 后台 decode 占槽。

| 场景 | 长 prompt TTFT | 短请求 TTFT（3 路为 burst） | 短答对 | 长 needle |
|---|---:|---|---|---|
| solo 32K | 3.073 s | **0.174 s** | 1/1 | PASS |
| solo 64K | 7.001 s | **0.906 s** | 1/1 | PASS |
| admit 32K（后台解码占槽） | 2.813 s | **0.214 s** | 1/1 | PASS |
| admit 64K | 5.470 s | **1.492 s** | 1/1 | PASS |
| burst 32K（3 短并发） | 3.870 s | **1.745 / 0.940 / 1.649 s** | 3/3 | PASS |
| burst 64K（3 短并发） | 5.376 s | **1.667 / 1.752 / 1.823 s** | 3/3 | PASS |

对比基线（`clean_new/long.json`，长请求开始后 2.0/2.5s 才到达的 2 个短请求，期间无 BYIELD）：
64K 短请求 TTFT **4.84 / 5.25 s**；128K **13.52 / 13.91 s**；32K **1.31 / 1.72 s**；
512K 曾达 **104 s**（生产日志中 38-token 请求等 99–104s）。
新版本 `prod_bench.py --mode long --tiers 64,128`（同基线场景）：64K 短请求 **1.11 / 0.68 s**，
128K 短请求 **0.42 / 0.94 s**（约 5–32× 降低），needle 均 PASS、2/2 并发短答对。
代价：长请求被抢占后续读增加约 0.3–1.5s（64K solo 7.00s vs 基线 5.96s；128K 15.19s vs 13.69s），
换取短请求从数秒/百秒级降到 ~0.2–1.8s；可通过 `STRATA_CTL_PREEMPT_MAX_YIELDS` / 阈值调节。

### 2.2 前缀/会话缓存与正确性

- 兄弟共享长前缀（9401 tokens，共享前缀 9371/9396）：修复前 0 命中、TTFT 1.09–1.23s；修复后
  cached 9371（热 9396）、TTFT **0.19–0.47s**（热 0.19–0.25s）。
- 独立 64K 重复：TTFT **0.062s**，cached 63,383。
- 注意：`long` 套件里紧接长请求的 64K/128K `prefix_cache_repeat` TTFT 为 1.17/1.43s（基线 0.18/0.16s），
  日志显示原因是先前长 conversation 在切换时被同步 park（64K park 1.11s，`parked 63385 tokens in 1111.5 ms`）
  计入该请求的 `prompt_ms`；纯重复（无待 park 的长 live/slot）仍 0.06s。这是下一步可优化的热点（异步 park）。

### 2.3 回归门禁

| 项 | 基线 clean_new | 本次最终 |
|---|---|---|
| Solo 引擎 decode tok/s（320 tok，3 次中位） | 462.9 | 460.0（−0.6%，噪声内） |
| Solo TTFT 中位 | 0.132 s | 0.119 s |
| Golden 6 条（thinking off，greedy） | 规则 5/6，逐字 4/6 | 规则 5/6，逐字 4/6（一致） |
| Needle 64K / 128K | PASS / PASS | PASS / PASS |
| 并发短答对 | 2/2 | 2/2 |
| `verify_contract.py` | 20/20 | **20/20**（`opt_20261215/verify_contract_final.log`） |
| 峰值停车占用 / 内存 | ~16 GiB 预算、常驱逐 | 59 条 / 21.6 GB，0 驱逐；MemAvailable ~111 GiB |
| GPU 空闲（nvidia-smi） | GPU0 4.3GB / GPU1 2.4GB | GPU0 2.9GB / GPU1 0.57GB（CUDA 内部 4.8/1.14GiB，>700MiB reserve） |

## 3. 部署/回滚

- 新 release：`/home/cloud/maas/llm/releases/qwen4-opt-kvpreempt-20261215`（不可变目录，chmod 555，
  `strata` sha `9c867f2b...`，`strata-vision` 同基线）。
- Profile 备份：`opt_20261215/qwen4-uncensored.json.bak-before-opt`（含密钥，未上传；chmod 600）。
- Python adapter 备份：`prod-bench-20261215/engine_ipc.py.before-preempt-20261215`（diff 为我们的改动）。
- 回滚引擎：`ln -sfn /home/cloud/maas/llm/releases/qwen4-dec-d0f75a3f6 /home/cloud/maas/llm/releases/current && supervisorctl -c /home/cloud/deploy/supervisord.conf restart strata-a`
  （新 Python 抢占代码可配合旧引擎工作；如需同时关闭抢占：`active-a.env` 加 `STRATA_CTL_PREEMPT=0` 后重启）。
- 回滚配置：从备份恢复 profile（注意保留 `--batch 8 --batch-groups 4` 或改回 `6/3`）。
- 服务状态：`strata-a` / `rag-proxy` / `health-watchdog` 均 RUNNING，公网网关 20/20 契约通过，live 请求 200。

## 4. 后续建议（未在本轮实施）

1. **异步/后台 park**：把切换会话时的 `park_current`/`park_slot`（4K~0.1s、64K~1.1s、128K 1.4s）移出 `prompt_ms`
   关键路径或与 prefill 重叠；可同时消除 long-tier 重复请求的 1.1s 现象及长会话切换首 token 延迟。
2. **K/V 快照恢复加速**：修好 checkpoint 后恢复 ~70–80ms/9.4K；100K 级 restore 仍 ~0.3s（见 live 日志）；可研究
   快照 K/V 零拷贝/直接按 paged block 引用恢复（现已有 `qsa_kv_paged_*` 与 `prefix_share`，但未接 snapshot）。
3. **Decode 流水线 gap**：P4 显示窗口间仍有 4–5ms 空洞；试 `STRATA_PIPED_DF2_RPG`、分组粒度、DFlash2 草稿深度
   以及 stage 负载（drafter 目前在 CUDA0，stage1 21 层 5.6–6.0ms / stage0 19 层+draft 4.6–5.4ms）。
4. **Prefill 内核**：GDN/HC/QSA 仍占 long prefill 大头（已有报告）；长上下文 512K prefill ~5.2K tok/s 未被本轮改动。
5. **缓存指标导出**：目前只有日志行，没有 hit/miss/eviction/restore 计数器到 `/v1/status`，建议补上便于持续评估。

## 5. 产物

- 机器可读对比存档（方便后续做图）：`/home/cloud/docs/reports/engine-bench/`
  - `README.md`（数据字典/画图示例）、`releases.csv`、`metrics_long.csv`（长表 1144 行，含 3 个生产版本 + 1 个 AB 变体）、
    `compare_20261215_dec_vs_opt.csv/.md`、`compare_20261215_p7_vs_dec.csv/.md`、`raw/`（27 个原始 JSON）、`logs/`、`manifest.json`。
- 原始数据/日志：`/home/cloud/wt/decouple-serve-engine/prod-bench-20261215/opt_20261215/`
  - `preempt_final.json` / `.log`、`cache_siblings_after_fix.json` / `.log`、`cache.json` / `cache_probe.log`、
    `decode.json` / `opt_probe.log`、`final_long.json`、`final_concurrency.json`、`final_decode.json`、
    `final_solo.json`、`final_quality.json`、`verify_contract_final.log`、`engine_ipc_preempt.diff`、
    `engine_kv_merge_fix.patch`、`qwen4-uncensored.json.bak-before-opt`（敏感，不入 MinIO/git）。
- 引擎代码改动：worktree `/home/cloud/wt/decouple-serve-engine` 提交 `40279723d`（Sakjijdidji55 身份；身份重写前旧提交 `672fa3178`/`ac2206a4f`/`f34f29117`/`d0f75a3f6`/`6f5cbfe5a`，旧 tip 保留 tag `orig-engine-decouple-opt-20261215`；不可变 release 元数据中的旧 `git_sha` 指向同一代码树）；
  Python 改动在主仓工作区未提交（避免混入主仓其他会话改动），diff 见上。
- 已备份 MinIO：`qwen-3.8-flash/opt-20261215/`（报告 + 非敏感数据/日志/diff/发布元数据；不含 profile/env 备份）。
