# 引擎性能对比存档（engine-bench）

用途：把每次生产引擎切换/优化前后的**原始测量 JSON、标准化指标、对比表**按统一格式存档，
方便后面直接画折线图、柱状图、并发/上下文曲线，不必再从日志里手工抠数。

首个存档对应 2026-12-15 的引擎发布切换：

- `qwen4-opt-p7` → `qwen4-dec-d0f75a3f6`（解耦基线验证，完整对比报告见本目录 `clean_compare_20261215_p7_vs_dec.md`）
- `qwen4-dec-d0f75a3f6` → `qwen4-opt-kvpreempt-20261215`（本轮 TTFT 抢占 / KV 修复 / 8 槽并发优化，报告：`../OPT-ENGINE-2026-12-15.md`）

## 文件结构

```
docs/reports/engine-bench/
├── README.md                              # 本文件：数据字典、用法、更新流程
├── releases.csv                           # 版本/发布/配置元数据（每行一个 release 或 AB 变体）
├── metrics_long.csv                       # 标准化长表（所有版本、所有指标，1144 行）
├── compare_20261215_dec_vs_opt.csv        # 本轮新旧生产版对比（宽表，适合直接做柱图）
├── compare_20261215_dec_vs_opt.md         # 同上，人读版
├── compare_20261215_p7_vs_dec.csv/.md     # 上一轮解耦基线对比
├── clean_compare_20261215_p7_vs_dec.md    # 上一轮完整报告副本
├── build_archive.py                       # 由 raw/ 重建 CSV + manifest 的脚本
├── manifest.json                          # raw 文件来源/大小/sha256 + 生成产物 sha256
├── raw/
│   ├── qwen4-opt-p7/                      # 清零流量 clean_old 原始 JSON
│   ├── qwen4-dec-d0f75a3f6/               # 清零流量 clean_new 原始 JSON
│   ├── ab_qwen4-dec-d0f75a3f6_newprofile/ # 旧引擎二进制 + 新 profile 的 A/B 原始 JSON
│   └── qwen4-opt-kvpreempt-20261215/      # 新生产版最终套件原始 JSON + contract log
└── logs/                                  # 对应套件日志（clean/opt/preempt/cache/decode/contract）
```

## 数据字典

### `releases.csv`

| 列 | 含义 |
|---|---|
| `release_id` | 存档内唯一键，也对应 `raw/<release_id>/` 目录 |
| `release` | 发布目录/版本短名（AB 变体加 `+newprofile` 标明） |
| `kind` | `production`（生产 release）或 `ab_variant`（同配置 A/B 变体，仅用于隔离引擎/配置影响） |
| `date_cst` | 北京时间日期 |
| `engine_version` | 引擎 `/v1/status` 上报版本 |
| `strata_sha256` / `git_sha` / `branch` | 二进制 sha256、源码提交、分支 |
| `profile_batch` / `profile_batch_groups` | 引擎批槽数与流水组数 |
| `profile_cache_mib` / `profile_cache_slots` / `profile_cache_min_tokens` | 会话缓存参数 |
| `notes` | 测试条件/备注 |

### `metrics_long.csv`

长表（tidy），**一图一行**。所有指标统一用数值 `value` + `unit`，布尔值用 1/0 + `unit=bool`。

| 列 | 含义 |
|---|---|
| `release_id` / `release` / `kind` / `date_cst` / `engine_version` / `strata_sha256` / `git_sha` | 归属版本（方便 join `releases.csv`） |
| `benchmark` | 测试类别：`solo`、`quality`、`concurrency_160tok`、`decode_steady`、`long_context`、`long_decode`、`concurrent_long`、`mixed`、`preempt`、`cache`、`contract` |
| `series` | 图/子基准：如 `160tok_concurrency`、`512tok`、`long_context`、`long_short_requests`、`preempt_shorts`、`cache_siblings_9401tok` 等 |
| `metric` | 指标名：`ttft_s`、`agg_tok_s`、`per_req_tok_s_avg`、`long_ttft_s`、`short0_ttft_s`、`cached_tokens`、`needle_pass`、`ttft_s` 等 |
| `aggregation` | `value` / `median` / `min` / `max` / `count` / `sample` / `before` / `after` 等 |
| `x_name` / `x_value` / `x_value_num` | 横轴维度，如 `concurrency`、`tier_k`、`case`、`repeat`、`turn_idx`、`sibling_idx`；`x_value_num` 为可解析时的数值副本（画图直接用它排序/当横轴） |
| `value` / `unit` | 数值与单位：`s`、`tok/s`、`tokens`、`GiB`、`MiB`、`bool`、`count`、`ratio`、`bytes` |
| `source_file` | 相对本目录的原始 JSON 路径 |
| `notes` | 口径/样本序号说明（如 `short_idx=0`、`gpu_index_local=0`） |

常用筛选：

- `benchmark=long_context, series=long_short_requests`：长 prefill 期间短请求 TTFT（按 `x_value=tier_k`，`metric=short0_ttft_s/short1_ttft_s`）。
- `benchmark=decode_steady, series=512tok, metric=agg_tok_s`：稳态并发 decode 聚合吞吐（`x_value=concurrency`）。
- `benchmark=concurrency_160tok, series=160tok_concurrency, metric=agg_tok_s`：160-token 短并发阶梯（注意原始文档已标注较高抖动）。
- `benchmark=preempt, series=preempt_shorts`：BYIELD 探针短请求 TTFT（`x_value=case:shortN`）。
- `benchmark=cache`：缓存命中、TTFT、驱逐、parked 字节数、内存/VRAM。
- `kind=production` 过滤掉 AB 变体，画“生产版本演进”曲线时建议默认加这个过滤。
- 注意 `qwen4-opt-kvpreempt-20261215` 的 `long_context` 只测了 64K/128K；完整的 8K–512K 曲线在 `qwen4-opt-p7` / `qwen4-dec-d0f75a3f6` 基线里。

### `compare_*.csv`

宽表，一行一个对比项：

`metric_id, metric_label, unit, left_release_id, left_release, left_engine_version, left_value, right_release_id, right_release, right_engine_version, right_value, delta_abs, delta_pct, notes`

- `delta_abs = right - left`；`delta_pct = (right-left)/left*100`；任一侧未测则留空。
- 每行带 `left_release_id` / `right_release_id`，因为共享前缀缓存等条目左侧来自
  `ab_qwen4-dec-d0f75a3f6_newprofile`（旧二进制 + 新 profile），已在列中明确区分。
- `compare_20261215_dec_vs_opt.md` 内已注明“BYIELD 探针旧生产无此能力”，左侧留 `—`。

## 画图示例（pandas）

```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("docs/reports/engine-bench/metrics_long.csv")

# 1) 稳态 decode 吞吐随并发（仅生产版本）
d = df[(df.kind == "production") & (df.benchmark == "decode_steady") &
       (df.series == "512tok") & (df.metric == "agg_tok_s")]
print(d.pivot_table(index="x_value_num", columns="release", values="value"))

# 2) 160-token 并发阶梯对比（p7 vs dec）
d = df[(df.benchmark == "concurrency_160tok") &
       (df.series == "160tok_concurrency") & (df.metric == "agg_tok_s")]
for rel, g in d.groupby("release"):
    g = g.sort_values("x_value_num")
    plt.plot(g["x_value_num"], g["value"], marker="o", label=rel)
plt.xlabel("concurrency"); plt.ylabel("agg tok/s"); plt.legend()

# 3) 长上下文 TTFT / 长 prefill 期间短请求 TTFT
d = df[(df.benchmark == "long_context") & (df.series == "long_context")]
# 长请求 TTFT
p = d[d.metric == "long_ttft_s"]
print(p.pivot_table(index="x_value_num", columns="release", values="value"))
# 长 prefill 期间短请求（按 tier + short_idx）
s = df[(df.benchmark == "long_context") & (df.series == "long_short_requests")]
print(s.pivot_table(index="x_value_num", columns=["release", "metric"], values="value"))
```

## 口径与注意事项

- **测试条件**：所有 `clean_*` / `opt` 最终套件均在 2026-12-15 22:xx CST 清零流量窗口（停 `rag-proxy`/`health-watchdog`）测得；
  版本与时间在 `raw/*` 的 `time_utc` 和报告里。
- **原始时间**：raw JSON 的 `time_utc` 是 UTC；`date_cst` 为北京时间 2026-12-15。
- **profile 差异**：
  - `qwen4-opt-p7` / `qwen4-dec-d0f75a3f6`（clean 基线）：`batch 6 / groups 3 / cache 16384MiB / 32 slots / min 512`。
  - `qwen4-opt-kvpreempt-20261215`（本轮生产）：`batch 8 / groups 4 / cache 32768MiB / 64 slots / min 1024`。
  - `ab_qwen4-dec-d0f75a3f6_newprofile` 是旧引擎二进制 + 新 profile，**不是生产 release**，用于把“引擎代码改动”与“profile 配置改动”拆开；画生产曲线时用 `kind=production` 过滤。
- **同步 park 代价**：新配置下在长会话切换后立即重发同 prompt，`long` 套件里的 `prefix_cache_repeat.ttft_s` 为 1.17s/1.428s（含同步 park 63385/130969 tokens 的 ~1.1/1.4s），不是纯重复命中延迟；
  原始日志见 `logs/opt_final_suite.log` 与报告 §2.2。独立重复探针报告值 0.062s 未单独落 JSON（来源 `../OPT-ENGINE-2026-12-15.md` §1.2）。
- **内存/容量**：宿主 `MemAvailable` 受同机其他租户影响；`cache_full.json` 结束时记录 148.21 GiB，缓存 parked 峰值 21.24 GB（十进制），
  `evictions_max=0`。新 profile 的 44 个 ~3.25K 会话保留测试来自 `cache_full.json`（旧二进制+新 profile），本轮未在新二进制上重跑完整 44 轮。
- **短并发波动**：160-token 并发阶梯单次波动大（±10–15%）；`logs/opt_earlier_concurrency.log` 记录了一次调优后较早轮的
  n=1/2/4/6/8/12 = 168.8/264.5/259.0/357.1/393.1/335.7 tok/s，最终套件见 `raw/qwen4-opt-kvpreempt-20261215/concurrency.json`；
  稳态 512-token 数据更稳定，建议作为 decode 并发主图。
- **`vram_free_mib` 数组**：是本地 `nvidia-smi` 三个 GPU 的 free（本部署用 GPU0/1；数组下标不是全局 GPU 号，`notes` 用 `gpu_index_local`）。
- **提交身份**：2026-12-15 用户更正 git 提交身份为 `Sakjijdidji55 <182387746+Sakjijdidji55@users.noreply.github.com>`；引擎分支 5 个提交已重写为此身份（旧提交 `672fa3178`/`ac2206a4f`/`f34f29117`/`d0f75a3f6`/`6f5cbfe5a` → 新 `dceb86a1b`/`5d517dd46`/`d113ac762`/`5fc95f5ea`/`40279723d`），旧 tip 保留远端 tag `orig-engine-decouple-opt-20261215`。`releases.csv` 用新 `git_sha`；不可变 release 目录 `qwen4-dec-d0f75a3f6`/`qwen4-opt-kvpreempt-20261215` 内 `RELEASE.json`/`BUILD.json` 的旧 `git_sha` 为历史记录，代码树完全相同。
- **密钥**：本存档只包含测量 JSON/日志/报告，不含任何 API key、profile/env 备份。
- **原始来源目录**：`/home/cloud/wt/decouple-serve-engine/prod-bench-20261215/`（完整日志与临时文件），
  MinIO 备份：`qwen-3.8-flash/engine-bench-20261215/`。

## 以后如何追加新 release

1. 在清零流量/生产窗口跑同一套 `prod_bench.py` / `opt_probe.py` / `preempt_probe.py` / `cache_probe.py` / `verify_contract.py`，把新 JSON 放入 `raw/<new_release_id>/`（保持现有文件名：`solo.json`、`quality.json`、`concurrency.json`、`long.json`、`long_decode.json`、`concurrent_long.json`、`mixed.json`、`decode_512tok.json`、`preempt.json`、`cache_siblings.json` 等；日志放 `logs/`）。
2. 在 `build_archive.py` 的 `RELEASES` 中加入新 release 元数据，并在 `build_metrics()` 调用对应 extractor；把本 release 与上一版本的对比项加入 `specs`/`specs2`。
3. `cd docs/reports/engine-bench && /usr/bin/python3 build_archive.py` 重建 `releases.csv`、`metrics_long.csv`、`compare_*.csv/md`、`manifest.json`。
4. 更新本 README 的日期/说明；提交到备份分支并备份到 MinIO `qwen-3.8-flash`（见本机 `~/docs/notes/agent-qa.md` 约定）。
