# Concurrent decode optimization — stage records (2026-12-15 / 2026-12-16 CST)

Benchmark: `decode_bench.py` (direct :8093, temperature 0.1, unique prompts with salt, no thinking).
- `short`: test-page-like short prompt, max_tokens=160 (completions often stop at ~120–160).
- `longout`: prompt asking for an 8-section long article, max_tokens=512 (all completions 512).
Engine log slice for each level is stored inside the JSON files; P4 timing is in the log slice.

## Stage 0 — production baseline (release qwen4-opt-kvpreempt-20261215, `--batch 8 --batch-groups 4`)
Profile sha256 `6db18b7f...`, backup `qwen4-uncensored.json.bak-before-groups2`.
Live-traffic baseline: `baseline_groups4_direct.json`; clean zero-traffic baseline:
`clean_baseline_groups4_short160.json`, `clean_baseline_groups4_longout512.json`.

| workload | n=1 agg / per-req | n=2 agg / per-req | n=4 agg / per-req | n=6 agg / per-req | n=8 agg / per-req |
|---|---:|---:|---:|---:|---:|
| short 160 tok | 211.4* / 211.4 | 198.1 / 118.8 | 223.9 / 67.7 | 291.4 / 59.7 | 359.9 / 57.2 |
| longout 512 tok | 203.4 / 203.4 | 248.0 / 129.8 | 241.4 / 63.7 | 348.3 / 62.9 | 437.3 / 59.9 |

(*first request after restart had TTFT 0.506 s; longout n=1 203.4.)
Engine view (longout n=8): 1328 group-steps, 4087 rows in 9217 ms = **443.4 rows/s**, DFlash2 1473/7931 proposals kept (18.6%);
stage0 5.44 ms/window, stage1 6.12 ms/window, busy 78%/88%, inflight groups 3.58/4.
Why n=4 is low: adapter slot picker spreads 4 requests across 4 groups (slots 0,2,4,6), so each window has 1 slot
(1 base + 7 low-acceptance drafts) = 1.57 tokens/window; n=8 packs 2 slots/group (2 base + 6 drafts) = 3.11 tokens/window.

## Stage 1 — `--batch-groups 2` (2 groups × 4 slots; profile only, no rebuild)
Config: `--batch 8 --batch-groups 2`, rest unchanged (kv-resident auto=20520 cells, expert cache 100% resident).
Zero-traffic run: `clean_groups2_direct_short160.json`, `clean_groups2_direct_longout512.json`.
Deployed and verified: `verify_contract.py` **20/20**, verified 2026-12-15 23:57 CST (refreshed engine load ~18 s warm).

| workload | n=1 agg / per-req | n=2 agg / per-req | n=4 agg / per-req | n=6 agg / per-req | n=8 agg / per-req |
|---|---:|---:|---:|---:|---:|
| short 160 tok | 190.4 / 190.4 | 211.7 / 118.8 | 316.1 / 102.4 | 361.6 / 82.6 | 410.8 / 71.2 |
| longout 512 tok | 204.1 / 204.1 | 245.1 / 128.1 | 414.9 / 113.9 | 510.0 / 99.1 | 606.2 / 85.0 |

Changes vs stage 0 (clean baseline):
- short160: n=4 agg +41% / per-req +51%; n=6 +24%; n=8 +14% / per-req +24%.
- longout512: n=4 agg +72% / per-req +79%; n=6 +46%; n=8 +39% / per-req +42%.
- n=1 / n=2 unchanged (solo / 2-group behavior).

Engine view (longout n=8): 729 group-steps, 4087 rows in 6555 ms = **623.5 rows/s**, DFlash2 1233/2949 kept (41.8% —
one draft per slot, 4 slots/group => 4 base + 4 draft rows per 8-row window = 5.61 tokens/window);
stage0 5.93 ms, stage1 6.37 ms, busy **66% / 71%**, inflight groups avg 1.53/2.
Remaining bottleneck: only 2 groups, so each group's next window waits for its DFlash2 draft + commit; stages idle ~30%.
Next candidates: lower `--kv-resident` to free per-slot session VRAM and add more groups (batch 16/groups 4 → 4 groups of 4),
and/or shorten the draft critical path.

## Stage 2 — `--kv-resident 8192` (VRAM headroom probe; batch8/groups2)
Backup: `qwen4-uncensored.json.bak-groups2-kv20520`; results: `kv8192_groups2_short160.json`, `kv8192_groups2_longout512.json`.
- Slot sessions shrink 0.64/0.94 → 0.59/0.86 GiB (CUDA0/CUDA1); expert cache stays 100% resident (4864/5376);
  free VRAM after load 5328/1840 MiB (was 4878/1174).
- short160 n=8: 421.1 agg / 69.7 per-req; longout512 n=8: 597.3 / 83.7 (same as kv20520 606 / 85, noise).
- 32K needle: prompt 30,660, TTFT 2.911 s, needle PASS (baseline 2.808 s; within noise);
  8K needle TTFT 0.912 s PASS. No long-context regression at 32K.
- Note: per-slot VRAM is dominated by QSA indexer `pooled` state (max_cells/4 × idx_dim × 4B ≈ 134 MB per QSA layer),
  not the streaming KV pool, so kv-resident alone cannot free enough for batch 12/16.

## Stage 3 — discarded experiments (recorded for reference)
| experiment | result | why rejected |
|---|---|---|
| `STRATA_PIPED_DF2_MAX_DRAFTS=1` (drafts7) | n=8 unchanged (740 steps, 4087 rows); n=4 longout 350.7 vs 405.3 | `PmtpPollDraft` ignores ndraft_ (`sl.n_drafts=kDrafts`), zero-draft rows still verified; no gain |
| `--batch 9 --batch-groups 3` (GS=3, drafts7) | n=8 longout 491.0; n=4 274.3; n=9 559.9 agg | fewer base rows per 8-row window (3 base + 5 low-yield draft rows); row efficiency drops |
| `--batch 12 --batch-groups 3` (split19, kv8192, drafts7) | start failed: CUDA1 expert cache shrank to 4407/5376 (91%) and DFlash2 draft head did not fit | VRAM exhaustion; dropped |
| `--batch 12 --batch-groups 3` (split20, kv8192, no-draft+self-commit) | loads 100% resident (free 1034/656 MiB), n=8 longout 579.4 (spread) / 726.0 (adapter packing); n=12 742.6–745.4; n=4 329.7/362.7 | n=4/8 slower than batch8 g2; only 12-concurrency capacity, same aggregate; dropped for now |
| adapter slot packing (`_pick_slot_locked` fullest-group) | with batch12: n=8 726 vs 742 (batch8 spread); n=4 363 vs 427 | packing 4 slots into one group at n=4 loses pipeline overlap; reverted (`engine_ipc.py.bak-before-slot-pack`) |
| P4 trace (`STRATA_P4_TRACE`) | 2-group drafts config: stage0 idle ~3ms dragging after stage1 done = verdict + commit + DFlash2 draft GPU work | led to eliminating batch drafts (Stage 4) |

## Stage 4 — piped batch without DFlash2 drafts (`STRATA_PIPED_DF2=0`) + self-commit (`STRATA_BATCH_SELF_COMMIT=1`)
Rationale: 8-row windows with 4 slots/group spent 4 rows on base tokens (100% yield) and 4 rows on DFlash2 drafts
(~42% yield at depth 1) and paid a ~2.6 ms draft/commit critical path per group window (stage busy only 66/71%).
No-draft piped windows keep 4 base rows (guaranteed tokens), shrink window GPU time (8-row 6.4 ms → 4-row 4.8 ms),
and `STRATA_BATCH_SELF_COMMIT=1` lets one-row-per-slot windows keep their rows (no separate commit graph).
Results with batch8/groups2/split19/kv8192 (`nodf2_*`, `sc1_*`):
- no-draft: longout n=8 **667.0 agg / 90.9 per-req** (vs 606.2 / 85.0 with drafts); short160 warm n=8 **519.9 / 84.0** (vs 410.8 / 71.2).
- + self-commit=1: longout n=8 **704.3 / 96.6**; short n=8 **526.1 / 87.6**; n=4 longout 401.8.
- engine log: stage0 win 3.75 ms, stage1 4.78 ms, busy 68%/87% (no draft wait); solo path keeps DFlash2 (n=1 512-tok ~188–204 tok/s).

## Stage 5 — balanced `--layer-split 20` (with Stage 4 config) [DEPLOYED]
Layer split 20/20 balances compute and QSA-layer session memory (0.73 GiB/slot on both cards;
expert cache 5120 slots each, 100% resident; free VRAM 4018/3640 MiB). Results: `ls20_sc1_g2_*.json`.
- longout512 n=4 427.0 / n=8 **742.7 agg, 101.3 per-req** (vs split19 401.8 / 704.3).
- short160 n=4 347.2 / n=8 **582.3 agg, 93.6 per-req** (vs split19 317.0 / 526.1).
- `/usr/bin/python3 /home/cloud/tools/verify_contract.py`: **20/20**.
- golden 6 (greedy): rule 5/6, exact 4/6 (same as baseline); 8K/32K needle PASS (TTFT 0.79 s / 2.70 s).

## Stage 6 — final clean benchmark of deployed config [DEPLOYED 2026-12-16 00:15 CST]
Config: `--batch 8 --batch-groups 2 --layer-split 20 --kv-resident 8192` + env
`STRATA_PIPED_DF2=0`, `STRATA_BATCH_SELF_COMMIT=1`; adapter slot picker unchanged (spreads across 2 groups: 2+2 at n=4, 4+4 at n=8).
Files: `final_g2_s20_sc1_short160.json`, `final_g2_s20_sc1_longout512.json`, `final_quality_golden.json`.

| workload | n=1 agg / per-req | n=2 agg / per-req | n=4 agg / per-req | n=6 agg / per-req | n=8 agg / per-req |
|---|---:|---:|---:|---:|---:|
| short 160 tok | 183.5* / 183.5 | 252.8 / 148.1 | 397.3 / 119.8 | 473.0 / 100.6 | 551.0 / 90.4 |
| longout 512 tok | 196.3 / 196.3 | 290.4 / 154.6 | 491.5 / 131.4 | 636.4 / 115.6 | 753.4 / 103.4 |

(*solo first request after restart had TTFT 0.554 s; solo remains ~183–204 tok/s.)
vs Stage 0 baseline (clean):
- short160: n=4 +77% agg / +77% per-req; n=6 +62%; n=8 **+53% agg / +58% per-req**.
- longout512: n=4 **+104%** agg / per-req; n=6 +83%; n=8 **+72% agg / +73% per-req**.
- n=2 +17–28%; n=1 solo unchanged within noise.
- 32K needle TTFT 2.70 s PASS; 8K needle TTFT 0.79 s PASS; contract 20/20; golden 5/6 rule, 4/6 exact (baseline parity).
Production: profile sha256 differs from backup only in the 5 fields above; engine binary unchanged (`qwen4-opt-kvpreempt-20261215`).
Rollback: `cp qwen4-uncensored.json.bak-before-groups2 /home/cloud/maas/llm/profiles/qwen4-uncensored.json` + restart strata-a.

## Stage 7 — layer-split tuning & admission-concurrency trial (2026-12-16 00:20 CST) [DEPLOYED split=22]
- `--layer-split 22` (CUDA0 22 layers / CUDA1 18; 5 QSA layers each; expert cache 5632/4608 slots, 100% resident;
  free VRAM 2996/4664 MiB). Files: `ls22_short160.json`, `ls22_longout512.json`, `ls22_solo_longout512.json`.
  - longout512 n=8: **756.1 agg / 103.1 per-req** (split20: 753.4 / 103.4); n=4: 505.0 / 141.0 (split20 491.5 / 131.4).
  - short160 n=8: 560.1 / 88.9 (split20 551.0 / 90.4); n=4 per-req 117.8 (split20 119.8; wall muted by first-run TTFT 1.0s).
  - stage balance: s0 win 4.35 ms / s1 4.24 ms (split20 3.97 / 4.53) → balanced; engine rows/s 772 (same as split20 775).
  - solo: n=1 512-tok 200.4 tok/s (T=0.1) / 201.8 (T=0.0); n=2 322.7 agg / 171.4 per-req (vs 290.4 with split20 run).
  - 32K needle: prompt 31,725, TTFT 2.862 s, needle PASS; contract **20/20**; golden 5/6 rule, 4/6 exact (baseline parity).
- `--layer-split 23`: n=8 longout 726.3, n=4 428.3 → worse than 22 (stage overshoot), rejected.
- `STRATA_PIPED_CONCURRENT_MIN=0` (short prompt reads beside decode): short n=8 496.1 agg, longout n=8 733.7, TTFT higher
  (0.47/0.86 vs 0.40/0.70) → rejected, restored to 512.
- Live-traffic note: a temp=0 benchmark run during production traffic (`ls22_t0_longout512_n8.json`) was contaminated by a
  6,260-token live request; recorded but not used for comparisons.
- Deployed profile at 00:15–00:25 CST: `--batch 8 --batch-groups 2 --layer-split 22 --kv-resident 8192`,
  `STRATA_PIPED_DF2=0`, `STRATA_BATCH_SELF_COMMIT=1`; backup `final_profile_deployed.json.bak` (chmod 600, contains key — not uploaded).

## Stage 8 — long-context decode verification + gateway long queue
- 32K haystack + "list 1..120" (old long_decode prompt), greedy:
  - deployed split22/kv8192: client 447.2/435.0 tok/s (engine log 435.7/424.6) on repeated run;
  - split22/kv auto: client 395.5/423.6; split19/kv auto: client 440.0/511.2 (same config run-to-run variance ±15%);
  - old baseline recorded 502 client / 488 engine; no consistent regression attributable to split22/kv8192 (variance dominated).
    Retained split22 + kv-resident 8192 (frees ~1.1 GB VRAM; 32K needle TTFT 2.86 s, PASS).
- Gateway `config.json` `long_ctx_max_queue 8→16` (long_ctx_max stays 2; max_wait 90 s), backup `config.json.bak-before-longq`;
  rag-proxy restarted (~2 s), verify_contract 20/20. 16 concurrent long prompts in test page now queue instead of fast-503
  (previous 16-long run: 10 ok / 6 × 503 overloaded_long_context).

## Stage 9 — prefill chunk `1024 → 6144` [DEPLOYED 2026-12-16 01:28 CST]
Context: test-page 4 concurrent long prompts (each ~29.8K tokens, unique salt) showed serialized prefill ~10–11k tok/s
per request: wall 13.05 s, fourth request waited ~11 s for TTFT.  Goal: faster prefill throughput (TTFT physical floor
is total prompt tokens / prefill tok/s).
A/B on a temporary :8094 server (same profile/env, 4×29,801-token salted haystack prompts, max_tokens 16):
| `--prefill` chunk | 4×30K wall | per-request prefill (s) | prefill tok/s | expert cache | free VRAM CUDA0/1 |
|---:|---:|---|---:|---|---|
| 1024 (baseline) | 13.048 s | 2.737 / 2.741 / 2.809 / 2.947 | 10.1–10.9k | 5632/4608 (100%) | 2996 / 4664 MiB |
| 2048 | 11.768 s (-10%) | 2.417–2.651 | 11.2–12.3k | 5632/4608 | 2794 / 4462 MiB |
| 4096 | 11.230 s (-14%) | 2.309–2.499 | 11.9–12.9k | 5632/4608 | 2256 / 3924 MiB |
| **6144 (deployed)** | **10.868 s (-17%)** | **2.259–2.349** | **12.7–13.2k** | 5632/4608 | 1652 / 3320 MiB |
- 3K-token prompt: 3017 tok in 365 ms (8.26k tok/s) vs production 2962 tok in 439 ms (6.75k tok/s), ~17% faster.
- 8192 was previously rejected (expert cache shrank to 4846/4540 = 92%, decode slower). 6144 keeps 100% residency.
- Production validation after config-only deploy (`--prefill 6144`, binary unchanged sha `9c867f2b`; backup
  `final_profile_before_prefill6144.json.bak` chmod 600):
  - 4×29.8K concurrent on :8093: wall 11.263 s; prefill 2.222 / 2.461 / 2.466 / 2.434 s (12.1–13.4k tok/s); all answers
    contain the salted needle (`NEEDLE-...`).
  - golden 6 prompts: rules 5/6, exact 4/6 (baseline parity); `verify_contract.py` 20/20.
  - decode check :8093 longout512: n=4 agg 444.8 / 134.0 per-req; n=8 agg 740.5 / 102.0 per-req (stage 7: 505/141,
    756/103; host psi cpu 0.196 at test time; chunk change does not alter decode paths).
- Rejected: layer-major prefill (`STRATA_PREFILL_LAYER_MAJOR=1`, `STRATA_PREFILL_LM_TOKENS=16384`) with DFlash2 taps
  suspended for non-drafting batch admissions: BGEN 29.8K read took ~5.5 s (5.2–5.4k tok/s), 4×30K wall 21.36 s —
  much slower than chunk-major. Source edits reverted; no binary deployed.
- Additional rejected config trials at chunk 6144 (temp :8094, production restored unchanged):
  - `STRATA_DF2_STAGE=first` removed (DFlash2 on last stage CUDA1): free VRAM 2194/2778 (vs 1652/3320);
    4×29.8K wall 11.055 s (12.2–13.1k tok/s), decode longout512 n=1 190.6 / n=4 456.9 / n=8 753.1 —
    within noise of the current config; kept `first` (tested behavior, no clear gain).
  - DF2 last + `--prefill 8192`: expert cache shrank to 5002/4296 (not 100% resident), wall 11.29 s (11.97–12.67k
    tok/s) — rejected.
  - `--layer-split 20` at chunk 6144: free VRAM 2674/2296, 4×29.8K wall 10.668 s (12.2–13.2k tok/s, ~2% better)
    but decode longout512 n=4 407.8/124.5 and n=8 713.1/98.8 (vs split22 444.8/134.0 and 740.5/102.0) — kept split22.
  - `STRATA_PF_FUSED_NT=256`: 4×29.8K wall 11.08 s (12.3–12.9k tok/s), no gain over the tile-128 default — rejected.

## Stage 10 — immutable release `qwen4-opt-decouple-20261216` [DEPLOYED 2026-12-16 01:47 CST]
- New release: `/home/cloud/maas/llm/releases/qwen4-opt-decouple-20261216`, binary sha256
  `8817319e5cab8c992572ad1647927bcb74e88fa4d185499ca0c469a3bab8152c` (132,080,584 B), git_sha `224b08a1c`
  (branch `feat/decouple-serve-engine`). Rollback: `qwen4-opt-kvpreempt-20261215` (sha `9c867f2b`).
- Content: DEC-3 extractions (`session_io`, `checkpoints`, `parking` ParkConversation + ParkSlot, `prefill_windows`);
  CMake split into 34 per-module STATIC libs + 42 whole-archive smoke binaries (`strata-mod-*`); architecture doc;
  config `--prefill 6144` already active. Behavior-preserving refactor; no compute/kernel changes.
- Pre-deploy validation with the release binary on temp :8094 (same profile/env): golden 5/6 rule, 4/6 exact;
  4×29.8K wall 10.806 s, prefill 2.242/2.317/2.293/2.275 s (12.86–13.29k tok/s); 17,897-token second turn reused
  12,288 tokens from the conversation cache (restore path exercised).
- Deployed production :8093: `/health` engine sha `8817319e`; `verify_contract.py` **20/20**; golden rules 5/6,
  exact 4/6; longout512 decode n=4 agg 476.3 / 137.4 per-req, n=8 agg 731.9 / 99.9 per-req (old release at
  chunk6144: 444.8/134.0 and 740.5/102.0 — same within host-load noise).

## Stage 11 — 降速事故：PLE 表被页缓存回收（2026-12-16 02:22 CST 修复上线）
- 现象：`qwen4-opt-decouple-20261216`（sha `8817319e`）运行数小时后（约 02:10 UTC / 10:10 CST）变慢：
  solo 160tok 从 ~196 降到 38–86 tok/s；prompt 40 tokens 从 38ms 涨到 186–816ms；pipelined batch 59.7 rows/s
  （应 ~750）；P4 s0 win 2.97ms / s1 win 10.82ms、cycle 329ms、gap 326ms、launch 13ms；GPU 时钟正常（P2 2685/2730MHz），
  无 OOM/swap；engine RSS 130GB（conversation cache 65GB + PLE 10.7GB file mapping + 等）。
- 立即回滚到 `qwen4-opt-kvpreempt-20261215`（sha `9c867f2b`）后速度恢复：solo 196 / n4 500.8 / n8 726.8 agg（100.7/req）。
- 根因：容器 RLIMIT_MEMLOCK 仅 8 MiB（hard 8 MiB，`sudo prlimit` 也 EPERM），`--ple-io ram` 的 `mlock` 失败后 10.7 GiB PLE 表
  仍是**可回收的 file-backed mmap**（旧版日志 "not locked ... pages faulted in but reclaimable"）。进程 RSS 随 64GB conversation
  cache / 31GB host KV 池上涨后，主机内存压力把 PLE 文件页回收；每个 token 的随机 PLE 行访问回落到 HDD，GPU 窗口被主机
  PLE gather 拖住（同时 host 侧 PLE 加载也可能变慢）。回滚时新进程启动 PLE 表从冷 HDD 加载耗时 92s（页缓存被挤出）佐证。
- 修复（commit `9a2fbae5c`）：`src/kernels/ngram.cpp` 在 POSIX `--ple-io ram` 下，若 RLIMIT 判定 mlock 不可能成功（或 mlock 被拒），
  将表并行 `memcpy` 到 `MAP_PRIVATE|MAP_ANONYMOUS` 匿名内存并释放 file mapping（`RssAnon +10.7GiB / RssFile -10.7GiB`）；
  mlock 可用的机器仍走原锁定路径；启动 PLE 从热页缓存 1.4s（复制 0.6s）。同时修 CMake（`104589d91`）把旧聚合 target 的
  PUBLIC 编译定义（`STRATA_HAVE_DFLASH2` / `STRATA_NATIVE_EXPERTS` / `STRATA_OWN_CPU_QUANT` / `STRATA_PREFILL_FUSED`）
  恢复到 34 个模块库。
- 新 release `qwen4-opt-pleanon-20261216`（sha `80ffac73`，git `104589d91`）上线验证：
  - `verify_contract.py` **20/20**；golden 规则 5/6、逐字 4/6；
  - solo 160tok ~194–198 tok/s（prompt 40 tokens 38ms）；`/health` engine sha `80ffac73`；
  - longout512：n=4 agg 474.7 / 138.2 per-req；n=8 **agg 747.7 / 101.8 per-req**；
  - 内存：RssAnon 34.2GB（含 10.7GB PLE 匿名表），RssFile 0.24GB。
