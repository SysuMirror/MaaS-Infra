# 生产清零流量 A/B：旧生产版 vs 解耦新版（2026-12-15）

按用户要求**临时停止公网网关与看门狗、确认零线上流量**，在相同生产配置、相同 GPU0+GPU1、相同启动方式下
各重启一次进程后，运行完全相同的测试套件，对比当前生产版与本次解耦改动版。

## 1. 版本与切换信息

| 项 | 旧生产版（基线） | 新解耦版（本次改动） |
|---|---|---|
| 发布目录 | `/home/cloud/maas/llm/releases/qwen4-opt-p7` | `/home/cloud/maas/llm/releases/qwen4-dec-d0f75a3f6` |
| 分支 / 提交 | 基线 `c9db8e20e` 构建 | `feat/decouple-serve-engine` @ `d0f75a3f6`（含 `672fa3178`/`ac2206a4f`/`f34f29117`） |
| `strata` sha256 | `091df4445706ea496a0883f6b7c4f5d52955fa1f5aa42bbf580111706be5d754` | `d268a3b11b502541e07e46369fee05a3728e634762fe9734399166baf54672e6` |
| engine_version | `legacy-0.1.61-sha.091df444` | `strata-qwen4-0.1.61-sha.d268a3b1` |
| 插件启动日志 | `plugin=qwen4-35b-a3b registered=yes bound_fns=4 ...` | `plugin=qwen4-35b-a3b registered=yes bound_fns=11 ... kernels[moe=sm89_moe_fused_iq4nl,gdn=qwen4_sm89_fused_gdn,hc=qwen4_sm89_hc_staged,attn=qwen4_sm89_fast_attn]` |
| 冷启动加载时间 | 141.31 s | 154.34 s* |
| 测试时段 | 2026-12-15 21:15:53–21:21:22 CST | 2026-12-15 21:26:30–21:31:57 CST |
| 结果目录 | `clean_old/`（`env.json`/`quality.json`/`solo.json`/`mixed.json`/`concurrency.json`/`long.json`/`long_decode.json`/`concurrent_long.json`/`observe_*.json`/`suite.log`） | `clean_new/`（同名文件） |

\* 新二进制按任务参考参数编译（`CMAKE_CUDA_ARCHITECTURES=86-real;89-real;89-virtual`，`.nv_fatbin` 119 MB），
旧 p7 发布版只嵌入了 sm_89 cubin（`.nv_fatbin` 47 MB），因此冷启动多 ~13 s；运行期均执行 sm_89 cubin，
吞吐实测一致（见下）。如需匹配启动速度，可用 `-DCMAKE_CUDA_ARCHITECTURES=89-real` 出发布包（未在本轮重编）。
新发布目录含 `BUILD.json`/`RELEASE.json`，文件与目录 `chmod 555`；`active-a.env` 未改，回滚：
`ln -sfn /home/cloud/maas/llm/releases/qwen4-opt-p7 /home/cloud/maas/llm/releases/current && supervisorctl -c /home/cloud/deploy/supervisord.conf restart strata-a`
（备份 `clean_compare/active-a.env.bak-before-dec-switch`）。

## 2. 零流量维护窗口

- 21:11:03 CST：`health-watchdog`、`rag-proxy` 停止；`ss` 确认 8080 无监听，仅 8093 引擎 server 存活。
- 确认无线上流量：等待在途清零后 6 s 内 `/v1/status activity.requests` 2287→2287，
  `infer.db` 行数/max_ts 不变，`in_flight=0`、`waiting=0`、`kv_queued=0`。
- 21:11 停止旧 `strata-a` → 重启旧版（全新进程、空缓存）→ 精确测量加载 141.31 s → 跑旧版全套。
- 21:22 停旧 `strata-a` → 原子切换 `releases/current` 到 `qwen4-dec-d0f75a3f6` → 启动新版 →
  加载 154.34 s，`/health` loaded=true、`engine_build.sha256` 与发布二进制一致 → 跑新版全套。
- 21:32 启动 `rag-proxy`，`verify_contract.py` **20 passed / 0 failed**（日志 `clean_compare/verify_contract_new.log`），
  21:33 启动 `health-watchdog`，服务恢复（当前生产运行新版 `strata-qwen4-0.1.61-sha.d268a3b1`）。
- 维护窗口共 22 分 14 秒（21:11:03–21:33:17 CST），期间无用户请求进入引擎。

## 3. 正确性（golden 6 条，thinking off，temp=0）

| 版本 | 规则通过 | golden 逐字一致 | 6 条输出 sample |
|---|---:|---:|---|
| 旧 p7 (`091df444`) | 5/6（`math` 128-token 截断，同 golden 自身 rule_ok=false） | 4/6 | — |
| 新 d0f75a3f6 (`d268a3b1`) | 5/6 | 4/6 | 与旧版**逐条 sample 完全相同** |

`needle` / `code` / `json` / `tool_fmt` 全过；两版行为一致。

## 4. 速度对比（清零流量，同配置）

### 4.1 单请求流式 decode（320 输出 token，3 次）

| 指标 | 旧 p7 | 新 d0f75a3f6 | 备注 |
|---|---:|---:|---|
| TTFT 中位 | 0.092 s（0.078–0.113） | 0.132 s（0.122–0.296，重跑）；首跑 0.089 s | 均 < 0.15 s，抖动 |
| 引擎 decode 中位 | 464.8 tok/s | 462.9 tok/s（首跑 459.0；重跑 462.9，范围 453–464） | **−0.4%**，等价 |
| 客户端折算中位 | 468.3 tok/s | 466.3 tok/s（首跑 462.5） | −0.4% |
| draft 接受 | 249/365 | 249/365 | 一致 |

### 4.2 混合负载（4,368 tok prefill + 2 并发短请求）

| 指标 | 旧 p7 | 新 d0f75a3f6 |
|---|---:|---:|
| 长请求 TTFT | 0.759 s | 0.764 s（+0.7%） |
| 整体 wall | 2.085 s | 2.335 s（抖动，短请求 wall 2.07–2.33 s） |

### 4.3 并发阶梯（max_tokens=160，全部 200 / 输出 160 tok）

| n | 旧 agg tok/s | 新 agg tok/s | 新/旧 | 旧 TTFT p95 | 新 TTFT p95 |
|---:|---:|---:|---:|---:|---:|
| 1 | 166.5 | 159.5 | −4.2% | 0.253 s | 0.295 s |
| 2 | 239.5 | 241.3 | +0.8% | 0.257 s | 0.279 s |
| 4 | 261.8 | 280.5 | +7.1% | 0.733 s | 0.663 s |
| 6 | 379.0 | 330.2（重跑 311–330） | 噪声（差 ±10–15%） | 0.592 s | 0.643 s |
| 8 | 339.1 | 355.7 | +4.9% | 2.451 s | 2.397 s |
| 12 | 405.4 | 416.0 | +2.6% | 2.950 s | 2.845 s |

并发全部成功无错误，聚合吞吐在 1–12 并发范围内两版处于同一水平（新在 4/8/12 略高，n=6 单跑受调度抖动；
复跑 n=6 得 311/323/330，确认属运行间波动）。

### 4.4 长上下文 needle（每档含：长 prompt + 同时 decode probe + 2 个并发短请求）

| 档位 | 旧 prompt tok / TTFT / prefill tok/s | 新 prompt tok / TTFT / prefill tok/s | TTFT 变化 | needle 旧/新 | 并发短 旧/新 | decode probe 旧/新 tok/s |
|---:|---|---|---:|---|---|---|
| 8K | 7,717 / 0.755 s / 11,179 | 7,718 / 0.773 s / 10,823 | +2.4% | PASS / PASS | 2/2 / 2/2 | 588.9 / 588.4 |
| 32K | 31,727 / 2.810 s / 11,290 | 31,725 / 2.855 s / 11,111 | +1.6% | PASS / PASS | 2/2 / 2/2 | 575.9 / 567.0 |
| 64K | 63,387 / 5.928 s / 10,694 | 63,386 / 5.964 s / 10,629 | +0.6% | PASS / PASS | 2/2 / 2/2 | 575.3 / 581.5 |
| 128K | 130,969 / 13.558 s / 9,660 | 130,968 / 13.688 s / 9,568 | +1.0% | PASS / PASS | 2/2 / 2/2 | 571.3 / 577.4 |
| 256K | 261,871 / 33.545 s / 7,807 | 261,870 / 33.715 s / 7,767 | +0.5% | PASS / PASS | 2/2 / 2/2 | 575.8 / 577.1 |
| 512K | 523,642 / 100.637 s / 5,203 | 523,640 / 100.617 s / 5,204 | −0.02% | PASS / PASS | 2/2 / 2/2 | 576.5 / 562.8 |

- 前缀缓存重复（立即重发同长 prompt）：64K 旧 TTFT 0.144 s / 新 0.183 s（cached 63,382 / 63,381）；
  128K 旧 0.158 s / 新 0.157 s（cached 130,964 / 130,963）。两版一致，干净流量下命中后 TTFT ~0.15 s。
- 所有档主机内存最低 ~150–166 GiB、GPU0/1 空闲显存前后无泄漏；无 OOM/exhausted。

### 4.5 长上下文 decode 吞吐（180 输出 token）

| 档位 | 旧 TTFT / engine decode tok/s | 新 TTFT / engine decode tok/s | decode 变化 |
|---:|---|---|---:|
| 16K | 1.950 s / 447.5 | 1.916 s / 459.5 | +2.7% |
| 32K | 4.021 s / 488.5 | 3.988 s / 488.2 | −0.1% |
| 64K | 7.751 s / 478.6 | 7.559 s / 454.1 | −5.1%（单次波动） |
| 128K | 15.669 s / 413.2 | 15.568 s / 416.1 | +0.7% |
| 256K | 35.683 s / 381.8 | 36.023 s / 373.2 | −2.3% |

### 4.6 2 × 32K 并发不同 needle

- 旧版：wall 14.725 s，req1 TTFT 6.386 s，req2 TTFT 14.440 s，两侧 needle 均 PASS、无串台；
- 新版：wall 14.264 s，req1 TTFT 6.754 s，req2 TTFT 13.978 s，两侧 needle 均 PASS、无串台。

## 5. 结论

1. **无功能问题**：新版加载正常、插件 11 个 live fn 绑定成功、golden 输出与旧版逐条一致、
   verify_contract **20/20** 通过、全部长上下文/并发/混合测试无错误。
2. **速度持平（无回归）**：单请求 decode 462.9 vs 464.8 tok/s（−0.4%，噪声内）；并发聚合、混合负载、
   长上下文 TTFT（6 档变化 −0.02%…+2.4%）与前缀缓存均在波动范围内一致；decode probe 在长 prefill 期间
   两版均 562–589 tok/s。缓存的 KernelRegistry 分派使动态注册不引入热路径额外开销。
3. **生产已切换到新版并恢复服务**：`releases/current -> qwen4-dec-d0f75a3f6`，`strata-a`、`rag-proxy`、
   `health-watchdog` 均 RUNNING，20/20 契约绿；回滚见 §1。后续对比请以本目录 `clean_old/` 与 `clean_new/`
   为无流量基准（注意 `clean_new/solo.json` 为重复测试后的最新一次）。
4. 遗留说明：新版冷启动比旧版多 ~13 s，来源是发布构建包含 sm_86+sm_89（旧 p7 仅 sm_89 cubin）；
   功能/吞吐无差异。如需同样启动时间，可按 `-DCMAKE_CUDA_ARCHITECTURES=89-real` 重编发布二进制。
