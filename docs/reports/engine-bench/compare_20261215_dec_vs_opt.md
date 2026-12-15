# 引擎对比存档 2026-12-15：qwen4-dec-d0f75a3f6 → qwen4-opt-kvpreempt-20261215

自动生成自 `metrics_long.csv` / `raw/`；完整数据、逐条样本与原始 JSON 见同目录 CSV 和 `raw/`。
左侧版本：`qwen4-dec-d0f75a3f6`, `ab_qwen4-dec-d0f75a3f6_newprofile`；右侧版本：`qwen4-opt-kvpreempt-20261215`, `ab_qwen4-dec-d0f75a3f6_newprofile`。逐行精确 release 见 CSV 的 `left_release_id` / `right_release_id` 列。

| 指标 | 左侧值 | 右侧值 | 变化 | 说明 |
|---|---:|---:|---:|---|
| Solo TTFT 中位 (`s`) | 0.132 | 0.119 | -9.85% | 320-token 输出，3 次中位；清零流量 |
| Solo decode 引擎吞吐中位 (`tok/s`) | 462.9 | 460 | -0.63% | 实测 320 输出 token，3 次中位 |
| 稳态并发 decode n=8 聚合吞吐（512 tok/req） (`tok/s`) | 516 | 513.5 | -0.48% | 左侧为旧引擎二进制+新 profile（同配置 A/B）；旧生产为 6 槽。同配置 A/B 无回退；n=6→n=8 聚合 415.4→513.5 (+23.6%) |
| 长上下文 64K 自身 TTFT (`s`) | 5.964 | 6.907 | +15.81% | BYIELD 抢占续读使长请求变慢约 +0.3–1.5s |
| 长上下文 128K 自身 TTFT (`s`) | 13.69 | 15.19 | +10.94% | BYIELD 抢占续读代价 |
| 64K 长 prefill 期间短请求 #0 TTFT (`s`) | 5.255 | 1.108 | -78.92% | 同 long 套件，2 个并发短请求；短答对、needle PASS |
| 64K 长 prefill 期间短请求 #1 TTFT (`s`) | 4.836 | 0.676 | -86.02% | 同 long 套件，2 个并发短请求 |
| 128K 长 prefill 期间短请求 #0 TTFT (`s`) | 13.91 | 0.423 | -96.96% | 同 long 套件；短答对、needle PASS |
| 128K 长 prefill 期间短请求 #1 TTFT (`s`) | 13.52 | 0.937 | -93.07% | 同 long 套件；短答对、needle PASS |
| Needle 64K PASS (`bool`) | 1 | 1 | +0 | 1=PASS |
| Needle 128K PASS (`bool`) | 1 | 1 | +0 | 1=PASS |
| BYIELD 探针 solo 32K 短请求 TTFT (`s`) | — | 0.174 | — | 短请求在长请求启动后 0.3s 到达；旧生产无此能力 |
| BYIELD 探针 solo 64K 短请求 TTFT (`s`) | — | 0.906 | — | 短请求在长请求启动后 0.3s 到达 |
| BYIELD 探针 admit 32K 短请求 TTFT (`s`) | — | 0.214 | — | 后台 900-token decode 占槽；短请求 0.3s 到达 |
| BYIELD 探针 admit 64K 短请求 TTFT (`s`) | — | 1.492 | — | 后台 900-token decode 占槽；短请求 0.3s 到达 |
| BYIELD 探针 burst 64K 短请求 #0 TTFT (`s`) | — | 1.667 | — | 3 个短请求并发；其余见 metrics_long.csv |
| 9401-token 共享前缀兄弟会话 TTFT 中位 (`s`) | 1.181 | 0.209 | -82.31% | 左侧旧引擎+同样新 profile（cache_full.json）；修复后热命中 9396 tokens |
| 9401-token 兄弟会话命中 cached_tokens (`tokens`) | 0 | 9396 | — | 左：第 1 个兄弟（修复前）0；右：修复后热命中 9396（首次也命中 9371） |
| 64K 重复请求 TTFT（long 套件内） (`s`) | 0.183 | 1.17 | +539.34% | 紧接长请求；新配置被前一会话同步 park（1.11s）计入 prompt_ms；独立重复探针 0.062s |
| 128K 重复请求 TTFT（long 套件内） (`s`) | 0.157 | 1.428 | +809.55% | 紧接长请求；切换会话同步 park 计入 prompt_ms |
| Golden 6 条规则通过 (`count`) | 5 | 5 | 0 | 总 6 条，thinking off，greedy |
| Golden 6 条逐字一致 (`count`) | 4 | 4 | 0 | 数学 128-token 截断，与 golden 原规则一致 |
| verify_contract 通过项 (`count`) | 20 | 20 | 0 | 两版均 20 passed / 0 failed |
| 新 profile 验证：44 个 ~3.25K 会话保留成功数（0 evictions） (`count`) | — | 44 | — | 仅新 profile（32GiB/64 槽）下测（旧二进制+新 profile cache_full.json）；旧 profile 未做同规模复测，故左侧留空 |
