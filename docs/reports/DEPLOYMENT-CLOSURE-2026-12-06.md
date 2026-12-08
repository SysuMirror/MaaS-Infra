# 本期部署收尾归档（2026-12-06）

状态：**本期部署结束**。生产稳定对外，文档/代码/结果已归档。后续有 bug 再启动迭代。

## 1. 生产现状（稳定）
- 公网：`https://ai.ssemarket.cn` / `https://ssemarket.cn:23034`，**model_id = qwen4-35ba3b**，路径 `/v1/chat/completions`（注意带 /v1）。
- 网关 rag-proxy :8080（supervisor 自启）→ 引擎 :8093（supervisor strata-a 自启）。
- 引擎：Strata `legacy-0.1.61`，分支 `feat/sharedkv-radix`，profile `qwen4-iq3-2gpu` = **contiguous + SharedKV=1(含hang修复)**。
- 模型：Qwen4-35B-A3B **IQ3_XXS**，GPU0+GPU1 layer-split，1M 上下文。
- 配置图：`QWEN4-PRODUCTION-CONFIG-2026-12-06.png`（**多模态 ON** / thinking 高 / 1M / batch8）。
- **多模态已启用**：`--vision` + mmproj-BF16.gguf，视觉编码器 = upstream-0.1.73 `strata-vision`（own tower，旧 llama.cpp mtmd 不认 qwen4 vocab 故换用），放 **GPU2**（不占推理卡）。公网发图验证"黑色三角形"✓。OpenAI image_url / Anthropic image 均支持。
- **思考等级高**：网关 gen_reserve_default=16384 / max=65536（thinking 预算充足），reasoning_content 流式。

## 2. 关键指标
- 速度：单流 **203.7 tok/s**；8并发 **702**、16并发 **716 tok/s**。
- TTFT：128K cold 1.86s / warm 0.12s；512K 22.2s/0.31s；**1M 58.8s / 0.55s（106×）**。
- 基准：AIME 60% / BFCL 82.7% / LiveCodeBench 78% / RULER-NIAH 100% / HLE 7.5% / ARC 0%。
- 对比图：`QWEN4-ENGINE-SPEED-BEFORE-AFTER-2026-12-06.png`（BF16 4.41 → 203.7，46×）、`QWEN4-IQ3XXS-BENCHMARK-COMPARISON-2026-12-06.png`。

## 3. 本期修复/改造（commits，feat/sharedkv-radix）
- 专家驻留/融合QSA/分块预填充/门控修复（并发 420→702）。
- 原生多量化 MTP（接受率 36→63%）。
- **SharedKV hang 修复 `a972c3b`**：park_slot 早退泄漏 borrower → donor-locked 准入死锁；修复=park_slot 释放 borrow。压测无 hang、零拷贝 TTFT 保留。
- **准入设备同步 stall 修复 `3aa1270`**：a972c3b 用的 materialize_self(nullptr) 在准入处做全设备 cudaStreamSynchronize → "GPU 空闲但 TTFT 长"。改 `qsa_kv_release_borrow`（只摘条目、不拷贝不同步）。验证短 TTFT 0.22s / 3并发20K 3.3s / 长后短 0.76s。
- **长上下文 thrash 缓解**：网关 `long_ctx_max=2`（>8192 tok 长 prompt 并发上限 2）。**注意：曾试 --kv-resident 65536 反而使每解码步 652ms（原~11ms）严重变慢，已回退 auto(20520)**；回退后单流 198.5 / 4并发 353.8 tok/s 恢复。KV 驻留不要盲目调大（挤占 expert cache/resolve 开销）。
- PagedAttention 诊断 commits `e7f0691`/`33c35c3`（host_block 分配 kStepNKv 修复等）。

## 4. OPEN bugs（后续启动时处理）
1. **PagedAttention mode-1 KV 数据通路 bug**：paged 损坏 prompt KV（17×23→107×23）。host_block 分配已修但数据通路仍错；qsa_kv_resolve 仅 capture 期运行、真实 ensure 在 verify.cpp:3393、跨流 cs_/cs。生产用 contiguous 规避。**下一步：launch 期 host-vs-VRAM KV dump 定位。**
2. **1M contiguous 偶发 OOM 崩溃**：supervisor 自启恢复；长上下文压测留意 host/VRAM 压力。
3. GPU2 动态扩容池未接（pool_manager.py 已有；gpu2 profile 需精简 expert-cache 与 lab 共存；--gpu 参数会覆盖 CUDA_VISIBLE_DEVICES 需去掉）。
4. q4/q5/q6/fp8 量化对比、Bailian MCP 配置（待办）。

## 5. 重启/恢复 procedure（后续有 bug 启动时）
```bash
# 引擎（supervisor 已托管 strata-a，正常自启；手动恢复用）：
supervisorctl -c ~/deploy/supervisord.conf restart strata-a
# 或手动：~/deploy/qwen4-lane.sh   （默认 qwen4-iq3-2gpu contiguous）
# 公网网关：
supervisorctl -c ~/deploy/supervisord.conf start rag-proxy
# 健康：curl -s http://127.0.0.1:8093/health -H "x-api-key: $(cat ~/logs/strata-api-key.txt)"
```
- 驱动 580.196.07 + CUDA 12.4 兼容，无需重编译。MPS 坏 → `CUDA_MPS_PIPE_DIRECTORY=/tmp/no-mps`。
- 重编译：`cd ~/engines/work/qwen4-bf16-20261204/build/cuda-compile-q4lite && PATH=~/.venv... ninja strata`（见 TASKS 看板）。
- 基准 harness：`~/benchmarks/harness/`（run_all_contiguous.sh / consolidate.py / make_*chart.py）。
- **CPU 钉核（2026-12-06）**：本 Pod CPU 配额 32 核（`cpu.max`）；引擎曾开 31worker+6aux+host≈38 线程 >32 → cgroup throttle（psi.cpu 0.73）→ GPU 空转。改 `active-a.env TASKSET=0-30`（固定钉 0–30）+ profile `--aux-cpus off` → 29 worker、throttle delta=0、psi.cpu 降。**绑核减少 k8s 换核抖动**。注意：余下 ~115–128 tok/s（vs 安静时 200）是**宿主 61 个邻居 Pod 的 CPU 争用**（psi.cpu~0.5、util 仅 17%，非本组配额问题），非本服务可控。
- **serve backlog 5→256 + fd 65536**（commit）：修复突发连接 ECONNREFUSED→502→agent 步骤挂死。
- **思考硬封顶 16384**（proxy）：防客户端自带 reasoning_effort/大 max_tokens 绕过 → 22K 思考 runaway。

## 6. 归档清单
- 报告：QWEN4-ENGINE-TECH-REPORT / DEPLOYMENT-CLOSURE / QWEN4-IQ3XXS-BENCHMARKS（本目录）。
- 图：PRODUCTION-CONFIG / SPEED-BEFORE-AFTER / BENCHMARK-COMPARISON（PNG）。
- 笔记：~/docs/notes/{TASKS-2026-12-06, POST-REBOOT-2026-12-06, agent-qa}.md。
- 结果/harness：~/benchmarks/{results,harness}/。
- MinIO 桶 qwen-3.8-flash：`reports/qwen4-tech-*`、`benchmarks/qwen4-*`（含本归档 tarball）。