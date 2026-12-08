# Qwen4-35B-A3B IQ3_XXS 基准测试报告
北京时间 2026-12-06 03:38 · 引擎 8093 直连（公网已停）· thinking ON · temperature 0

## 核心结论
- **服务/并发正确性：通过**。France→Paris 8/8 并发，无串扰、无截断、无 KV 污染。PagedAttention 并发无误。
- **IQ3_XXS(~3bpw) 推理质量灾难性损伤**：数字系统性误读（base 10→5、height 5→6、17_b→11_b、97_b→111_b、3+5→6、17×23→107），推理/数学/代码/工具调用基准 ≈ 0%。
- **检索/召回能力尚存**：首都事实、字符串 needle（XJ-7391）召回正常 → 模型能“复制/检索”不能“计算/推理”。

## 分数汇总
| 基准 | 分数 | 样本 | 备注 |
|---|---|---|---|
| ARC-AGI-2 | 0.0% | 0/80 任务 (0/113 例) | 官方 120 评估任务，精确网格匹配 |
| AIME 2025 (MathArena 式) | 60.0% | 18/30 | math-ai/aime25 新题，整数精确匹配 |
| BFCL v4 单轮 | 82.7% | 496/600 | AST 式评分 |
| &nbsp;&nbsp;simple_python | 90.0% | 90/100 | |
| &nbsp;&nbsp;multiple | 88.0% | 88/100 | |
| &nbsp;&nbsp;parallel | 90.0% | 90/100 | |
| &nbsp;&nbsp;parallel_multiple | 72.0% | 72/100 | |
| &nbsp;&nbsp;irrelevance | 80.0% | 80/100 | |
| &nbsp;&nbsp;live_simple | 76.0% | 76/100 | |
| HLE 文本子集 | 7.5% | 9/120 | 精确匹配下界（无 LLM judge） |
| RULER 式 NIAH (UUID) | 100.0% | 30/30 | 自定义生成器，长上下文检索 |
| &nbsp;&nbsp;4096 tok | 100% | 6 例 | 中位 TTFT 1.5s |
| &nbsp;&nbsp;16384 tok | 100% | 6 例 | 中位 TTFT 2.6s |
| &nbsp;&nbsp;65536 tok | 100% | 6 例 | 中位 TTFT 6.1s |
| &nbsp;&nbsp;131072 tok | 100% | 6 例 | 中位 TTFT 8.8s |
| &nbsp;&nbsp;262144 tok | 100% | 6 例 | 中位 TTFT 18.2s |
| LiveCodeBench v6 (stdin) | 78.0% | 39/50 | Pass@1，沙箱执行 |

## 未能运行的基准（环境限制，如实说明）
- **LiveBench（综合）**：仓库仅含每任务 1 条 demo（共 11 条），完整题库需 HF release（hf-mirror egress 限流 403 / ModelScope 404）→ 题库不可得。
- **SWE-rebench（软件工程）**：需 Docker/容器化仓库环境跑测试；本 Pod 无 docker/podman/nsjail/bwrap，且仓库 codeload 404 → 不可行。
- **EMB-S（EverMemBench-S）**：326M token MemoryBank 数据源不可得 → 以 RULER 式 NIAH（含 256K）替代长上下文检索评估。
- **MathArena 完整赛道**：用其 AIME 2025 新题赛道（math-ai/aime25）代表；HMMT/BRUMO/CMIMC 赛道数据未单独获取。

## 方法学说明
- 全部直连引擎 8093（绕过网关），thinking ON、temperature 0、贪心；max_tokens 按任务给足（数学/HLE 8000–16000）。
- BFCL/HLE 用精确匹配（无 LLM judge），是官方 judge 评分的**下界**；但模型数字误读严重，judge 也难挽救。
- ARC/AIME/LCB 为客观精确匹配/执行评分，无 judge 偏差。
- 并发正确性单独验证（唯一码/事实题 8 并发），排除服务侧污染。

## 生产建议
IQ3_XXS 为塞进 2×24GiB 选了 ~3bpw 极限量化，代价是推理能力近乎归零。**对外服务若需推理/数学/代码/agent 能力，应换更高质量档位**（IQ4_XS / Q4_K_M / 或 BF16+offload），以速度/显存换质量。当前 IQ3_XXS 仅适合纯检索/闲聊类负载。