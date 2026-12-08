你是接手 **SSE-Strata 引擎改造** 的工程师。任务不是写方案、不是做调研，而是**连续把下面的 P0–P5 全部落地并验证**。

工作方式：**一直干，不要每个里程碑停下来等指示。** 包括重启引擎（可以直接重启引擎a）
---

## 0. 先读（按顺序，1 小时内）

1. `~/.agent/goal.md`
2. `~/docs/plans/引擎为什么慢-与改进方案-2026-10-21.md` —— **权威诊断，尤其 §2/§3/§4**
3. `~/docs/plans/GENERIC-ENGINE-AND-AUTO-PLACEMENT-PLAN-2026-10-21.md` —— 放置与通用化
4. `~/book/20-解码窗口的解剖.md`、`~/book/21-改造手册.md`
5. `~/SSEStraBed/include/strata/sched/sched.hpp` —— 调度骨架（有接口、**无实现**）
6. `~/docs/notes/agent-qa.md` 第十六、十七轮 —— 已核实的事实，别再推翻

---

## 1. 已经测清楚的现状（基线，直接用，不要重复测）

**流量**（全量 15,712 条，`~/logs/infer-segs/2026-10-2*`）：
- prompt 长度 p50 298 / p90 27,372 / p99 106,349 / max 198,067；
- <4k 占 86.9%，4k–32k 占 3.4%，32k–128k 占 9.5%，≥128k 占 0.2%。

**decode 速度按上下文长度**：61.0 / 63.7 / 65.2 / 78.0 tok/s —— **不随上下文下降**。
**TTFT**：11.4 / 91.6 / 472.7 / 774.0 ms —— 随长度涨的是 TTFT，不是 decode。

**关键事实**：
- QSA 是**稀疏注意力**：`idx_top_k=2048`、`idx_block=4`，decode 每步只换入 ≤2,051 个 cell
  （`include/strata/kernels/qsa.hpp:102-122,145-160`）。**KV 不是 decode 的带宽瓶颈**，别再按"每步重扫全量 KV"算。
- **69% 的请求 `draft_n=0`**（MTP 没跑），decode 中位数 62.1 tok/s；有 MTP 的 31% 是 **98.0 tok/s**。
  主因是网页默认 `temperature=0.6`（`~/Strata/serve/webapp/src/store.js:9`）→ 整组退回逐 token 窗口。
- 4 路并发一步 92.5 ms：**70.0 ms CPU 专家（76%）+ 21.1 ms GPU 等门铃（23%）+ 1.6 ms 提交**。
- 专家 VRAM 驻留表是**加载时按 `--expert-profile` 一次定好的静态集合**，运行期只读不写
  （写：`src/core/expert_source.cpp:1951,1988`；读：`2013,3140`）。没有运行期换入换出。
- 行数硬上限：`kVerifyMaxT=8`（`include/strata/kernels/verify_kernels.hpp:28`）、
  CUDA `GMAX=8`（`src/kernels/cuda/s2_expert_grouped.cu:1360`，**超出静默丢行**）、
  CPU `MAXT=8`（`include/strata/kernels/cpu/expert.hpp:169`）、`--batch` 卡 8（`generate.cpp:2961`）。

---

## 2. 红线（违反即回滚）

- **重启/切 lane/换二进制必须先经用户明确同意。** 没批准就只改代码、构建、跑 CPU 测试。
- **只碰 lane A（:8091）**；lane B（:8092）、公网 `ai.ssemarket.cn`、rag-proxy 一律不动。
- `switch_engine.py dev run/rollback` 的 `--lane` **默认是 b**，必须显式写 `--lane a`。
- 不读/不打印/不提交 `api_key`；密钥不进代码/git/文档/日志。
- 不改 `~/deploy/supervisord.conf`、集群 manifest；不写 `/shared`。
- 压测只打 `http://127.0.0.1:8091`。
- 改文件自己动手；subagent 只用于只读检索，最多 2 个并发。
- 时间一律 `TZ=Asia/Shanghai date`。
- **不要为了通过门禁改测量脚本，也不要换负载口径。**

---

## 3. 工作环境

```bash
# 源码副本（在副本里改，不动线上那份）
rsync -a --exclude build --exclude build-tests --exclude logs ~/SSEStraBed/ ~/SSEStraBed-engine/
cd ~/SSEStraBed-engine

# 构建与单测（不碰线上）
python3 ~/SSEStraBed/deploy/switch_engine.py dev build
python3 ~/SSEStraBed/deploy/switch_engine.py dev test

# 切 lane —— 先问用户，且必须显式 --lane a
python3 ~/SSEStraBed/deploy/switch_engine.py dev run --lane a
python3 ~/SSEStraBed/deploy/switch_engine.py dev rollback --lane a

# 当前状态
python3 ~/SSEStraBed/deploy/switch_engine.py status
```

所有新行为放在**环境变量或参数**后面，**默认关**；构建号遵守 `build/BUILD.json` + `build-number.txt`。
每一步都要留一份可回滚的 patch 到 `~/archive/patches/<步骤>-<日期>/`。

---

## 4. P0：把 MTP 救回来（最先做，收益最大）

**目标**：让默认网页流量也走进 MTP，`draft_n>0` 的占比从 31% 提到 ≥80%，decode 中位数 62 → 90+ tok/s。

**做法（按顺序试，能到目标就停）**：

1. **前端默认改贪心**：`~/Strata/serve/webapp/src/store.js:9` 的 `temperature: 0.6` → `0`；
   `ChatView.vue:143-146` 确认 `temperature=0` 时不会带采样参数。重新 `npm run build` 并发布到
   `Strata/serve/web/`（静态文件由引擎直接服务，**先确认是否需要重启**；若只是静态文件，通常不需要）。
2. **保留一个"轻采样"档位**：如果产品不能全贪心，测 `temperature=0.3` 是否仍能走 MTP；
   记录阈值，写进配置注释。
3. **引擎侧可选（P0.5，先不做）**：让采样路径也能投机（需要 rejection sampling）。
   只有在 1、2 都达不到目标时才启动，且必须单测验证分布正确性。

**验收**：
- 用同一批 prompt（≥50 条，贪心口径）测：`draft_n>0` 占比、decode tok/s、接受率；
- 线上（lane A 切换后）连续 1 小时看 `~/logs/infer-segs/`：`draft_n>0` 占比 ≥80%；
- 若产品要求保留 0.6：如实报告"采样与投机二选一"，不要偷偷改默认值。

---

## 5. P1：放置求解（离线，不需要重启）

**目标**：命中率从当前 17%–26% 提到 ≥40%，直接砍 92.5 ms 里的 CPU 专家时间。

**输入**（都在本机）：
- `~/Strata-data/packs/iq3_xxs/native_experts.txt`（v3 头 + 24,576 行，真实 blob 大小 1.3–2.3 MB）
- `~/Strata/data/expert-profile.bin`（`STRP` 格式：version, 48, 512, slots, n，然后 n×`<HH`，再 48×512 int32 排名表）
- `~/SSEStraBed/deploy/engines/profiles/ssebed/make_profile.py`（已有 `read_profile` / `write_profile`）

**做什么**：
1. 写一个离线求解器 `~/tools/placement_solver.py`：
   - 目标函数：在显存预算内最大化 `Σ_layer Σ_expert p(layer,expert) × 1[pinned]`，
     其中 `p` 用热度表 + 真实 blob 字节；
   - 与现有"按最大块数开槽"对比：当前 `generate.cpp:3196-3218` 用 `max_blob` 数槽、
     `open_sized()` 每对多开 ~30%（`:3290-3306`）；
   - 输出新的 profile（`STRP` 格式，排名表按"收益/字节"排）。
2. 离线复算三种策略的预测命中率与每步字节：现状 / 按层配额（默认关）/ 收益-字节求解。
3. 生成报告 `~/docs/reports/PLACEMENT-2026-10-22.md`：预测命中率、每步 CPU 字节、预估 ms。

**验收（go/no-go）**：
- 预测命中率提升 ≥10 个百分点，或预估每步 CPU 专家时间下降 ≥10%；
- 不达标就**不要**切 profile，把原因写进报告（可能热度表与真实流量不匹配）。
- 达标后：新 profile 放到 `~/deploy/engines/profiles/ssebed/`，**需要重启才生效 → 攒进重启批次**。

---

## 6. P2：拆掉"一次最多 8 行"

**目标**：同一专家被 >8 行选中时不丢行、不崩，为层优先铺路。

**改动点**（已定位）：
- `include/strata/kernels/verify_kernels.hpp:28`：`kVerifyMaxT` 从编译期常量改成运行时可配上限（32/64）；
- `include/strata/core/verify.hpp:305,337`：verify 图按 T 动态实例化（缓存已建的图）；
- `src/kernels/cuda/s2_expert_grouped.cu:1360`：`GMAX=8` 保留为"每组容量"，
  **同一专家超过 8 行时拆成多组**（改 `grp_start` 生成逻辑），**禁止截断**；
- `include/strata/kernels/cpu/expert.hpp:169`：去掉 `ff[MAXT][FF]` 的栈上依赖，按块（≤8 token）处理；
- `src/program/generate.cpp:2961`：`--batch` 上限跟着放开。

**门禁（缺一不可）**：
1. 现有 CPU 单测全过（`dev test`）；
2. 构造用例：**同一专家被 16 行选中，输出逐位一致、无丢行**（这是解锁的证明）；
3. S=8 的 TTFT / ITL 与基线差 ≤2%；
4. S=4 贪心输出与旧实现**逐 token 一致**（20 条 prompt）。

不过门禁就不进 P3，如实报告。

---

## 7. P3：层优先窗口（先做 prefill，再做 decode）

**目标**：把执行单位从"请求"改成"层窗口"——所有活跃序列一起过第 L 层，再一次过第 L+1 层。

**先做 prefill 批处理**（收益确定、风险低）：
- 一个 8k chunk 每层几乎路由全部 512 个专家，**多请求同层不增加专家搬运**（`prefill.cpp:1971-2034`）；
- 现在的 `Prefill` 一次只服务一个请求的 chunk，多个 prompt 只能排队；
- 改成：多个请求的 chunk 行合进同一层窗口，共享同一次专家流；prefill 行只回写 hidden，不出 token。

**再做 decode 深批**：
- 接 `sched.hpp`：实现 `src/sched/policy.cpp`，接进 `generate.cpp`；单测放 `tests/sched/`；
- 开关 `STRATA_LAYER_SCHED=1`，**默认关**；
- decode 深度 S 可配，先扫 4/8/16/32。

**门禁**：
1. flag 关闭时行为与 P2 **逐 token 一致**；
2. flag 打开、贪心口径下 decode 输出逐 token 一致；prefill logits 差 ≤1e-5；
3. 30 分钟浸泡：无错误、显存不涨、无门铃超时；
4. 线上只切 lane A，观察 30 分钟再继续。

**S 扫描必须给结论**（哪怕是坏消息）：
- 每请求 tok/s、聚合 tok/s、TTFT、卡顿 p95、实测命中率；
- 与 §1 的基线对比；
- 最优 S 区间 + "48 路是否可行"的明确判断。

---

## 8. P4：专家计算 CPU/GPU 分流

**目标**：用掉 GPU 那 23% 空转，把一部分 miss 专家 stage 到显存用 GPU 算。

- 现有三档：VRAM 驻留 `kd=0` / CPU 池 `kd=-1` / PCIe 暂存 `kd=1`（`expert_source.cpp:3376-3430`）；
- 现在 PCIe 份额由 `pcie_num/256` 固定，`kStagingBlobs=16`；
- 改成**按负载动态分流**：CPU 池队列积压时，多分一些 miss 给 PCIe/GPU；GPU 空闲时反之；
- 必须同时看 PCIe 带宽占用，避免和 KV 换入互相挤占。

**验收**：同样的 S 下，每步 CPU 专家时间下降 ≥20%，或聚合 tok/s 提升 ≥15%；没有把 TTFT 拉高。

---

## 9. P5：KV 只做容量（不要做 decode 带宽优化）

**明确前提**：QSA 稀疏选择已经让 decode 与上下文长度解耦，**不要**去改 decode 的 KV 读取路径。

只做这三件，按需选：
1. `--kv k8v4`（816 B/cell，省 23% 容量；注意**不支持 `--kv-resident`**）；
2. 提高 `--kv-resident`（吃显存，先算清楚还剩多少）；
3. 会话/前缀缓存复用（减少长 prompt 的重复 prefill）。

**验收**：给定显存预算下，可并发的 200k 会话数提升；TTFT 不退化。

---

## 10. 每步的测量口径（统一，别混）

- **两套数**：引擎 step-stats（机制）+ 压测台端到端（体感），历史差一倍是正常的；
- **固定负载、同一口径**：贪心 vs 采样不能混着比（采样会关 MTP）；
- 记录：每请求 tok/s、聚合 tok/s、TTFT、ITL p95、`draft_n`/接受率、命中率、每层 CPU/PCIe/等待分项；
- 线上观测量优先用 `~/logs/infer-segs/` 的 `meta` + `engine.timings`，和 §1 的基线同口径对比。

---

## 11. 交付与归档（每完成一项就做）

- 代码 patch：`~/archive/patches/<步骤>-2026-10-22/`；
- 报告：`~/docs/reports/`（放置、行预算、层优先、分流各一份）；
- 每条实质结论追加到 `~/docs/notes/agent-qa.md`（问题 + 结论 + 源码出处）；
- `~/bin/note --agent "一句话总结（含关键路径或结果）"`，一次任务一条；
- 重要产出备份 MinIO：桶 `qwen-3.8-flash`，**先 list 不覆盖**，系统 `python3`，
  凭证 `source ~/.minio.env`，日志写 `~/logs/`；
- 长期有效的事实/偏好写进 memory 并更新 `MEMORY.md` 索引。

---

---

## 12. 一句话目标

**先把白送的 58% 拿回来（P0），再把 CPU 专家的活减少（P1/P4），再把并发调度理顺（P2/P3），
KV 只加容量不碰 decode 路径（P5）。每一步都要有数字、有回滚、有出处。**