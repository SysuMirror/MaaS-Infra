# 文档索引

> 根目录 `README.md` 是项目展示门面；这里是**完整文档索引**与目录整理记录。
> 2026-10-12 整理只做了移动与引用修正，未改动任何在跑的服务
> （Strata 引擎 8091/8092、RAG 网关 :8080、supervisord、bench 压测台、logs/ 均原位未动）。

## 分类

### 总览（docs/ 根）
| 文件 | 说明 |
|---|---|
| `项目背景与问题总览.md` | 🆕 **团队 / Agent 上手指南（先读这篇）**：背景+架构+名词表+十个待解问题+**可观测性盲区**+**引擎源码入口地图**+硬约束+协作约定（2026-10-15；RAG 关闭现状见 §3.4 注） |
| `项目路线图与待解问题.md` | 🆕 上篇的浓缩版：路线图优先级、已否决方案、**文档冲突/待确认清单**（2026-10-15；**2026-10-24 增补 P0–P5 结果与当前路线**） |
| `项目定位与服务全景.md` | 我们在做什么、为什么、做到什么程度（使命/约束/全链路/并行机制/长上下文现状/瓶颈/下一步）。**2026-10-24 按线上实测重写**（旧版「16 核 / 232 GiB」「RAG 已上线」口径已更正） |
| `周报素材用户手册.md` | `note` / `weeklog` 使用手册：周报素材怎么记、怎么汇总、周报怎么生成发布（2026-10-14；与 `notes/` 内副本同内容） |

### deployment/ — 部署与环境
| 文件 | 说明 |
|---|---|
| `STRATA-DEPLOYMENT.md` | 部署主文档（架构/规格/API/并发/加固/回滚） |
| `Strata-本Pod部署全景.md` | 单卡全景（引擎机制、token 链路、10 场景基准） |
| `Strata-双卡部署全景.md` | 双卡双通道全景（strata-a 快道 / strata-b 普道） |
| `Strata-项目全景描述.md` | 项目整体描述 |
| `POD-ENV-NOTES.md` | 环境勘察与全程踩坑时间线 |
| `gateway-ops.md` | 🆕 **网关运维手册**：改完 `rag_proxy` 配置怎么重启（配置路径 / supervisorctl 命令 / 重启后五条自检 / 临时实例试跑 / 回滚 / 引擎重启红线）（2026-10-16） |
| `hy4-deploy-brief.md` | Hy4-Flash 部署作业书（宿主侧下发，128K 两路；1M+并发改造见 `plans/HY4-1M-CONCURRENCY-MERGE-2026-11-23.md`） |

### plans/ — 方案与计划
| 文件 | 说明 |
|---|---|
| `ENGINE-LEARNING-ROADMAP.md` | 🆕 **引擎学习路线**：预备知识 → 8 个阶段（协议/加载/前向/prefill/投机/多卡/观测）→ 代码地图 → 安全实验边界 → 4 周日程 → 自测题（2026-10-17） |
| `GENERIC-MOE-ENGINE-PLAN.md` | **通用 MoE 引擎改造方案 V1**：现状阻断点、三条路线对比、分层重写架构、P0–P5 分期与门禁、问题 #1–#10 映射、验收与风险（2026-10-17；证据已被 V2 取代） |
| **`GENERIC-ENGINE-AND-AUTO-PLACEMENT-PLAN-2026-10-21.md`** | 🆕 **⭐ 通用化 + 自适应放置方案 V2**：六份几何字面量副本的真实证据、"放置是数槽不是求解"的核算、G0–G5 路线（离线勘察→ModelSpec→求解器→通用 decode→接通）、成本模型校准、与 M0–M4 的依赖图、论文清单（2026-10-21） |
| **`HANDOFF-PROMPT-FULL-ENGINE-2026-10-21.md`** | 🆕 **⭐ 交接给下一个 agent 的连续执行版**：P0 救 MTP（采样关投机）→ P1 放置求解 → P2 拆行预算 → P3 层优先/prefill 批 → P4 CPU/GPU 分流 → P5 KV 容量；含基线数字、门禁、红线、停止条件（2026-10-21） |
| **`引擎为什么慢-与改进方案-2026-10-21.md`** | 🆕 **给人看的主文档（修订版）**：体感数字、92.5 ms 分解、**层优先全局调度**（N 请求同层）的设计与带宽墙估算（S=48 每请求 <1 tok/s）、四件根本改动（拆行数上限 / sched 接线 / 专家 GPU 分流 / 提高命中率）、验证与边界（2026-10-21） |
| `ENGINE-OPTIMIZATION-PLAN-M0-M4-2026-10-21.md` | 🆕 **⭐ 引擎改造方案（给人看、可排期）**：现状与红线、三条诊断结论、量化目标、M0 四个既有开关 → M1 `kStagingBlobs 16→32` → M2 拆门铃 → M3 prefill 同窗 → M4 行预算；每步改动点/成本/风险/验收/回滚、排期与两套口径、待拍板事项（2026-10-21） |
| `ENGINE-CODEBASE-AND-OPTIMIZATION-PLAN-2026-10-21.md` | **代码知识库（方案的证据底稿）**：代码地图、逐行路径、实测归因、附录式源码锚点与 M0–M4 原始步骤（2026-10-21） |
| `PREFILL-CONCURRENCY-PLAN-2026-10-21.md` | prefill 并发设计稿（对应现方案 M3）：串行点源码定位、三种并行形态、风险与验收（2026-10-21） |
| `HANDOFF-PROMPT-NEXT-AGENT-2026-10-21.md` | 🆕 给下一个 agent 的开工 prompt（2026-10-21） |
| `HANDOFF-PROMPT-ENGINE-PARALLEL-2026-10-21.md` | 🆕 并行改造方向的交接 prompt（2026-10-21） |
| `LONG-CONTEXT-RAG-PLAN.md` | 长上下文 RAG 方案与决策记录 |
| `ENGINE-BATCH-MTP-PLAN.md` | 批槽 + MTP 引擎侧方案 |
| `方案猜想.md` | 双卡三方案对比与实测定稿 |

### reports/ — 测试与交付报告
| 文件 | 说明 |
|---|---|
| `DELIVERY-REPORT-2026-10-06.md` | 交付报告（外部口径矩阵、MTP 专项、标准数据集）；副本兼作 bench 1M 埋针语料（`bench/data/corpus/`） |
| `TODO-PLAN-2026-10-06.md` | 待办总清单（收尾状态） |
| `双通道测试报告-2026-10-07.md` | 双通道落地实测 |
| `上下文召回测试.md` | 上下文召回测试记录 |
| `如何复现1M上下文测试.md` | 1M 测试复现指南 |
| `pr559-review.md` | 批处理 PR #559 双路审查记录 |
| `CLAUDE-EARLY-STOP-2026-10-18.md` | 🆕 **Claude 早停 / 只 thinking 初步定位**：特殊 token（`<|endoftext|>`/`<|im_end|>`）在 prompt 中被复述→引擎当 EOS 停止；含统计、最小复现、受影响会话索引与修复方向（2026-10-18） |
| `CLAUDE-EARLY-STOP-REPRO-2026-10-18.md` | 🆕 **可复现方法**：`~/tools/repro_claude_early_stop.py` 的 minimal A/B 与原始 incident prompt 重放；含判读表、找样本 SQL、安全注意（2026-10-18） |
| `ENGINE-VERSION-FIELD-2026-10-18.md` | 🆕 **引擎版本字段**：`engine_version` / `engine_build` 的 API 契约、自动构建号维护（`build/BUILD.json` + `build-number.txt`）、验证命令与部署注意（2026-10-18） |
| `CURRENT-STATUS-AND-TEST-2026-10-18.md` | 🆕 **当前状态与测试指南**：A 已修/B 未修的状态表、早停 A/B 命令、原始 prompt 重放、engine_version 验证、b0→b1 步骤与判读表（2026-10-18） |
| `SESSION-BD7E62ED-DIAGNOSIS-2026-10-19.md` | 🆕 **会话 bd7e62ed 诊断**：不是早停，是模型路径幻觉 + 误报 `worker` 目录被删；正确文件完好、无数据丢失；草稿 254/380 锚点可救（2026-10-19） |
| `SESSION-848A12ED-BOOK-EARLY-STOP-2026-10-19.md` | 🆕 **写书会话早停诊断**：不是特殊 token A 模式，是长上下文/长写作下的 plan-then-EOS（B 模式）；4 次 early stop、书缺 03/09–19/附录；建议按章写并强制 Write 落盘（2026-10-19） |
| `RAG-DISABLED-256K-2026-10-19.md` | 🆕 **RAG 已关闭**：`rag_enabled=false`，代理纯透传，有效上下文回到原生 262144（256K）；含改动、验证、超窗行为与回滚（2026-10-19） |
| `IMAGE-VISION-MECHANISM-2026-10-19.md` | 🆕 **图片处理机制与用法**：serve+`strata-vision` 编码、OpenAI/Anthropic 图片格式、支持格式/缓存/单图 token 上限、实测 96×96≈33 / 640×480≈324 prompt tokens（2026-10-19） |
| `DOCUMENT-FORMATS-HANDLING-2026-10-19.md` | 🆕 **PDF/DOC/Excel 文档处理（改造前证据）**：`document`/`file` 被静默丢弃、当 image 会 400、抽成文本后大文档直接超 256K（595k 汉字=315k token 实测 400）；建议上游抽取/分块（2026-10-19） |
| `DOCUMENT-GATEWAY-EXTRACT-2026-10-19.md` | 🆕 **网关文档自动识别/抽取（已实现）**：PDF/DOCX/XLSX/XLS/CSV/文本，扫描 PDF 渲染页面图；按 256K 剩余预算头尾截断；`documents` 配置、安全边界、12 单测 + 端到端实测、限制与回滚（2026-10-19） |
| `CONTEXT-COUNT-BILLING-2026-10-19.md` | 🆕 **计数口径与计费**：CC/中继/引擎三方 token 计数差（CC 中文低估 ~2.4×、中继 256000 vs 引擎 262144）；引擎实测为权威计费（2026-10-19） |
| `DEEPSEEK-DEEPINFER-2026-10-20.md` | 🆕 DeepSeek DeepInfer 开源调研：本机（4090D/SM89）跑不了，可迁移设计逐条判定（2026-10-20） |
| `DEEPINFER-ADOPTION-2026-10-20.md` | 🆕 DeepInfer 三件事的移植方案与决策（2026-10-20） |
| `DEEPINFER-DEPLOY-QA-NOTES-2026-10-20.md` | 🆕 官方部署 Q&A 精读笔记（2026-10-20） |
| `DEEPINFER-VARLEN-2026-10-21.md` | 🆕 **`--mtp-varlen` 变长验证预算落地**：两次失败根因（草稿深度按轮清零）、build 5 斜坡方案、实测持平结论、`(S,rows)` 二维代价曲线（2026-10-21） |
| `CURRENT-VERSION-2026-10-21.md` | 🆕 10-21 线上快照（两 lane 同 build 5 时代）；**已被 10-24 版取代** |
| `WHY-NO-GAIN-2026-10-21.md` | 🆕 「为什么改造没提速」归因报告（2026-10-21） |
| `PREFILL-CONCURRENCY-STUDY-2026-10-21.md` | 🆕 prefill 串行三处定位 + 参考方案对照（Sarathi/vLLM/SGLang 可搬，DistServe/Mooncake 不可搬）（2026-10-21） |
| `PARALLEL-BASELINE-2026-10-21.md` | 🆕 **并行基线**（后续混合窗口的对照组）：8k 冷 prefill 期间 3 路 decode 133.8→9.8 tok/s、最长冻结 2.51s（2026-10-21） |
| `P0-GREEDY-DEFAULT-2026-10-22.md` | 🆕 **P0 GO**：只有 temperature=0 走链式窗口（0.3/0.6 全退 batch）；前端默认改贪心，TTFT −10.1%、ITL −7.4%（2026-10-22） |
| `PLACEMENT-2026-10-22.md` | 🆕 **P1 NO-GO**：专家放置最好策略只值 +0.12pp 命中率，显存只能装 35.3% 专家（2026-10-22） |
| `P2-ROW-CAPACITY-2026-10-22.md` | 🆕 **P2 部分 GO**：`kVerifyMaxT` 拆成容量 32 + `--max-rows`；挖出 6 处隐藏「8 行」假设；真实路由 26,624 窗口 0 丢行；宽窗口 ITL +18.9% 判 NO-GO（2026-10-22） |
| `P3-LAYER-SCHED-2026-10-22.md` | 🆕 **P3 参数结论**：S=4 是本卡最优（S=8 投机归零、S=16 起不来、48 路需 45.6 GiB）；又挖出第 7 处「8 行」陷阱（native_bf16→chain_off）（2026-10-22） |
| `P4-EXPERT-SPLIT-2026-10-22.md` | 🆕 **P4 NO-GO**：`--pcie-frac` 默认 0.55 已在最优，三臂全无增益；CPU 腿同步受限非带宽受限（2026-10-22） |
| `P5-KV-CAPACITY-2026-10-22.md` | 🆕 **P5 GO（已落 lane A）**：KV 容量唯一杠杆是 `--max-context` 262144→524288（+3.10 GiB 锁页）；353k token 单条与 2×199.5k 并发实测正确；`k8v4`/提高 kv-resident NO-GO（2026-10-22） |
| **`CURRENT-VERSION-2026-10-24.md`** | 🆕 **⭐ 线上逐值快照（当前权威）**：进程拓扑、**两条 lane 版本分叉表**（A=P2 行容量+512K / B=build5 varlen+256K）、网关能力与计数、运行时实况、已知问题、回滚目标（2026-10-24） |
| **`incident-20261130/README.md`** | 🆕 **⭐ 11-30 入口不可用事故复盘（约 11.5h）**：prefill 挂起 → 全局心跳掩盖 #29 看门狗 → serve 控制锁无超时 → 网关 fd 1024 打满/EMFILE 忙等 → 无探活告警；含时间线、现场证据、P0/P1/P2 防复发清单（2026-11-30） |
| **`SLOT-OBSERVABILITY-2026-11-30.md`** | 🆕 **逐槽可观测性（serve 层）**：`/slots` 逐槽数组（阶段/prompt/generated/idle_s）+ `/v1/status.concurrency`（waiting/slots/ctl_holder）；实现、字段、单测与生效方式（2026-11-30） |
| **`PREFILL-MIXED-PORT-2026-12-01.md`** | 🆕 **prefill 层粒度交错（E1-C1/C2）移植到 0.1.61**：gate + reserve_tail + `--mixed-batch=interleave` 的隔离工作副本、编译方式、安全前提、A 道 A/B 方案与首次冒烟失败教训（2026-12-01） |
| **`SLOT-WATCHDOG-2026-12-02.md`** | 🆕 **引擎侧按槽停滞检测 + 批槽 MTP 观测**：`Progress` 逐槽/提示词读进度、看门狗独立检查（槽 60s/提示词 600s）；每 5s `strata slots:` 行输出每槽 prod/draft/kept；单测与编译通过、未部署（2026-12-02） |
| **`plans/MIXED-SUPERSTEP-C3C4-2026-12-02.md`** | 🆕 **C3/C4（MoE 行合流）0.1.61 实施蓝图**：层对层 superstep 的接口/落点/分阶段（C3a 数据层已完成 + 单测）、数值与性能验收、风险（2026-12-02） |
| **`RERANK-ONLY-REGRESSION-2026-12-02.md`** | 🆕 **1M rerank-only 回归与深埋针 bug 修复**：>262K 单条粘贴文档整轮被排除出检索池（memory=0、自信答错）→ 检索池改为 chunk 级排除，修复后 437K 字符/311K token 深埋针答对（memory=50,504、65 块）；含修复前后对照（2026-12-02） |
| **`C3B-SUPERSTEP-2026-12-02.md`** | 🆕 **C3b（MoE 行合流）实现**：`fuse_extra`（verifier 门铃 host 行 H2D/散射 D2H、chunk−S 余量、`moe_extra_ev`）+ 门步进模式 + `--mixed-batch=superstep` 驱动；空计划路径的语义（全行由 prompt 写、无双算）；编译与 5 组头文件单测通过、**未上 GPU**；含 A 道 superstep 档位与验证/回滚步骤（2026-12-02） |

### services/ — 内网服务接口
| 文件 | 说明 |
|---|---|
| `rag.md` | 内网 bge-m3 / bge-reranker-v2-m3 接口文档 |
| `inference-records.md` | 🆕 **推理记录**：全量推理留档（元信息 + 内容）的设计、接口、存储分层与测试（2026-10-16） |
| `rag-config-testing.md` | 🆕 **改了 RAG 配置怎么验证有效**：L0 生效 → L1 触发 → L2 单针召回 → L3 回归；判定表、A/B 对照、7 个实测陷阱（2026-10-16） |

### 周报/ — 每周工作复盘（skill: weekly-report 的产物）
| 文件 | 说明 |
|---|---|
| `周报-2026-W42.md` | 10-12~10-18 周复盘 |
| `周报-2026-W43.md` | 🆕 **10-19~10-24 周复盘（①学习→②改造转折周）**：观测面与测量口径、瓶颈重估（92.5ms 分解、采样关投机、prefill 串行）、六项受控实验 GO/NO-GO 表、DeepInfer 移植、关键数据表、问题与风险、**下周计划（§八 = 当前下一步权威版）**（2026-10-24） |

### notes/ — 零散笔记（**含密钥，权限 600，不进 git**）
| 文件 | 说明 |
|---|---|
| `仓库.md` | GitHub 建仓命令（内含明文账号密码——建议尽快改用凭据管理） |
| `外部测试.md` | 外部出口 curl 示例（含 API key） |

> 项目内文档不在这里：引擎文档在 `~/Strata/docs/`，RAG 网关权威文档在
> `~/rag-proxy/README.md` 与 `~/rag-proxy/技术文档-RAG网关-2026-10-08.md`、
> `~/rag-proxy/总览-全部文档与现状-2026-10-08.md`，基准报告在 `~/bench/report/REPORT.md`、
> `~/bench/1M上下文精度测试报告-2026-10-07.md`。

## 其它目录

- `tools/` — 工具脚本：`batch-*.py`（批处理实验）、`minio-upload.py`、`qwen3.8-flash-next-download/`（下载套件：guide + 两个 download 脚本 + mtp_fetch.py）
- `bench/deepinfer/` — 10-20 后新增的逐窗口/并行基线脚本族（`parallel_baseline.py`、`ab_lane.py` 等）
- `archive/patches/` — 回滚补丁可重放：`strata-pr559.patch`、`strata-hardening.patch`，以及按日期归档的
  `mtp-varlen-2026-10-21/`、`p0-greedy-default-2026-10-22/`、`p1-placement-2026-10-22/`、
  `p2-row-capacity-2026-10-22/`、`p3-layer-sched-2026-10-22/`、`p4-expert-split-2026-10-22/`、
  `p5-kv-capacity-2026-10-22/`、`rag-off-256k-2026-10-19/` 等
- `archive/binaries/` — 引擎二进制存档（`strata-ssebed-0.1.38-b1-20261018`、`…-b5-mtpvarlen-20261021` 等）
- `archive/snapshots/` — `strata-src-prestageA-1006.tgz`、`qwen3.8-flash-next-download-v2.tar.gz`（不进 git）
- `~/SSEStraBed/` — **引擎改造工作副本**（C++ 源码 + `deploy/switch_engine.py` 切换/回滚工具链 + 各 lane profile）；
  `~/SSEStraBed-engine/` 是 10-21 起 P0–P5 用的干净副本。说明见 `SSEStraBed/README-SSEStraBed.md`、`切换引擎用户手册.md`
- `~/deploy/engines/` — 生产引擎布局：`bin/`（带日期与构建号的二进制目录）、`profiles/`（lane 配置 JSON）、
  `active-{a,b}.env`（当前生效 profile 指针，由 switch_engine 维护）

## 旧路径 → 新路径（2026-10-12 整理）

| 旧（~/ 顶层） | 新 |
|---|---|
| STRATA-DEPLOYMENT.md、Strata-双卡/本Pod部署全景.md、Strata-项目全景描述.md、POD-ENV-NOTES.md | `docs/deployment/` |
| LONG-CONTEXT-RAG-PLAN.md、ENGINE-BATCH-MTP-PLAN.md、方案猜想.md | `docs/plans/` |
| DELIVERY-REPORT-2026-10-06.md、TODO-PLAN-2026-10-06.md、双通道测试报告-2026-10-07.md、上下文召回测试.md、如何复现1M上下文测试.md、pr559-review.md | `docs/reports/` |
| rag.md | `docs/services/` |
| 仓库.md、外部测试.md | `docs/notes/`（600，不进 git） |
| batch-*.py、minio-upload.py、qwen3.8-flash-next-download/ | `tools/` |
| strata-*.patch、strata-pr559-files.txt | `archive/patches/` |
| *.tgz / *-v2.tar.gz | `archive/snapshots/` |
| image/（多模态测试素材） | `bench/data/real_imgs/`（`bench/lib/images.py`、`bench/smoke.py` 已同步改） |
| ds（旧 Claude 配置快照，含 token） | `.claude/settings.json.bak-20261008`（600） |

已删除：顶层 `__pycache__/`；`download-mtp-draft.sh`、`download-qwen3.8-flash-next.sh`、
`mtp_fetch.py`、`download-guide-qwen3.8-flash-next.md`（与 `tools/qwen3.8-flash-next-download/`
内副本逐字节相同，cmp 验证后删除）。
