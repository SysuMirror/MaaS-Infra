# 文档索引

> 根目录 `README.md` 是项目展示门面；这里是**完整文档索引**与目录整理记录。
> 2026-10-12 整理只做了移动与引用修正，未改动任何在跑的服务
> （Strata 引擎 8091/8092、RAG 网关 :8080、supervisord、bench 压测台、logs/ 均原位未动）。

## 分类

### 总览（docs/ 根）
| 文件 | 说明 |
|---|---|
| `项目背景与问题总览.md` | 🆕 **团队 / Agent 上手指南（先读这篇）**：背景+架构+名词表+十个待解问题+**可观测性盲区**+**引擎源码入口地图**+硬约束+协作约定（2026-10-15） |
| `项目路线图与待解问题.md` | 🆕 上篇的浓缩版：路线图优先级、已否决方案、**文档冲突/待确认清单**（2026-10-15） |
| `项目定位与服务全景.md` | 我们在做什么、为什么、做到什么程度（使命/约束/全链路/三层并行/RAG 网关/实测水位/瓶颈）。⚠️ 其中「16 核 / 232 GiB」为过时口径，现为 **32 核 / 216 GiB** |

### deployment/ — 部署与环境
| 文件 | 说明 |
|---|---|
| `STRATA-DEPLOYMENT.md` | 部署主文档（架构/规格/API/并发/加固/回滚） |
| `Strata-本Pod部署全景.md` | 单卡全景（引擎机制、token 链路、10 场景基准） |
| `Strata-双卡部署全景.md` | 双卡双通道全景（strata-a 快道 / strata-b 普道） |
| `Strata-项目全景描述.md` | 项目整体描述 |
| `POD-ENV-NOTES.md` | 环境勘察与全程踩坑时间线 |
| `gateway-ops.md` | 🆕 **网关运维手册**：改完 `rag_proxy` 配置怎么重启（配置路径 / supervisorctl 命令 / 重启后五条自检 / 临时实例试跑 / 回滚 / 引擎重启红线）（2026-10-16） |

### plans/ — 方案与计划
| 文件 | 说明 |
|---|---|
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

### services/ — 内网服务接口
| 文件 | 说明 |
|---|---|
| `rag.md` | 内网 bge-m3 / bge-reranker-v2-m3 接口文档 |
| `inference-records.md` | 🆕 **推理记录**：全量推理留档（元信息 + 内容）的设计、接口、存储分层与测试（2026-10-16） |
| `rag-config-testing.md` | 🆕 **改了 RAG 配置怎么验证有效**：L0 生效 → L1 触发 → L2 单针召回 → L3 回归；判定表、A/B 对照、7 个实测陷阱（2026-10-16） |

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
- `archive/patches/` — `strata-pr559.patch`、`strata-hardening.patch`、`strata-pr559-files.txt`（回滚可重放）
- `archive/snapshots/` — `strata-src-prestageA-1006.tgz`、`qwen3.8-flash-next-download-v2.tar.gz`（不进 git）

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
