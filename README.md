# SysuMirror MaaS-Infra (`SysuMirror/MaaS-Infra`)

SysuMirror AI 推理与 MaaS 平台完整工程仓，包含 **C++/CUDA 定制推理引擎（Strata Fork）**、**跨模态 MaaS 模型服务层**、**高并发网关 / RAG / 监控 / `/infra` 运维控制台与 Pi 运维Agent 底座层** 及 **上层应用模块**。

---

## 架构分层

```text
MaaS-Infra/
├── engine/          # C++/CUDA 推理引擎源码（Strata Fork）
│   ├── src/kv/      #   Refcounted Paged Host KV CoW、Multi-stage HybridPrefixTree
│   ├── src/models/  #   Qwen4-35B-A3B MoE (IQ3_XXS) + Layer-Split 双卡流水线 (P4)
│   ├── src/speculative/ # MTP 投机解码调度
│   └── tests/unit/  #   17 项 CTest 引擎单元测试
├── maas/            # 模型服务层（多模态解耦）
│   ├── llm/         #   Multi-backend 注册表与路由、Strata Serve 适配、profiles/*.example.json
│   ├── vision/      #   人脸识别服务（InsightFace buffalo_l / SCRFD-10GF / ArcFace）
│   └── tts/         #   语音合成适配
├── platform/        # 平台底座层（跨模态共享）
│   ├── gateway/     #   高并发网关（RagHTTPServer 256 连接池 / TCP_NODELAY / RAM 静态缓存 / 断流零放大 / OAuth SSO）
│   ├── rag/         #   窗口守卫、结构化分块、增量语义检索与精排
│   ├── monitor/     #   跨节点 / NVML / cgroup 实时采集
│   ├── search/      #   自建混合搜索与科研检索中台（SQLite FTS5+BM25 / 20+ 官方科研与网页源智能意图路由 / RRF+点击加权 / ar5iv 论文全文速览 + Unpaywall OA PDF + OpenCitations + BibTeX / 标准 MCP Streamable HTTP 留痕 / `/search` AI 搜索门户）
│   └── console/     #   /infra AI Infra 运维控制台（Vue 3 + Vite 磨砂玻璃 SPA + RBAC 分级鉴权 + Pi 运维Agent Sidecar）
├── apps/            # 上层应用模块（Chat / Agent / KB / Tools / Workspace）
├── deploy/          # 启动脚本与 Supervisord 脱敏配置模板
├── tools/           # 运维工具与门禁（gpu-ctl.py、run_all_tests.py、verify_contract.py、压测套件）
└── docs/            # 接口调用文档、新模型接入 SOP、部署与服务规范
```

---

## 核心特性

### 1. 推理引擎加速 (`engine/`)
- **双卡 Layer-Split + P4 并发流水线**：支持单机双 4090D 承载 Qwen4-35B-A3B（IQ3_XXS）+ 1M 长上下文。
- **Refcounted Paged Host KV CoW**：引用计数写时复制块表共享 + 精确写范围 ensure + 懒分配 chunk 池。
- **Multi-stage HybridPrefixTree**：覆盖 GDN + QSA + MTP 状态的多阶段前缀复用，显著降低多轮首字延迟。
- **MTP 投机解码**：高接受率草稿验证，单路解码 ~180–240 tok/s。

### 2. 高并发网关与稳定性 (`platform/gateway/`)
- **抗打爆保护**：预热 `ThreadPoolExecutor(256)` + `TCP_NODELAY`、全局/单客户端公平限流、长上下文排队与 `MSG_PEEK` 断连探活、客户端取消零放大。
- **RAM 静态缓存**：`StaticAssetCache` 零代理跳数直出前端静态资源，支持 ETag / 304 与严格路径穿越防护。

### 3. `/infra` AI Infra 运维控制台与 Pi 运维Agent (`platform/console/`)
- **分级鉴权（RBAC）**：游客/普通用户默认可进入脱敏只读展示模式浏览集群总览、动态拓扑、显卡监控、推理分析与服务健康；管理员（复用主站 OAuth SSO 白名单或 Token 登录）解锁全部调度、13 路日志、治理与运维Agent，所有越权请求由后端强拦截返回 403。
- **前端工程**：独立 Vue 3 + Vite 模块化 SPA（`platform/console/web/` → `dist/`），全套自定义磨砂玻璃控件、动态流光贝塞尔拓扑图、macOS Genie 任务中心浮球、深/浅色主题与移动端自适应。
- **Pi 运维Agent Sidecar (`platform/console/agent/`)**：基于 `@mariozechner/pi-agent-core` + `@mariozechner/pi-ai` 封装，直连自部署多模态 Qwen4-35B-A3B，支持粘贴截图/拖拽附件识图排查、13 个 SRE 工具（只读自动执行 + 高危变更 Human-in-the-Loop 审批弹窗）、实时 Token 速率与上下文占用条、SSE 保活心跳与断线重连。

---

## 快速开始与验证

### 配置模板
复制脱敏示例配置并填入本地密钥与路径（严禁将真实密钥提交入库）：
- `maas/llm/profiles/qwen4-iq3-2gpu.example.json` → `qwen4-iq3-2gpu.json`
- `platform/gateway/runtime/config.example.json` → `config.json`
- `deploy/supervisord.conf.example` → `supervisord.conf`

### 编译 C++ 引擎
```bash
cd engine
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### 构建 `/infra` 前端与运维Agent
```bash
cd platform/console/web && npm install && npm run build
cd ../agent && npm install && node test_agent.mjs
```

### 运行全量回归门禁
```bash
python tools/run_all_tests.py
```

---

## 开发规范
- 根目录规范见 [PROJECT-AGENTS.md](./PROJECT-AGENTS.md)
- 各层细则见 `platform/AGENTS.md`、`maas/llm/AGENTS.md`、`apps/AGENTS.md`、`engine/AGENTS.md`
