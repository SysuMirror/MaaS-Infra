# SysuMirror MaaS & Strata Engine (`sse-strata`)

SysuMirror AI 推理与 MaaS 平台完整工程仓，包含 **C++/CUDA 定制推理引擎（Strata Fork）**、**跨模态 MaaS 模型服务层**、**高并发网关 / RAG / 监控 / `/infra` 运维控制台底座层** 及 **上层应用模块**。

---

## 架构分层

```text
sse-strata/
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
│   └── console/     #   /infra AI Infra 运维控制台（Vue 3 + Vite 磨砂玻璃 SPA + 实时遥测 + 57 万请求分析）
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

### 3. `/infra` AI Infra 运维控制台 (`platform/console/`)
- **前端工程**：独立 Vue 3 + Vite 模块化 SPA（`platform/console/web/` → `dist/`），全套自定义磨砂玻璃控件（`GlassSelect` / `GlassInput` / `GlassSwitch` / `GlassSegmented`）与 Q 弹动效，桌面/移动端自适应。
- **全维度观测**：3 秒实时环形遥测、13 项 GPU 硬件指标与显存分段解析、跨容器 GPU 进程归属、主机 CPU/内存/网络、`infer.db` 历史延迟分位（P50/P90/P95/P99）与全量请求检索抽屉。
- **可控运维**：复用主站 OAuth SSO + 管理员白名单、`tools/gpu-ctl.py` 灵活切卡与一键释放、Supervisord 启停、不可变引擎版本切换、白名单环境变量调参、网关热流控与维护模式、11 路实时日志与操作审计。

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

### 构建 `/infra` 前端
```bash
cd platform/console/web
npm install
npm run build
```

### 运行全量回归门禁
```bash
python tools/run_all_tests.py
```

---

## 开发规范
- 根目录规范见 [PROJECT-AGENTS.md](./PROJECT-AGENTS.md)
- 各层细则见 `platform/AGENTS.md`、`maas/llm/AGENTS.md`、`apps/AGENTS.md`、`engine/AGENTS.md`
