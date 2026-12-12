#!/usr/bin/env python3
"""Polite, strictly-public multi-domain corpus expander for Mirror Search Mid-Platform.

Expands the SQLite FTS5 public web index across 180+ diverse target-user queries
and enriches up to 220 readable, high-signal public pages with clean script-stripped full text
(skipping anti-bot/login/empty pages, private URLs, and sensitive secrets; never polluting user search history).
"""
from __future__ import annotations

import concurrent.futures
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from search.engine import SearchEngine
from search.safety import contains_sensitive_secret, is_public_web_url

SEED_QUERIES = [
    # 1. AI / LLM Inference, Training & Agent Architecture
    "SGLang PagedExperts 原理与架构",
    "SGLang RadixAttention 前缀缓存原理",
    "vLLM PagedAttention 显存管理原理",
    "FlashAttention-3 核心改进与 FP8 加速",
    "DeepSeek MLA Multi-Head Latent Attention",
    "DeepSeek R1 GRPO 强化学习训练原理",
    "MoE 混合专家模型 负载均衡与推理加速",
    "Qwen3 本地部署 Ollama vLLM 教程",
    "llama.cpp GGUF 量化 Q4_K_M Q8_0 对比",
    "TensorRT-LLM 部署 FP8 推理性能调优",
    "CUDA OOM 显存不足 排查与优化方案",
    "投机解码 Speculative Decoding Medusa Eagle",
    "KV Cache 压缩 INT8 FP8 量化方案",
    "AWQ GPTQ SmoothQuant 大模型量化对比",
    "LoRA QLoRA 大模型微调参数配置指南",
    "MCP Model Context Protocol 开发指南",
    "AI Agent ReAct Function Calling 工具调用",
    "RAG 混合检索 BM25 向量 RRF 重排",
    "LangGraph AutoGen CrewAI Agent 框架对比",
    "PyTorch torch.compile CUDA Graph 加速",
    "Triton GPU 算子编写 矩阵乘法示例",
    "NCCL 多卡分布式通信 Ring AllReduce",
    "PD 分离 Prefill Decode 大模型推理架构",
    "Continuous Batching 连续批处理 调度原理",
    "昇腾 Ascend NPU CANN AscendC 算子优化",
    "Transformer RoPE 旋转位置编码 长度外推",
    "多模态大模型 Vision Encoder ViT 架构",
    "Diffusion Model Flux SDXL 推理加速",
    "大模型评测基准 MMLU GSM8K HumanEval",
    "上下文窗口 1M 长文本 Attention 优化",
    # 2. Backend, Distributed Systems & Databases
    "Python asyncio 异步并发 EventLoop 原理",
    "Python FastAPI Uvicorn 高并发部署优化",
    "Python GIL 全局解释器锁 多进程优化",
    "SQLite FTS5 全文检索 WAL 并发调优",
    "Redis 分布式锁 缓存穿透 击穿 雪崩",
    "Redis 持久化 RDB AOF 混合持久化",
    "MySQL InnoDB B+树索引 事务隔离级别 MVCC",
    "MySQL 慢查询排查 Explain 执行计划分析",
    "PostgreSQL pgvector 向量检索 HNSW 索引",
    "Kafka 高吞吐原理 零拷贝 分区消费组",
    "gRPC Protobuf 流式通信 性能优化",
    "Go 语言 Goroutine GMP 调度器原理",
    "Go 语言 内存逃逸 GC 三色标记",
    "Rust 所有权 借用检查 生命周期教程",
    "Rust Tokio 异步运行时 实战指南",
    "C++20 协程 移动语义 智能指针 最佳实践",
    "C++ 内存对齐 Cache Line 伪共享优化",
    "Java JVM 垃圾回收 G1 ZGC 调优",
    "分布式一致性 Raft Paxos 协议原理",
    "微服务 熔断 限流 令牌桶 漏桶算法",
    "Elasticsearch 倒排索引 BM25 相关性调优",
    "ClickHouse 列式存储 实时分析 OLAP",
    # 3. Frontend, Web Engineering & Security
    "Vue 3 Composition API 响应式 Proxy 原理",
    "React 19 Server Components Fiber 架构",
    "Vite 打包优化 Tree Shaking 分包策略",
    "TypeScript 高级类型 泛型工具类型总结",
    "CSS Grid Flexbox 现代响应式布局指南",
    "Tailwind CSS 暗黑模式 设计系统搭建",
    "HTTP/2 多路复用 HTTP/3 QUIC 协议原理",
    "WebSocket 与 SSE Server-Sent Events 对比",
    "浏览器渲染流水线 重排 重绘 合成层优化",
    "Web 性能优化 LCP CLS INP 核心指标",
    "CORS 跨域原理与 Nginx 反向代理配置",
    "XSS CSRF SSRF Web 安全漏洞防御指南",
    "CSP Content-Security-Policy 严格策略配置",
    "OAuth 2.0 OIDC JWT 单点登录安全实践",
    "HTTPS TLS 1.3 握手流程与证书配置",
    "PWA Service Worker 离线缓存实践",
    # 4. Linux, Docker, Kubernetes & SRE Operations
    "Docker 镜像拉取超时 国内加速源配置",
    "Docker 多阶段构建 镜像体积瘦身技巧",
    "Docker Compose 多服务网络编排实战",
    "Kubernetes Pod CrashLoopBackOff 排查指南",
    "Kubernetes Service Ingress 网络转发原理",
    "Linux 查看端口占用 lsof ss netstat 对比",
    "Linux 性能排查 top htop perf strace 指南",
    "Linux systemd 服务编写 journalctl 日志",
    "Linux 磁盘空间满 du ncdu 清理大文件",
    "Linux eBPF 内核追踪 观测实践入门",
    "Nginx 反向代理 负载均衡 流式 SSE 关闭缓冲",
    "SSH 隧道 端口转发 ProxyJump 免密配置",
    "Prometheus Grafana Node Exporter 监控搭建",
    "GPU 监控 nvidia-smi DCGM 显存泄漏排查",
    "Ubuntu 安装 NVIDIA 驱动 CUDA cuDNN 踩坑",
    "Supervisor 进程守护 自动重启 日志轮转",
    "Git rebase cherry-pick bisect 团队协作规范",
    "GitHub Actions CI/CD 自动化构建部署",
    "Shell 脚本 Bash 常用文本处理 awk sed grep",
    "iptables nftables 防火墙端口安全配置",
    # 5. Computer Science Fundamentals & Career/Interview
    "操作系统 进程 线程 协程 上下文切换",
    "操作系统 虚拟内存 分页分段 页面置换算法",
    "计算机网络 TCP 三次握手 四次挥手 拥塞控制",
    "计算机网络 DNS 解析过程 CDN 加速原理",
    "数据结构 红黑树 跳表 哈希表 堆实现",
    "算法 动态规划 背包问题 最长公共子序列",
    "算法 图论 最短路径 Dijkstra 拓扑排序",
    "系统设计 短链服务 秒杀系统 架构方案",
    "系统设计 搜索引擎 爬虫 倒排索引 排序架构",
    "秋招 后端开发 算法工程师 简历与面试攻略",
    "计算机 研究生 论文阅读 复现 实验记录技巧",
    "LaTeX Overleaf IEEE ACM 论文排版模板",
    "Zotero 文献管理 同步 插件配置推荐",
    "如何撰写高质量技术架构设计文档 RFC",
    # 6. SYSU / Guangzhou / Zhuhai Campus & Local Life
    "中山大学 珠海校区 食堂 荔园 榕园 攻略推荐",
    "中山大学 软件工程学院 培养方案 课程介绍",
    "中山大学 广州南校园 图书馆 开放时间预约",
    "中山大学 东校园 大学城 交通 美食指南",
    "广州 周末 好玩 景点 地铁直达 宝藏去处",
    "广州 美食 老字号 早茶 糖水 推荐攻略",
    "广州 博物馆 美术馆 免费预约 展览攻略",
    "珠海 情侣路 日月贝 海边 旅游美食攻略",
    "珠海 唐家湾 淇澳岛 周末骑行 游玩推荐",
    "深圳 南山 福田 实习 租房 避坑指南",
    "粤港澳大湾区 城际高铁 广珠城轨 购票指南",
    # 7. Everyday Productivity, Tools & Troubleshooting
    "PDF 转 Word 免费在线工具 推荐对比",
    "电脑连不上 WiFi 显示无 Internet 解决方法",
    "Windows 11 蓝屏 卡顿 优化设置教程",
    "macOS 开发者环境 Homebrew iTerm2 OhMyZsh",
    "VS Code Remote SSH 远程开发插件推荐",
    "Cursor Windsurf Claude Code AI 编程技巧",
    "Markdown 语法速查 Mermaid 流程图 时序图",
    "FFmpeg 视频压缩 剪辑 转码 GIF 常用命令",
    "正则表达式 常用邮箱 URL 手机号 匹配速查",
    "显示器 护眼 4K 高刷 色域 选购指南",
    "机械键盘 轴体区别 办公编程 选购推荐",
    "NAS 家庭服务器 搭建 影音备份方案",
    "Obsidian Notion 个人知识库 搭建方法",
    "费曼学习法 番茄工作法 高效专注技巧",
    "2026 高分 好看的电影 科幻 悬疑 推荐片单",
    "豆瓣 高分 计算机经典书籍 推荐书单",
    "北京 上海 广州 深圳 天气预报查询",
    "笔记本电脑 轻薄本 游戏本 显卡性能天梯",
    "手机 拍照 续航 性价比 选购对比指南",
    "家用路由器 WiFi 7 组网 Mesh 选购攻略",
    # 8. Open Source, Science & Tech Trends
    "Hugging Face Transformers 加速下载镜像",
    "开源协议 MIT Apache 2.0 GPL 区别对比",
    "WebAssembly WASM 浏览器高性能计算应用",
    "SQLite DuckDB 本地数据分析 性能对比",
    "Cloudflare Workers 边缘计算 无服务器架构",
    "量子计算 量子比特 纠错 最新进展科普",
    "人形机器人 具身智能 VLA 模型 技术趋势",
    "自动驾驶 端到端 规划控制 BEV 感知原理",
    "新能源 固态电池 充电技术 最新进展",
    "低空经济 无人机 飞控算法 行业应用",
    "芯片制程 光刻机 HBM 高带宽显存 原理",
    "RISC-V 开源指令集 生态发展现状",
    "密码学 对称加密 AES 非对称 RSA 哈希 SHA256",
    "音视频 WebRTC 实时通信 低延迟推流原理",
    "计算机图形学 光线追踪 Vulkan WebGPU 入门",
]


def main() -> None:
    target_mb = float(os.environ.get("SEED_TARGET_MB", "18.0"))
    max_enrich = int(os.environ.get("SEED_MAX_ENRICH", "220"))
    os.environ["SYSUMIRROR_DISABLE_LLM_REWRITE"] = "1"

    eng = SearchEngine(enable_llm_rewrite=False)
    db_path = eng.store.db_path

    def db_mb() -> float:
        total = 0
        for p in (db_path, Path(str(db_path) + "-wal")):
            if p.exists():
                total += p.stat().st_size
        return total / (1024.0 * 1024.0)

    print(
        f"[seed] start: db={db_path} size={db_mb():.2f}MB target={target_mb:.2f}MB "
        f"queries={len(SEED_QUERIES)} max_enrich={max_enrich}",
        flush=True,
    )
    candidate_urls: list[str] = []
    seen_urls: set[str] = set()

    for idx, q in enumerate(SEED_QUERIES, 1):
        try:
            res = eng.search(q, count=10, page=1, mode="live")
            for it in (res.get("results") or [])[:5]:
                u = str(it.get("url") or "")
                if is_public_web_url(u) and u not in seen_urls and not contains_sensitive_secret(u):
                    seen_urls.add(u)
                    candidate_urls.append(u)
            if idx % 15 == 0 or idx == len(SEED_QUERIES):
                st = eng.store.stats()
                print(
                    f"[seed] query {idx}/{len(SEED_QUERIES)}: docs={st['total_indexed_docs']} "
                    f"full={st['full_pages_cached']} cands={len(candidate_urls)} db={db_mb():.2f}MB",
                    flush=True,
                )
        except Exception as e:
            print(f"[seed] query {idx} err: {e}", flush=True)
        time.sleep(0.22)

    # Clear temporary L1 query_cache and seeded search_queries so user privacy & hotlist stay clean
    eng.store.clear_query_cache()
    with eng.store._lock:
        eng.store._conn.execute("DELETE FROM search_queries")
        eng.store._conn.commit()

    # Concurrent polite full-text enrichment (4 workers) so SQLite FTS5 gets rich searchable full pages!
    print(f"[seed] enriching up to {max_enrich} readable public pages from {len(candidate_urls)} candidates...", flush=True)
    enriched = 0
    skipped = 0

    def _enrich_one(url: str) -> bool:
        try:
            r = eng.fetch_url(url, max_chars=12000, force_refresh=False)
            return not bool(r.get("unreadable")) and int(r.get("chars") or 0) >= 200
        except Exception:
            return False

    batch = candidate_urls[: max_enrich * 2]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for ok in pool.map(_enrich_one, batch):
            if ok:
                enriched += 1
            else:
                skipped += 1
            if (enriched + skipped) % 25 == 0:
                st = eng.store.stats()
                print(
                    f"[seed] enrich progress: ok={enriched} skip={skipped} "
                    f"docs={st['total_indexed_docs']} full={st['full_pages_cached']} db={db_mb():.2f}MB",
                    flush=True,
                )
            if enriched >= max_enrich or db_mb() >= target_mb:
                break

    # Checkpoint WAL cleanly into main DB file so disk footprint is accurate
    with eng.store._lock:
        try:
            eng.store._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except Exception:
            pass
        eng.store._conn.execute("DELETE FROM search_queries")
        eng.store._conn.commit()

    st = eng.store.stats()
    print(
        f"[seed] DONE: total_indexed_docs={st['total_indexed_docs']} full_pages={st['full_pages_cached']} "
        f"enriched={enriched} skipped={skipped} db_size={db_mb():.2f}MB ({st['db_size_kb']} KB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
