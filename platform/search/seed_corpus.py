#!/usr/bin/env python3
"""Polite, strictly-public corpus pre-warmer for Mirror Search Mid-Platform.

Simulates diverse target-user queries across AI/LLM, programming, Linux/Docker ops,
SYSU/Guangzhou/Zhuhai life, academic papers, and everyday productivity tools,
enriching top authoritative public pages into SQLite FTS5 until the DB reaches target size (>= 1.5MB).
Does NOT pollute search_queries or user browser history; strictly enforces public-URL & secret-free gates.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from search.engine import SearchEngine
from search.safety import contains_sensitive_secret, is_public_web_url

SEED_QUERIES = [
    # AI / LLM Inference & Systems
    "SGLang PagedExperts 原理与架构",
    "vLLM PagedAttention 显存管理原理",
    "FlashAttention-3 核心优化",
    "DeepSeek MLA Multi-Head Latent Attention 原理",
    "MoE 混合专家模型 推理优化",
    "Qwen3 本地部署 量化教程",
    "llama.cpp GGUF 量化参数对比",
    "TensorRT-LLM 部署指南",
    "CUDA OOM 显存不足 解决方案",
    "投机解码 Speculative Decoding 原理",
    "Prefix Caching 前缀缓存 大模型推理",
    "KV Cache 量化 INT8 FP8 压缩",
    "MCP Model Context Protocol 协议开发教程",
    "AI Agent ReAct Tool Calling 架构设计",
    "RAG 检索增强生成 混合检索 RRF 重排",
    "PyTorch torch.compile 性能调优",
    "Triton GPU 算子编写入门",
    "NCCL 多卡通信 排查指南",
    "昇腾 Ascend NPU CANN 算子开发",
    "Transformer 位置编码 RoPE 原理",
    # Programming, Debugging & Web Engineering
    "Python asyncio 并发编程 最佳实践",
    "Python FastAPI 异步高性能部署",
    "SQLite FTS5 全文检索 中文分词 BM25",
    "Vue 3 Composition API 响应式原理",
    "Vite 打包优化 分包策略",
    "TypeScript 泛型 高级类型体操",
    "Rust 所有权 生命周期 入门教程",
    "Go 语言 Goroutine 调度器 GMP 模型",
    "C++20 协程 移动语义 智能指针",
    "Git rebase 与 merge 区别 冲突解决",
    "HTTP/2 与 HTTP/3 QUIC 协议对比",
    "WebSocket 与 SSE Server-Sent Events 区别",
    "Redis 缓存穿透 击穿 雪崩 解决方案",
    "MySQL InnoDB 索引 B+树 事务隔离级别",
    "PostgreSQL pgvector 向量检索",
    "CORS 跨域问题 Nginx 反向代理配置",
    "XSS CSRF SSRF Web 安全防御清单",
    "CSP Content-Security-Policy 配置指南",
    "OAuth 2.0 OIDC 单点登录 流程详解",
    "正则表达式 常用匹配规则 速查",
    # Linux / Docker / Cloud-Native Ops
    "Docker 镜像拉取超时 国内加速方案",
    "Docker Compose 多容器编排 实战",
    "Kubernetes Pod 排查 CrashLoopBackOff",
    "Linux 查看端口占用 进程管理 lsof ss",
    "Linux systemd 服务编写 日志查看 journalctl",
    "Linux 磁盘空间满 排查大文件清理",
    "Nginx 负载均衡 反向代理 HTTPS 配置",
    "SSH 隧道 端口转发 免密登录配置",
    "Prometheus Grafana 服务器监控搭建",
    "GPU 监控 nvidia-smi 显存占用排查",
    "Ubuntu 安装 NVIDIA 驱动 CUDA cuDNN",
    "Supervisor 进程守护 配置教程",
    # Campus / SYSU / Guangzhou / Zhuhai / Academic Life
    "中山大学 珠海校区 食堂 攻略推荐",
    "中山大学 软件工程学院 培养方案 课程",
    "中山大学 广州南校园 图书馆 开放时间",
    "广州 周末 好玩 景点 地铁直达推荐",
    "珠海 情侣路 周边 旅游美食攻略",
    "深圳 实习 租房 避坑指南",
    "计算机 研究生 论文阅读 写作工具推荐",
    "LaTeX Overleaf 论文排版 常用模板",
    "Zotero 文献管理 插件配置指南",
    "秋招 后端开发 算法工程师 面试准备",
    "LeetCode 高频算法题 动态规划 图论",
    "操作系 统 进程线程 虚拟内存 面试题",
    "计算机网络 TCP 三次握手 拥塞控制",
    # Everyday Productivity & General Tech Support
    "PDF 转 Word 免费在线工具 推荐",
    "电脑连不上 WiFi 显示无 Internet 解决方法",
    "Windows 11 卡顿 优化设置 教程",
    "macOS 效率软件 Homebrew 终端配置",
    "VS Code 必备插件 远程开发 SSH 配置",
    "Markdown 语法速查 Mermaid 流程图",
    "FFmpeg 视频压缩 剪辑 转码 常用命令",
    "显示器 护眼 选购指南 色域 刷新率",
    "机械键盘 轴体区别 选购推荐",
    "北京 上海 广州 天气预报查询",
    "最近 2026 高分 好看的电影 推荐",
    "高效学习 笔记方法 费曼学习法",
]


def main() -> None:
    target_mb = float(os.environ.get("SEED_TARGET_MB", "1.6"))
    max_enrich = int(os.environ.get("SEED_MAX_ENRICH", "95"))
    os.environ["SYSUMIRROR_DISABLE_LLM_REWRITE"] = "1"

    eng = SearchEngine(enable_llm_rewrite=False)
    db_path = eng.store.db_path

    def db_mb() -> float:
        return (db_path.stat().st_size / (1024.0 * 1024.0)) if db_path.exists() else 0.0

    print(f"[seed] start: db={db_path} size={db_mb():.2f}MB target={target_mb:.2f}MB queries={len(SEED_QUERIES)}", flush=True)
    enriched = 0
    candidate_urls: list[str] = []
    seen_urls: set[str] = set()

    for idx, q in enumerate(SEED_QUERIES, 1):
        try:
            res = eng.search(q, count=8, page=1, mode="live")
            items = res.get("results") or []
            for it in items[:4]:
                u = str(it.get("url") or "")
                if is_public_web_url(u) and u not in seen_urls and not contains_sensitive_secret(u):
                    seen_urls.add(u)
                    candidate_urls.append(u)
            if idx % 10 == 0 or idx == len(SEED_QUERIES):
                st = eng.store.stats()
                print(
                    f"[seed] query {idx}/{len(SEED_QUERIES)}: docs={st['total_indexed_docs']} "
                    f"full={st['full_pages_cached']} db={db_mb():.2f}MB",
                    flush=True,
                )
        except Exception as e:
            print(f"[seed] query {idx} err: {e}", flush=True)
        time.sleep(0.25)

    # Clear query_cache & search_queries so seeded queries don't clutter L1 or fake user trends
    eng.store.clear_query_cache()

    print(f"[seed] enriching up to {max_enrich} public pages from {len(candidate_urls)} candidates (current {db_mb():.2f}MB)...", flush=True)
    for u in candidate_urls:
        if db_mb() >= target_mb or enriched >= max_enrich:
            break
        try:
            eng.fetch_url(u, max_chars=12000, force_refresh=False)
            enriched += 1
            if enriched % 10 == 0:
                st = eng.store.stats()
                print(
                    f"[seed] enriched {enriched}: docs={st['total_indexed_docs']} "
                    f"full={st['full_pages_cached']} db={db_mb():.2f}MB",
                    flush=True,
                )
        except Exception:
            pass
        time.sleep(0.15)

    # Clear search_queries populated by seeding so public user suggestions stay clean
    with eng.store._lock:
        eng.store._conn.execute("DELETE FROM search_queries")
        eng.store._conn.commit()

    st = eng.store.stats()
    print(
        f"[seed] DONE: total_indexed_docs={st['total_indexed_docs']} full_pages={st['full_pages_cached']} "
        f"db_size={db_mb():.2f}MB ({st['db_size_kb']} KB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
