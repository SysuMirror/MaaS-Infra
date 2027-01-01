#!/usr/bin/env python3
"""Strata RAG 入口代理（P0）
================================================================================
放在 Strata 服务之前（客户端 → :8080 → 引擎回环 :8090），当对话超过模型窗口时，把"更早的历史"换成
"检索出来的片段"，让上下文始终落在原生 262144 以内；短对话原样透传（零改动）。

设计要点（对应 LONG-CONTEXT-RAG-PLAN.md §1）：
  * 零侵入：只改写 messages，其余请求/响应（含 SSE 流式、工具调用、图片）原样透传；
  * **结构优先的分块**（2026-10-08 重写）：先把 messages 解析成"回合"（用户输入 → agent 工具调用
    → 工具返回 → agent 回答），块只在回合内部切、**绝不跨回合**；回合内相邻的小单元合并成一块，
    只有单条消息本身超预算才按 行→段→句 的自然边界再切（重叠也只带整行/整句）。按长度硬切会把
    工具返回和产生它的工具调用劈开、把回合从中间截断，检索带回的就是无出处的碎片——那正是
    1M 精度报告 §2.6 "张冠李戴"的根因之一。块边界只由本条消息自己的结构决定，邻居长度变化不再
    让边界漂移，所以逐轮追加历史时旧块哈希恒定、嵌入向量直接复用；
  * 增量嵌入：内容按哈希去重，后台异步嵌入（bge-m3，内网服务），请求路径永不等嵌入；
  * 检索：向量召回 top-K → bge-reranker-v2-m3 重排 → 分数 = 重排 + 时近衰减 + 结构权重
    → MMR 去冗余 → **结构补全**（选中的块带上同消息其余分段与回合锚点）→ 按 score/token 贪心填满预算；
  * 组装：**系统提示词逐字保留在最前**（Anthropic 的 body["system"] 与 OpenAI 的 role=system 消息
    都顾到）+ 检索块（更早历史，按原始次序渲染并带回合结构标签）+ **最近逐字窗口（回合对齐，
    不会停在回合中间）**；**检索块在 TTL 内保持稳定**（前缀缓存友好），只在 TTL 到期 / 窗口将满
    （compaction）时重建；
  * 缓存：嵌入（内容哈希，永久）/ 重排（查询+候选哈希，TTL）/ 组装（会话级，TTL）——全部在内存；
  * 降级：嵌入/重排不可用时退化为"只保留最近窗口"，绝不因为 RAG 失败而让请求失败。

运行：  ~/Strata/.venv/bin/python ~/rag-proxy/rag_proxy.py [--config config.json]
测试：  ~/Strata/.venv/bin/python ~/rag-proxy/test_rag_proxy.py
运行记录/交接：见同目录 README.md
"""
from __future__ import annotations

import argparse
import errno
import base64
import hashlib
import ipaddress
import hmac
import html
import json
import math
import os
import queue
import re
import shlex
import shutil
import select
import signal
import socket
import struct
import subprocess
import sys
import threading
import wave
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if "/home/cloud" not in sys.path:
    sys.path.insert(0, "/home/cloud")
from maas.llm.backends.registry import BackendRegistry as _BackendRegistry
from maas.llm import router as _llm_router_mod
from maas.llm.router import LLMRouter as _LLMRouter, split_reasoning_content
from maas.tts import client as _maas_tts
from maas.vision import client as _maas_vision
from monitor.services import ServiceMonitor as _ServiceMonitor, parse_prom as _parse_prom, svc_root as _svc_root
from gateway import agent_routes as _gw_agent
from gateway import auth_routes as _gw_auth
from gateway import hub_routes as _gw_hub
from gateway import tts_routes as _gw_tts
from gateway.http_server import RagHTTPServer
from gateway.static_cache import StaticAssetCache
from console.routes import handle_infra_request as _handle_infra_request, is_infra_path as _is_infra_path, start_console_telemetry as _start_console_telemetry
from search.routes import handle_search_web_request as _handle_search_web_request, is_search_web_path as _is_search_web_path
from rag import chunking as _rag_chunking
from rag import context_engine as _rag_ctx
from rag import window_guard as _rag_wg
from rag.chunking import Chunk, Turn, Unit, _pack, classify, parse_turns, trim_at_line_tail
from rag.context_engine import (
    _chunk_in_recent,
    _lexical_top,
    _query_terms,
    _split_segments,
    _stride_sample,
    cosine_matrix,
    render_block,
    role_weight,
    session_key,
)
from rag.window_guard import (
    _CJK_RE,
    _CTX_WIN_RE,
    _DIGIT_RE,
    _IMAGE_TYPES,
    _OVERFIT_RE,
    _PROMPT_TOK_RE,
    count_image_blocks,
    http_json,
    message_text,
    overfit_info,
    overfit_room,
    patch_max_tokens,
    qwen_thinking_sampling,
    sha1,
)
from apps.chat.store import (
    CHAT_MAX_BYTES,
    CHAT_STORE_DIR,
    ChatStore as _ChatStore,
    chat_key as _chat_key,
)
from apps.tools import web_tools as _web_tools
from apps.tools.web_tools import bing_rss_search as _bing_rss_search
from apps.workspace.files import (
    SKILL_MAX as _SKILL_MAX,
    WS_HIDE_PARTS,
    WS_HIDE_SUFFIX,
    WorkspaceFiles as _WorkspaceFiles,
    ws_safe as _ws_safe,
)
from apps.kb.store import (
    KB_CHUNK,
    KB_MAX_CHARS,
    KB_OVERLAP,
    KnowledgeBaseStore as _KnowledgeBaseStore,
    chunk_text as _chunk_text,
)
from apps.agent.runner import (
    AGENT_KEEP_S,
    AGENT_MAX_ROUNDS,
    AGENT_TOOL_SCHEMAS,
    CONTINUE_HINT_FOR_AGENT,
    EMPTY_HINT_FOR_AGENT,
    AgentRunner as _AgentRunner,
    normalize_image_size as _agent_image_size,
)
from apps.workspace.sandbox import (
    DEFAULT_SANDBOX as _DEFAULT_SANDBOX,
    SandboxManager as _SandboxManager,
    gpu_pressure,
    pid_alive as _pid_alive,
    write_project_files as _write_project_files,
)

import ssecho_auth                      # 集市 OAuth 登录 + 会话 Cookie（同目录，见 ssecho_auth.py）
import infer_store                      # 推理记录：元信息 + 全部内容留档（对象存储为主，本机做缓存）
import mcp_client                       # 远程 MCP 客户端（JSON-RPC over HTTP）
import doc_extract                      # 文档自动识别/抽取：PDF/DOCX/XLSX/XLS/CSV/文本 -> 可读文本或页面图

import numpy as np

# ----------------------------------------------------------------------------- config

DEFAULTS = {
    "listen_host": "0.0.0.0",
    "listen_port": 8081,
    "upstream": "http://127.0.0.1:8080",
    # 人脸服务（独立进程，只监听回环；公网只从 /face/* 进来）
    "face_upstream": "http://127.0.0.1:8095",
    "face_max_body_mb": 64,
    "api_key_file": "/home/cloud/logs/strata-api-key.txt",
    # 集群 DNS 是稳定入口；Pod IP 会随重建漂移（10.42.0.166/.138 曾是最新实测地址）。
    "embed_url": "http://group-embeding.clouds.svc.cluster.local:8080/v1/embeddings",
    "embed_model": "bge-m3",
    "rerank_url": "http://group-reranker.clouds.svc.cluster.local:8080/v1/rerank",
    # 窗口与预算（token）
    "rag_enabled": True,                    # false = 关闭检索组装，纯透传；有效上下文回到引擎原生 256K
    # 文档预处理（与 RAG 开关无关，RAG 关闭时也生效）：上游直接发 PDF/DOCX/XLSX 时在网关抽成文本，
    # 扫描件渲染成页面图，并按剩余上下文预算截断——引擎从不截断，超窗即 400。
    "documents": {
        "enabled": True,
        "allow_urls": False,                 # 公网网关默认不替客户端抓 URL（防 SSRF）；用 base64/file_data
        "max_file_mb": 20,
        "max_tokens": 120000,               # 单个请求里文档文本的总预算上限
        "reserve_tokens": 4096,             # 给对话/系统提示留的安全余量
        "truncate_head_ratio": 0.7,         # 超预算时保留头部 70% + 尾部 30%
        "min_text_chars": 200,              # 多页 PDF 文字层过少的辅助判据（单页短文本不会误判为扫描件）
        "pdf_render_scanned": True,
        "max_pages": 8,                     # 扫描件最多渲染页数（每页约 1024 image token）
        "page_tokens": 1024,
        "pdf_dpi": 150,
        "max_image_side": 2048,
        "max_xlsx_rows": 500,
        "max_xlsx_cols": 30,
    },
    "max_context": 262144,
    "ctx_slack": 8,
    "gen_reserve_default": 8192,
    "gen_reserve_max": 32768,
    "recent_window_tokens": 65536,          # 最近逐字保留的窗口
    "memory_min_tokens": 4096,              # 低于此值不检索（没必要）
    # 分块（结构优先：先解析回合，块不跨回合；只有单条消息超预算才按 行→段→句 再切）
    "chunk_tokens": 768,
    "chunk_overlap_tokens": 128,
    "structure_chunking": True,             # false = 退回旧的按长度硬切（A/B 对照用）
    "context_expand_ratio": 0.25,           # 检索块预算里留给"结构补全"（同消息分段/回合锚点）的比例
    # 组装块复用判据（2026-10-08）：TTL 内复用是前缀缓存友好的关键，但只看时间会让提问阶段拿到
    # 灌入阶段为别的查询建好的旧块。判据 = **这个块对当前问题还有没有用**，用重排器判定（见 README §5e：
    # 嵌入余弦分不开"句式相同的事实块"，实测 0.70 vs 0.48；重排器 0.80 vs 0.0004）。
    "block_drift_rebuild": True,
    "block_relevance_min": 0.30,            # 块内最好的块对当前问题的重排分低于此 → 块没覆盖 → 重建
    "block_check_docs": 128,                # 判据只重排块内优先级最高的这么多块
    "block_check_chars": 600,               # 每块只取前这么多字符（判相关性够用，且便宜）
    "chars_per_token": 2.5,                 # 估算用（精确计数走 /v1/messages/count_tokens）
    # 窗口守卫（2026-10-08）：引擎对 prompt + max_tokens + 8 > 窗口 **直接 400、从不截断**，所以
    # "估算"必须是**上界**（宁可高估），计数残差要留余量，图片要按引擎的展开方式数。
    # 每类字符的 tok/char 上界（对真引擎 count_tokens 标定，实测值见 README §5f）：
    "tok_per_char_cjk": 1.05,               # 实测最坏 1.00（单字重复/生僻字）；中文散文 0.51
    "tok_per_char_digit": 1.05,             # 实测 1.00（数字串）
    "tok_per_char_other": 0.70,             # 实测最坏 0.63（中英混排）；随机词 0.47、代码 0.39、英文 0.19
    "msg_overhead_tokens": 8,               # 实测：模板固定 ~45 + 每消息 ~6.7
    "image_tokens": 1024,                   # 引擎把一张图展开成 ~230–800 token，而 count_tokens 只数 1 个
    "clamp_margin_tokens": 512,             # 计数与引擎实际渲染的残差（固定部分）
    "clamp_margin_div": 64,                 # 再加 prompt/64（~1.6%）的比例残差
    "retry_on_overfit": True,               # 引擎仍报 400 超窗时，照引擎报的余量压 max_tokens 重试一次
    # 思考预算守卫（2026-10-08）：客户端没表达过思考偏好时，给"答复"留一份预留量，把思考上限压到
    # max_tokens - 预留。引擎在思考到达预算时会自己收尾并接着回答（serve/server.py 的 REASONING_WRAP_UP），
    # 不补的话思考会一路吃到上限、答复一个 token 都不剩——实测 strata-a 173 次 + strata-b 81 次。
    "thinking_budget_guard": True,          # false = 不碰任何请求（回到改动前行为）
    "answer_reserve_tokens": 4096,          # 保证"答复"至少有这么多 token 的空间
    "answer_reserve_div": 3,                # 但也只取 max_tokens 的 1/3（小上限的请求同样要留得出）
    # 检索
    "retrieve_candidates": 200,
    "rerank_candidates": 50,
    "mmr_lambda": 0.7,
    "score_w_rerank": 0.55,
    "score_w_recency": 0.30,
    "score_w_role": 0.15,
    # 缓存（秒）
    "assembly_ttl_s": 10800,                # 组装结果 3h
    "rerank_cache_ttl_s": 10800,
    "session_ttl_s": 86400,                 # 会话 24h
    "embed_batch": 16,
    "embed_timeout_s": 30,
    "rerank_timeout_s": 30,
    "count_timeout_s": 10,
    # 客户端连接超时（秒）：keep-alive 空闲/慢客户端读写超过它就掐掉该连接。没有它线程会永远阻塞在
    # readline()/sendall 上——2026-11-01 实测积到 334 条 ESTABLISHED、411 线程、FD 695/1024。0=关闭。
    "client_timeout_s": 180,
    "max_sessions": 64,
    "debug": False,
    # 并发监控（GET /concurrency，见本文件"并发监控"段）：通道显示名与状态轮询间隔
    "lane_poll_s": 2,
    "lane_labels": {},
    # 每个用户的 LLM Lab 模板：首次访问工作空间时拷一份到 <uid>/llm-study-lab。
    # 模板本身只读使用，用户改的是自己的副本；重置会重新拷一份。
    "lab": {
        "template": "/home/cloud/apps/workspace/runtime/llm-study-lab",
        "dirname": "llm-study-lab",
        "python": "/home/cloud/apps/workspace/runtime/llm-lab/.venv/bin/python",
        "gpu": "2",
        "enabled": True,
    },
    # 胡桃音色：Voice Studio 的专用 worker（9882）已经常驻加载 run 122 的权重。
    # 本 Pod 通过 SSH 隧道把 127.0.0.1:9882 映射到那台 pod（supervisor 的 tts-tunnel）。
    "tts": {
        "base_url": "http://group-gpt-sovits.clouds.svc.cluster.local:8080",
        "local_url": "http://127.0.0.1:9882",
        "cache_dir": "/home/cloud/logs/tts-cache",
        "max_chars": 1200,
        "voice": {
            "id": "hutao",
            "name": "胡桃",
            "ref_audio": "/home/cloud/voice-studio/data/runs/122/ref/reference.wav",
            "prompt_text": "明白了吗布补炉",
            "prompt_lang": "zh",
            "text_lang": "zh",
        },
    },
}


def load_config(path: str | None) -> dict:
    cfg = dict(DEFAULTS)
    if path and Path(path).exists():
        cfg.update(json.loads(Path(path).read_text(encoding="utf-8")))
    return cfg


CFG: dict = {}
API_KEY = ""
OAUTH: "ssecho_auth.OAuth | None" = None      # 集市登录（main 里按配置初始化）
START_TS = time.time()

# ----------------------------------------------------------------------------- 统计与日志

COUNTERS = {
    "requests": 0, "passthrough": 0, "assembled": 0, "degraded": 0, "no_rag": 0,
    "embeds_queued": 0, "embeds_done": 0, "embed_errors": 0,
    "rerank_calls": 0, "rerank_cache_hits": 0,
    "assembly_reused": 0, "assembly_rebuilt": 0, "block_rebuilds": 0,
    "upstream_errors": 0, "upstream_failover": 0, "overfit_retries": 0, "overfit_failures": 0,
    "window_guard_rejects": 0,
    "documents_parsed": 0, "documents_chars": 0, "documents_truncated": 0,
    "documents_images": 0, "documents_errors": 0,
    "client_disconnects": 0, "body_413_rejects": 0,
    "rate_limited_429": 0, "inflight_503_rejects": 0, "long_queue_rejects": 0,
    "ws_upgrades": 0, "ws_upgrade_failures": 0, "ws_auth_rejected": 0, "ws_tunnel_errors": 0,
}


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def dbg(*a):
    if CFG.get("debug"):
        log(*a)


# ----------------------------------------------------------------------------- 工具

def est_tokens(text: str) -> int:
    return _rag_wg.est_tokens(text, CFG)


_BACKEND_REG_CACHE: tuple[str, _BackendRegistry] | None = None


def backend_registry() -> _BackendRegistry:
    """构造并缓存 MaaS-LLM 多后端注册表（配置变化时自动刷新，100% 向后兼容）。"""
    global _BACKEND_REG_CACHE
    sig = json.dumps(
        {
            "u": CFG.get("upstream"),
            "us": CFG.get("upstreams"),
            "mr": CFG.get("model_routes"),
            "ll": CFG.get("lane_labels"),
            "bk": CFG.get("backend_kinds"),
            "bs": CFG.get("backends"),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    if _BACKEND_REG_CACHE is None or _BACKEND_REG_CACHE[0] != sig:
        _BACKEND_REG_CACHE = (sig, _BackendRegistry.from_gateway_config(CFG))
    return _BACKEND_REG_CACHE[1]


# [SSE 2026-12-10] LLM 上游路由/粘性最少负载/双道调度/容灾/推理解析已剥离至 /home/cloud/maas/llm/router.py；
# 此处保留原符号薄委托，保证全量接口与既有单测 100% 兼容。
_LLM_ROUTER = _LLMRouter(
    get_cfg=lambda: CFG,
    get_api_key=lambda: API_KEY,
    get_backend_registry=backend_registry,
    lane_label_fn=lambda u: lane_label(u),
    log_fn=log,
    http_json_fn=http_json,
    reap_stale_fn=lambda: _reap_stale_entries(),
    upstreams_fn=lambda: upstreams(),
    upstream_alive_fn=lambda u, **kw: upstream_alive(u, **kw),
)
_STICKY = _LLM_ROUTER.sticky
_STICKY_LOCK = _LLM_ROUTER.sticky_lock
_STICKY_MAX = _LLM_ROUTER.sticky_max
LANE_CACHE = _LLM_ROUTER.lane_cache
LANE_LOCK = _LLM_ROUTER.lane_lock
_up_ok_cache = _LLM_ROUTER.up_ok_cache


def upstreams() -> list[str]:
    return _LLM_ROUTER.default_upstreams()


def _lane_load(u: str) -> float:
    return _LLM_ROUTER.lane_load(u)


def pick_upstream(key: str) -> str:
    return _LLM_ROUTER.pick_upstream(key)


def lane_slots(u: str):
    return _LLM_ROUTER.lane_slots(u)


def lane_has_room(u: str) -> bool:
    return _LLM_ROUTER.lane_has_room(u)


def _sched_cfg() -> dict:
    return _LLM_ROUTER.sched_cfg()


def _sched_lanes() -> tuple[str, str]:
    return _LLM_ROUTER.sched_lanes()


def _lane_state(u: str) -> tuple[int, int]:
    return _LLM_ROUTER.lane_state(u)


def _reserve_slots_now() -> int:
    return _LLM_ROUTER.reserve_slots_now()


def _is_fast_model(model: str | None) -> bool:
    return _LLM_ROUTER.is_fast_model(model)


def schedule_lane(model: str | None, key: str) -> str | None:
    return _LLM_ROUTER.schedule_lane(model, key)


def preferred_upstream(key: str) -> str:
    return _LLM_ROUTER.preferred_upstream(key)


def stream_xiaoqiu_reasoning(handler, r, rec=None):
    return _llm_router_mod.stream_xiaoqiu_reasoning(handler, r, rec=rec, capture_fn=infer_store.capture)


def route_upstream(model: str | None, key: str) -> str:
    return _LLM_ROUTER.route_upstream(model, key)


def lane_ready(u: str) -> bool:
    return _LLM_ROUTER.lane_ready(u)


def upstream_ok(u: str) -> bool:
    return _LLM_ROUTER.upstream_ok(u)


def upstream_alive(u: str, ttl: float = 2.0, timeout: float = 0.4) -> bool:
    return _LLM_ROUTER.default_upstream_alive(u, ttl=ttl, timeout=timeout)


def failover_upstream(dead: str) -> str | None:
    return _LLM_ROUTER.failover_upstream(dead)


# [SSE 2026-12-10] 窗口守卫 / 结构分块 / 长上下文 RAG 引擎已剥离至 /home/cloud/platform/rag/；
# 此处保留原符号薄委托，保证全量接口与既有单测 100% 兼容。


def text_tokens_upper(text: str) -> int:
    return _rag_wg.text_tokens_upper(text, CFG)


def image_allowance(messages: list) -> int:
    return _rag_wg.image_allowance(messages, CFG)


def est_prompt_tokens(messages: list, extra_text: str = "", imgs: int | None = None) -> int:
    return _rag_wg.est_prompt_tokens(messages, CFG, extra_text=extra_text, imgs=imgs)


def count_margin(prompt_tokens: int) -> int:
    return _rag_wg.count_margin(prompt_tokens, CFG)


def lane_window(up: str | None = None) -> int:
    return _rag_wg.lane_window(up, CFG, LANE_CACHE, LANE_LOCK)


def clamp_max_tokens(req: dict, prompt_tokens: int, window: int | None = None) -> tuple[dict, bool]:
    return _rag_wg.clamp_max_tokens(req, prompt_tokens, CFG, window=window)


def thinking_guard(req: dict) -> tuple[dict, bool]:
    return _rag_wg.thinking_guard(req, CFG)


def refit_thinking_budget(req: dict) -> dict:
    return _rag_wg.refit_thinking_budget(req, CFG)


def overfit_error(info: dict) -> dict:
    return _rag_wg.overfit_error(info, CFG)


def log_ctx(req: dict, prompt_tokens: int, mode: str, extra: dict | None = None,
            was_total: int | None = None, clamped: bool = False, window: int | None = None):
    _rag_wg.log_ctx(req, prompt_tokens, mode, CFG, log, extra=extra,
                    was_total=was_total, clamped=clamped, window=window)


_TOKEN_COUNTER = _rag_wg.TokenCounter(lambda: CFG, lambda: API_KEY, dbg_fn=dbg, http_json_fn=http_json)
_COUNT_CACHE = _TOKEN_COUNTER.cache
_COUNT_LOCK = _TOKEN_COUNTER.lock


def count_tokens(messages: list, extra: dict | None = None, up: str | None = None,
                 dialect: str = "anthropic") -> int | None:
    return _TOKEN_COUNTER.count_tokens(messages, extra=extra, up=up, dialect=dialect)


def split_unit(text: str, target_tokens: int, overlap_tokens: int) -> list[str]:
    return _rag_chunking.split_unit(text, target_tokens, overlap_tokens, CFG)


def chunk_turn(turn: Turn) -> list[Chunk]:
    return _rag_chunking.chunk_turn(turn, CFG)


def chunk_messages(messages: list) -> list[Chunk]:
    return _rag_chunking.chunk_messages(messages, CFG)


def chunk_messages_legacy(messages: list) -> list[Chunk]:
    return _rag_chunking.chunk_messages_legacy(messages, CFG)


# 在途推理请求上限（2026-11-30 事故 P0-2）。0 = 关闭（回滚旋钮）；默认由 config.json 的 "max_inflight" 设置。
INFLIGHT: threading.BoundedSemaphore | None = None
# [SSE 2026-12-10] 单客户端在途并发公平限制（防单脚本/单账号打满全部槽位饿死其他用户）；0 = 关闭
MAX_INFLIGHT_PER_CLIENT = 0
_CLIENT_INFLIGHT_LOCK = threading.Lock()
_CLIENT_INFLIGHT: dict[str, int] = {}
# [SSE long-context admission] concurrent LONG-prompt cap (KV residency protection); 0 = off.
LONG_SEM: threading.BoundedSemaphore | None = None
LONG_CTX_TOKENS = 8192     # prompts above this est tokens count as "long"
LONG_CTX_MAX = 2           # at most this many long prompts in flight at once
LONG_CTX_MAX_QUEUE = 8     # max waiters queued on LONG_SEM before fast-503
LONG_CTX_MAX_WAIT_S = 90.0 # max seconds a long request may wait on LONG_SEM
_LONG_Q_LOCK = threading.Lock()
_LONG_QUEUED = 0
MAINTENANCE_MODE: dict = {"enabled": False, "message": "系统维护升级中，请稍后重试"}


def _infra_gov_get() -> dict:
    return {
        "maintenance": dict(MAINTENANCE_MODE),
        "limits": {
            "max_inflight_per_client": int(MAX_INFLIGHT_PER_CLIENT or 0),
            "long_ctx_tokens": int(LONG_CTX_TOKENS),
            "long_ctx_max": int(LONG_CTX_MAX),
            "long_ctx_max_queue": int(LONG_CTX_MAX_QUEUE),
            "long_ctx_max_wait_s": float(LONG_CTX_MAX_WAIT_S),
        },
    }


def _infra_gov_update(body: dict) -> dict:
    global MAX_INFLIGHT_PER_CLIENT, LONG_CTX_TOKENS, LONG_CTX_MAX_QUEUE, LONG_CTX_MAX_WAIT_S
    if "maintenance_enabled" in body:
        MAINTENANCE_MODE["enabled"] = bool(body["maintenance_enabled"])
    if "maintenance_message" in body and isinstance(body["maintenance_message"], str):
        MAINTENANCE_MODE["message"] = body["maintenance_message"].strip()[:200] or "系统维护升级中，请稍后重试"
    if "max_inflight_per_client" in body:
        v = int(body["max_inflight_per_client"])
        if v < 0 or v > 512:
            raise ValueError("max_inflight_per_client must be 0..512")
        MAX_INFLIGHT_PER_CLIENT = v
    if "long_ctx_tokens" in body:
        v = int(body["long_ctx_tokens"])
        if v < 1024 or v > 500000:
            raise ValueError("long_ctx_tokens must be 1024..500000")
        LONG_CTX_TOKENS = v
    if "long_ctx_max_queue" in body:
        v = int(body["long_ctx_max_queue"])
        if v < 0 or v > 64:
            raise ValueError("long_ctx_max_queue must be 0..64")
        LONG_CTX_MAX_QUEUE = v
    if "long_ctx_max_wait_s" in body:
        v = float(body["long_ctx_max_wait_s"])
        if v < 5 or v > 600:
            raise ValueError("long_ctx_max_wait_s must be 5..600")
        LONG_CTX_MAX_WAIT_S = v
    return _infra_gov_get()
_GW_SERVER = None
_STATIC_CACHE = StaticAssetCache()
_UPSTREAM_HEALTH_LOCK = threading.Lock()
_UPSTREAM_HEALTH_CACHE: dict = {"key": None, "ts": 0.0, "ups": {}}
_STATUS_CACHE_LOCK = threading.Lock()
_STATUS_FETCH_LOCK = threading.Lock()
_STATUS_CACHE: dict = {"key": None, "ts": 0.0, "code": 200, "ct": "application/json; charset=utf-8", "body": b""}


class _BodyTooLarge(Exception):
    def __init__(self, size: int, limit: int):
        super().__init__(f"request body {size} bytes exceeds limit {limit} bytes")
        self.size = size
        self.limit = limit


class _BadContentLength(Exception):
    pass


class Session(_rag_ctx.Session):
    def __init__(self, key: str):
        super().__init__(key, engine=_RAG_CTX)


_RAG_CTX = _rag_ctx.ContextEngine(
    get_cfg=lambda: CFG,
    counters=COUNTERS,
    log_fn=log,
    dbg_fn=dbg,
    lane_window_fn=lambda up=None: lane_window(up),
    count_tokens_fn=lambda *a, **kw: count_tokens(*a, **kw),
    chunk_messages_fn=lambda msgs: chunk_messages(msgs),
    build_memory_block_fn=lambda *a, **kw: build_memory_block(*a, **kw),
    http_json_fn=http_json,
    session_cls=Session,
)
EMB_CACHE = _RAG_CTX.emb_cache
EMB_DIM = 0
EMB_LOCK = _RAG_CTX.emb_lock
EMB_QUEUE = _RAG_CTX.emb_queue
EMB_SEEN = _RAG_CTX.emb_seen
EMB_TEXTS = _RAG_CTX.emb_texts
_RERANK_CACHE = _RAG_CTX.rerank_cache
_RERANK_LOCK = _RAG_CTX.rerank_lock
SESSIONS = _RAG_CTX.sessions
SESSIONS_LOCK = _RAG_CTX.sessions_lock


def embed_texts(texts: list[str]):
    return _RAG_CTX.embed_texts(texts)


def embedding_worker():
    return _RAG_CTX.embedding_worker()


def enqueue_embed(chunks: list[Chunk]):
    return _RAG_CTX.enqueue_embed(chunks)


def rerank(query: str, docs: list[str]) -> list[float] | None:
    return _RAG_CTX.rerank(query, docs)


def get_session(key: str) -> Session:
    return _RAG_CTX.get_session(key)


def query_text(messages: list) -> str:
    return _rag_ctx.query_text(messages, CFG)


def bound_query(text: str) -> str:
    return _rag_ctx.bound_query(text, CFG)


def recent_window(messages: list, turns: list[Turn], budget_tokens: int):
    return _rag_ctx.recent_window(messages, turns, budget_tokens, CFG)


def expand_context(chosen: list[Chunk], sess: Session, budget_tokens: int, used: int) -> list[Chunk]:
    return _rag_ctx.expand_context(chosen, sess, budget_tokens, used, CFG)


def build_memory_block_rerank(sess: Session, query: str, budget_tokens: int,
                              recent_turns: set[int], recent_msg_idx: set[int],
                              trimmed_kept: dict[int, str] | None = None):
    return _RAG_CTX.build_memory_block_rerank(sess, query, budget_tokens, recent_turns, recent_msg_idx, trimmed_kept)


def build_memory_block(sess: Session, messages: list, query: str, budget_tokens: int,
                       recent_turns: set[int], recent_msg_idx: set[int],
                       trimmed_kept: dict[int, str] | None = None):
    return _RAG_CTX.build_memory_block(sess, messages, query, budget_tokens, recent_turns, recent_msg_idx, trimmed_kept)


def assemble(sess: Session, body: dict, messages: list, total_tokens: int, up: str | None = None) -> tuple[dict, dict]:
    return _RAG_CTX.assemble(sess, body, messages, total_tokens, up=up)


# ----------------------------------------------------------------------------- HTTP 服务


# [SSE 2026-12-10] 对话云端同步已剥离至 /home/cloud/apps/chat/store.py；此处保留原符号薄委托。
_CHAT_STORE = _ChatStore(
    minio_client_fn=lambda: infer_store.minio_client(),
    store_dir=CHAT_STORE_DIR,
    max_bytes=CHAT_MAX_BYTES,
    log_fn=log,
)


def _minio_client():
    return _CHAT_STORE.minio_client()


def chats_load(uid: str):
    return _CHAT_STORE.load(uid)


def chats_save(uid: str, data) -> str:
    return _CHAT_STORE.save(uid, data)


_SKILL_MD_FILE = Path("/home/cloud/maas/llm/plugins/skills/minicpmo-computer-use/SKILL.md")
_SKILL_MD_PATHS = {"/skills/minicpmo-computer-use.md", "/skills/minicpmo-computer-use",
                   "/skill/minicpmo-computer-use.md", "/skill/minicpmo-computer-use"}


def _serve_skill_md(handler, method: str = "GET") -> bool:
    """Raw Markdown for agent integration (public, hot-read from the repo skill file)."""
    if handler.path.split("?", 1)[0] not in _SKILL_MD_PATHS:
        return False
    if method not in ("GET", "HEAD"):
        handler.send_json(405, {"error": {"message": "method not allowed"}})
        return True
    try:
        body = _SKILL_MD_FILE.read_bytes()
    except OSError:
        handler.send_response(404)
        handler.send_header("Content-Type", "application/json; charset=utf-8")
        handler.send_header("Content-Length", "0")
        handler.end_headers()
        return True
    handler.send_response(200)
    handler.send_header("Content-Type", "text/markdown; charset=utf-8")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Content-Disposition", 'inline; filename="minicpmo-computer-use.SKILL.md"')
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    if method == "GET":
        handler.wfile.write(body)
    return True


# 转发到引擎上游时剥掉的请求头。
# 浏览器来源头（Origin/Referer）只在网关这一层有意义：同源页面经网关登录/API token 鉴权后，
# 由网关代持引擎凭据；引擎进程本身没有 api_key，会按 web-page origin guard 拒绝任何带 Origin
# 的请求（即使是 loopback 来的、带 x-api-key 也 403），因此绝不能把浏览器 Origin 透传给上游。
# Host/Cookie 等是网关本机上下文，同样不往上游泄。
_DROP_UPSTREAM_REQ_HEADERS = frozenset({
    "host", "content-length", "connection", "x-strata-session", "cookie",
    "origin", "referer",
})


def filter_upstream_headers(headers, *, inject_key: str = "", backend_has_key: bool = False) -> list[tuple[str, str]]:
    """Filter client request headers before forwarding to the upstream engine.

    - drops hop-by-hop / gateway-local headers (Host, Cookie, ...) and browser origin
      headers (Origin, Referer) so the engine's web-page origin guard never rejects
      already-authenticated same-origin browser traffic;
    - when the gateway injects an upstream credential (session cookie or backend api_key),
      drops the client's own Authorization / x-api-key so session/backend wins.
    """
    out: list[tuple[str, str]] = []
    for k, v in headers.items():
        lk = k.lower()
        if lk in _DROP_UPSTREAM_REQ_HEADERS:
            continue
        if (inject_key or backend_has_key) and lk in ("authorization", "x-api-key"):
            continue
        out.append((k, v))
    return out


# ============================================================================ WebSocket reverse proxy (/backend, /v1/realtime)
#
# BaseHTTPRequestHandler is a plain HTTP handler: forwarding Upgrade via urllib/http.client
# treats a 101 as an ordinary (error) response and drops Upgrade/Sec-WebSocket-Accept,
# leaving clients with a broken 101.  For the two MiniCPM-o WS endpoints we therefore
# take over the raw client socket after authenticating (same OAuth cookie / API-token gate
# as HTTP), open a raw TCP connection to the engine, forward a properly filtered Upgrade
# request (Origin/Referer/Cookie stripped, gateway key injected), then transparently copy
# raw bytes both ways.  Frames are never parsed here.
_WS_PATHS = frozenset({"/backend", "/v1/realtime"})
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_WS_HANDSHAKE_MAX = 64 * 1024
_WS_TUNNEL_MAX_BUF = 1 << 20


def _header_get(headers, name: str):
    """Case-insensitive header lookup for both HTTPMessage and plain dicts."""
    try:
        v = headers.get(name)
    except Exception:
        v = None
    if v is not None:
        return v
    nl = name.lower()
    try:
        for k, val in headers.items():
            if str(k).lower() == nl:
                return val
    except Exception:
        pass
    return None


def is_ws_upgrade_request(method: str, path: str, headers) -> bool:
    if str(method or "").upper() != "GET":
        return False
    if str(path or "").split("?", 1)[0] not in _WS_PATHS:
        return False
    upgrade = str(_header_get(headers, "Upgrade") or "").strip().lower()
    conn = str(_header_get(headers, "Connection") or "").lower()
    tokens = {t.strip() for t in conn.split(",") if t.strip()}
    return upgrade == "websocket" and "upgrade" in tokens


def ws_accept_value(key: str) -> str:
    raw = (str(key or "") + _WS_GUID).encode("ascii", "ignore")
    return base64.b64encode(hashlib.sha1(raw).digest()).decode("ascii")


def _upstream_host_port(upstream_url: str) -> tuple[str, int, str, str]:
    p = urllib.parse.urlsplit(str(upstream_url or ""))
    scheme = (p.scheme or "http").lower()
    host = p.hostname or "127.0.0.1"
    port = p.port or (443 if scheme == "https" else 80)
    netloc = f"{host}:{port}" if p.port else host
    base_path = (p.path or "").rstrip("/")
    return host, port, scheme, base_path


def build_ws_upstream_request(path: str, client_headers, upstream_url: str, *,
                              inject_key: str = "", backend_api_key: str = "") -> bytes:
    """Build the raw Upgrade request sent to the engine (pure helper, unit-testable)."""
    host, port, _scheme, base_path = _upstream_host_port(upstream_url)
    netloc = f"{host}:{port}" if (port not in (80, 443) or ":" in host) else host
    target = (base_path + str(path or "/")) if base_path else str(path or "/")
    if not target.startswith("/"):
        target = "/" + target
    lines = [f"GET {target} HTTP/1.1", f"Host: {netloc}", "Connection: Upgrade"]
    has_upgrade = False
    filtered = filter_upstream_headers(
        client_headers,
        inject_key=inject_key,
        backend_has_key=bool(backend_api_key),
    )
    for k, v in filtered:
        lk = str(k).lower()
        if lk in ("connection", "host", "content-length"):
            continue
        if lk == "upgrade":
            has_upgrade = True
        sv = str(v).replace("\r", "").replace("\n", "")
        lines.append(f"{k}: {sv}")
    if not has_upgrade:
        lines.append("Upgrade: websocket")
    if backend_api_key:
        lines.append(f"Authorization: Bearer {backend_api_key}")
    elif inject_key:
        lines.append(f"X-Api-Key: {inject_key}")
    return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1", "replace")


def _ws_unmask(payload: bytes, mask: bytes) -> bytes:
    if not mask:
        return payload
    n = len(payload)
    if not n:
        return b""
    m = mask
    return bytes(payload[i] ^ m[i & 3] for i in range(n))


def _encode_ws_frame(opcode: int, payload: bytes, fin: bool = True) -> bytes:
    """Encode an unmasked server->client style frame (gateway acts as WS client to engine)."""
    b1 = (0x80 if fin else 0) | (int(opcode) & 0x0F)
    n = len(payload)
    if n < 126:
        hdr = struct.pack("!BB", b1, n)
    elif n < 65536:
        hdr = struct.pack("!BBH", b1, 126, n)
    else:
        hdr = struct.pack("!BBQ", b1, 127, n)
    return hdr + payload


class WsClientDeframer:
    """Reassemble fragmented client->engine WebSocket messages into single frames.

    Chrome/Blink fragments any outgoing message > ~131,000 bytes into a leading data frame
    (fin=0) + continuation frames (opcode=0).  The engine's minimal WSConn.recv() mis-reads
    continuation frames (it treats the opcode as a fin flag), so an unfragmenting proxy is
    required at the gateway: unfragmented data frames pass through byte-identical; fragmented
    messages are unmasked, reassembled and emitted as one unfragmented frame; control frames
    (ping/pong/close) pass through immediately even when interleaved between fragments.
    """

    def __init__(self, max_message: int = 64 * 1024 * 1024):
        self.buf = bytearray()
        self.msg_op: int | None = None
        self.msg_buf = bytearray()
        self.max_message = max_message
        self.reassembled = 0

    def _next_frame(self):
        buf = self.buf
        if len(buf) < 2:
            return None
        b1, b2 = buf[0], buf[1]
        fin = bool(b1 & 0x80)
        opcode = b1 & 0x0F
        masked = bool(b2 & 0x80)
        ln = b2 & 0x7F
        pos = 2
        if ln == 126:
            if len(buf) < pos + 2:
                return None
            ln = struct.unpack("!H", bytes(buf[pos:pos + 2]))[0]
            pos += 2
        elif ln == 127:
            if len(buf) < pos + 8:
                return None
            ln = struct.unpack("!Q", bytes(buf[pos:pos + 8]))[0]
            pos += 8
        if ln > self.max_message:
            raise ValueError(f"ws frame too large: {ln}")
        mask = b""
        if masked:
            if len(buf) < pos + 4:
                return None
            mask = bytes(buf[pos:pos + 4])
            pos += 4
        total = pos + ln
        if len(buf) < total:
            return None
        raw = bytes(buf[:total])
        payload_bytes = bytes(buf[pos:total])
        del buf[:total]
        payload = _ws_unmask(payload_bytes, mask) if masked else payload_bytes
        return raw, opcode, fin, payload

    def feed(self, data: bytes) -> list[bytes]:
        self.buf.extend(data)
        out: list[bytes] = []
        while True:
            frame = self._next_frame()
            if frame is None:
                break
            raw, opcode, fin, payload = frame
            if opcode >= 8:
                out.append(raw)             # ping/pong/close: transparent
                continue
            if opcode in (1, 2):
                if self.msg_op is not None:
                    self.msg_buf.clear()
                    self.msg_op = None
                if fin:
                    out.append(raw)         # fast path: unfragmented data frame unchanged
                    continue
                self.msg_op = opcode
                self.msg_buf = bytearray(payload)
                if len(self.msg_buf) > self.max_message:
                    raise ValueError("ws fragmented message too large")
                continue
            if opcode == 0:
                if self.msg_op is None:
                    continue                # stray continuation
                self.msg_buf.extend(payload)
                if len(self.msg_buf) > self.max_message:
                    raise ValueError("ws fragmented message too large")
                if not fin:
                    continue
                op = self.msg_op
                body = bytes(self.msg_buf)
                self.msg_op = None
                self.msg_buf = bytearray()
                out.append(_encode_ws_frame(op, body, fin=True))
                self.reassembled += 1
                continue
            out.append(raw)                 # unknown opcode: pass through
        return out


def read_ws_response_headers(sock, timeout: float = 15.0, max_bytes: int = _WS_HANDSHAKE_MAX) -> tuple[bytes | None, bytes]:
    """Read the upstream HTTP response head until CRLFCRLF; return (head, trailing_bytes)."""
    sock.settimeout(timeout)
    buf = b""
    while b"\r\n\r\n" not in buf and len(buf) < max_bytes:
        try:
            chunk = sock.recv(4096)
        except (socket.timeout, TimeoutError):
            break
        except OSError:
            break
        if not chunk:
            break
        buf += chunk
    idx = buf.find(b"\r\n\r\n")
    if idx < 0:
        return None, b""
    return buf[: idx + 4], buf[idx + 4:]


def validate_ws_upstream_response(head: bytes, client_key: str) -> tuple[bool, int, str, dict[str, str]]:
    """Validate a 101 Switching Protocols response (must carry Upgrade/Connection/Accept)."""
    text = (head or b"").decode("latin-1", "replace")
    lines = text.split("\r\n")
    parts = lines[0].split(" ", 2) if lines else []
    try:
        code = int(parts[1])
    except Exception:
        code = 0
    hdrs: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            hdrs[k.strip().lower()] = v.strip()
    if code != 101:
        return False, code, f"status={code}", hdrs
    if "websocket" not in (hdrs.get("upgrade") or "").lower():
        return False, code, "missing Upgrade: websocket", hdrs
    conn_tokens = {t.strip().lower() for t in (hdrs.get("connection") or "").split(",") if t.strip()}
    if "upgrade" not in conn_tokens:
        return False, code, "missing Connection: Upgrade", hdrs
    accept = hdrs.get("sec-websocket-accept") or ""
    if not accept:
        return False, code, "missing Sec-WebSocket-Accept", hdrs
    if client_key:
        expect = ws_accept_value(client_key)
        if not hmac.compare_digest(accept, expect):
            return False, code, "Sec-WebSocket-Accept mismatch", hdrs
    return True, code, "", hdrs


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "strata-rag-proxy/0.1"
    # StreamRequestHandler.setup 会拿它 settimeout；main() 里按配置覆盖（<=0 → None 关闭）。
    timeout = 180

    def log_message(self, fmt, *args):        # 静音默认访问日志（自己记有用的）
        dbg("http:", fmt % args)

    def handle_error(self, request, client_address):
        # 客户端断开/空闲 keep-alive 超时是常态（加了 timeout 后这类异常都从这里出）。
        # socketserver 默认会给 stderr 打整段 traceback——2026-11-01 那次 err.log 9MB 大半是它。
        exc = sys.exc_info()[1]
        if isinstance(exc, (TimeoutError, BrokenPipeError, ConnectionResetError)):
            return
        BaseHTTPRequestHandler.handle_error(self, request, client_address)

    # ---- helpers
    def _client_gone(self) -> bool:
        """Non-blocking peek to detect if client closed TCP socket while queued."""
        sock = getattr(self, "connection", None)
        if sock is None:
            return False
        try:
            r, _, _ = select.select([sock], [], [], 0)
            if not r:
                return False
            peek = sock.recv(1, socket.MSG_PEEK)
            return len(peek) == 0
        except OSError:
            return True

    def _read_body(self, max_bytes: int | None = None) -> bytes:
        raw_cl = self.headers.get("Content-Length")
        if raw_cl is None or not str(raw_cl).strip():
            return b""
        try:
            n = int(str(raw_cl).strip())
        except ValueError as e:
            raise _BadContentLength(f"invalid Content-Length: {raw_cl!r}") from e
        if n < 0:
            raise _BadContentLength(f"negative Content-Length: {n}")
        limit = max_bytes
        if limit is None:
            mb = float(CFG.get("max_body_mb") or 32)
            limit = int(mb * 1024 * 1024) if mb > 0 else 0
        if limit and n > limit:
            raise _BodyTooLarge(n, limit)
        return self.rfile.read(n) if n else b""

    def _send_json(self, code: int, obj: dict, headers: dict | None = None):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_html(self, code: int, title: str, detail: str, extra_headers: dict | None = None):
        body = (f"<!doctype html><meta charset=utf-8><title>{title}</title>"
                f"<div style=\"font:16px/1.6 system-ui;max-width:520px;margin:18vh auto;text-align:center\">"
                f"<h2 style=\"margin:0 0 12px\">{title}</h2><p style=\"color:#666\">{detail}</p>"
                f"<p><a href=\"/\" style=\"color:#1a7cf8\">返回</a></p></div>").encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _query(self) -> dict:
        """查询串 → 单值 dict。

        别把 parse_qs 的结果直接交给处理函数：它的值是**列表**，于是 state 成了 ['xxx']，
        进 set/dict 一查就 `TypeError: unhashable type: 'list'`，回调直接 502。
        OAuth 的参数本来就是单值，取第一个就行。（这个坑踩过。）
        """
        return {k: v[0] for k, v in urllib.parse.parse_qs(
            urllib.parse.urlsplit(self.path).query, keep_blank_values=True).items()}

    def _send_redirect(self, location: str, cookies: list[str] | None = None):
        self.send_response(302)
        self.send_header("Location", location)
        for c in cookies or []:
            self.send_header("Set-Cookie", c)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", "0")
        self.end_headers()

    # ---- 鉴权（**只管 AI 对话**）
    #
    # 规则由用户定：除了 AI 对话，其余功能**不登录就能用**；对话要么自带 token，要么登录。
    # 所以这里只拦真正会跑模型的那两个端点，别的路径一律放行。
    #
    # 但「放行」不等于不补 key：引擎的 /metrics 这些读接口自己也要鉴权，
    # 而监控页要求不登录可看 —— 于是读类端点由代理**代持 key**（见 _upstream_key）。
    # 这样既满足了需求，也没把 key 发到浏览器。
    _ALWAYS_OPEN = {"/", "/index.html", "/api-monitor", "/health", "/rag/health", "/rag/status",
                    "/favicon.ico", "/logo.svg", "/sprite.svg", "/tokens.css", "/components.css", "/app.css"}
    _ALWAYS_OPEN_PREFIX = ("/web/", "/fonts/")
    # 只读、不含用户输入、前端界面要用到的引擎端点：代持 key 放行
    _READ_OPEN = ("/metrics", "/props", "/slots", "/status", "/v1/status", "/mcp", "/settings",
                  "/v1/models", "/concurrency")

    # 回调路径。集市约定是 `/<产品>/oauth/callback`（iWiki、图床、sdpy 都这样），
    # 注册到 oauth2_apps 里的就是这条，所以它必须被拦下来、不能落到引擎上。
    OAUTH_CALLBACK = "/oauth/callback"

    def _is_auth_path(self, path: str) -> bool:
        return path.startswith("/auth/") or path == self.OAUTH_CALLBACK

    def _is_open(self, path: str) -> bool:
        return (path in self._ALWAYS_OPEN or path.startswith(self._ALWAYS_OPEN_PREFIX)
                or self._is_auth_path(path))

    def _needs_credential(self, path: str) -> bool:
        """唯一要凭据的就是「会跑模型」的那两个端点（和并发表登记的集合是同一个）。"""
        return path in _INFER_PATHS

    def _session(self) -> dict | None:
        """从 Cookie 里解出会话，没有/过期/签名不对都返回 None。"""
        if OAUTH is None:
            return None
        raw = ssecho_auth.session_cookie_value(self.headers.get("Cookie"))
        return OAUTH.session.verify(raw) if raw else None

    # ---- WebSocket reverse proxy (/backend, /v1/realtime)
    def _ws_allowed(self) -> bool:
        """WebSocket upgrade uses the same credential gate as HTTP chat: OAuth session or API key.

        Never allow an unauthenticated upgrade even if the gateway API key is unset.
        """
        if self._session() is not None:
            return True
        return bool(API_KEY) and _authorized(self.headers)

    def _ws_tunnel(self, cs: socket.socket, us: socket.socket, initial_upstream: bytes = b"",
                   path: str = "") -> None:
        """Copy raw bytes bidirectionally; client->engine side reassembles WS fragments."""
        cs.setblocking(False)
        us.setblocking(False)
        deframer = WsClientDeframer()
        c2u = bytearray()
        u2c = bytearray(initial_upstream or b"")
        client_eof = False
        upstream_eof = False
        client_eof_at = 0.0
        last_activity = time.monotonic()
        started = time.monotonic()
        bytes_up = 0
        bytes_down = 0
        close_why = "idle_timeout"
        while True:
            now = time.monotonic()
            rlist = []
            wlist = []
            if not client_eof and len(c2u) < _WS_TUNNEL_MAX_BUF:
                rlist.append(cs)
            if not upstream_eof and len(u2c) < _WS_TUNNEL_MAX_BUF:
                rlist.append(us)
            if u2c:
                wlist.append(cs)
            if c2u:
                wlist.append(us)
            if not rlist and not wlist:
                close_why = "no_sockets"
                break
            try:
                r, w, _ = select.select(rlist, wlist, [], 1.0)
            except (OSError, ValueError) as e:
                close_why = f"select_error:{type(e).__name__}"
                break
            if not r and not w:
                if client_eof and (upstream_eof or now - client_eof_at > 5.0):
                    close_why = "client_eof" if not upstream_eof else "both_eof"
                    break
                if now - last_activity > 3600.0:   # idle hard cap (1h)
                    close_why = "idle_timeout"
                    break
                continue
            if cs in r:
                try:
                    chunk = cs.recv(65536)
                except BlockingIOError:
                    chunk = None
                except OSError as e:
                    chunk = b""
                    close_why = f"client_recv_error:{type(e).__name__}"
                if chunk is None:
                    pass
                elif chunk == b"":
                    client_eof = True
                    client_eof_at = time.monotonic()
                    close_why = "client_eof"
                    try:
                        us.shutdown(socket.SHUT_WR)
                    except OSError:
                        pass
                else:
                    bytes_up += len(chunk)
                    try:
                        for frame_bytes in deframer.feed(chunk):
                            c2u.extend(frame_bytes)
                    except ValueError as e:
                        close_why = f"ws_deframe_error:{e}"
                        break
                    last_activity = time.monotonic()
            if us in r:
                try:
                    chunk = us.recv(65536)
                except BlockingIOError:
                    chunk = None
                except OSError as e:
                    chunk = b""
                    close_why = f"upstream_recv_error:{type(e).__name__}"
                if chunk is None:
                    pass
                elif chunk == b"":
                    upstream_eof = True
                    close_why = "upstream_eof" if not client_eof else "both_eof"
                    try:
                        cs.shutdown(socket.SHUT_WR)
                    except OSError:
                        pass
                else:
                    u2c.extend(chunk)
                    bytes_down += len(chunk)
                    last_activity = time.monotonic()
            if cs in w and u2c:
                try:
                    n = cs.send(u2c)
                except BlockingIOError:
                    n = 0
                except OSError as e:
                    close_why = f"client_send_error:{type(e).__name__}"
                    break
                if n:
                    del u2c[:n]
                    last_activity = time.monotonic()
            if us in w and c2u:
                try:
                    n = us.send(c2u)
                except BlockingIOError:
                    n = 0
                except OSError as e:
                    close_why = f"upstream_send_error:{type(e).__name__}"
                    break
                if n:
                    del c2u[:n]
                    last_activity = time.monotonic()
            if upstream_eof and not u2c:
                close_why = "upstream_eof" if not client_eof else "both_eof"
                break
            if client_eof and not c2u and (upstream_eof or time.monotonic() - client_eof_at > 5.0):
                close_why = "client_eof" if not upstream_eof else "both_eof"
                break
        # Concise, secret-free close diagnostics (which side ended / duration / bytes).
        log(f"ws close: path={path or '?'} dur={time.monotonic() - started:.2f}s "
            f"up={bytes_up}B down={bytes_down}B why={close_why} reframed={deframer.reassembled} "
            f"c_eof={int(client_eof)} u_eof={int(upstream_eof)} pending={len(c2u)}/{len(u2c)}")

    def _ws_proxy(self) -> None:
        """Authenticate + raw-socket WebSocket upgrade proxying to the engine."""
        self.close_connection = True
        path_base = self.path.split("?", 1)[0]
        if not self._ws_allowed():
            COUNTERS["ws_auth_rejected"] = COUNTERS.get("ws_auth_rejected", 0) + 1
            log(f"ws upgrade rejected (auth required): path={path_base}")
            self._send_json(401, {"error": {"type": "not_logged_in", "code": "NOT_LOGGED_IN",
                                            "message": "对话需要先登录（或用 API token）"}})
            return
        up = pick_upstream(self.headers.get("X-Strata-Session") or self.path)
        host, port, scheme, _base = _upstream_host_port(up)
        try:
            us = socket.create_connection((host, port), timeout=10.0)
        except Exception as e:
            COUNTERS["ws_upgrade_failures"] = COUNTERS.get("ws_upgrade_failures", 0) + 1
            log(f"ws upgrade failed: path={path_base} upstream {host}:{port} unreachable ({type(e).__name__})")
            self._send_json(502, {"error": {"type": "upstream_unreachable", "message": "WebSocket 上游引擎不可达"}})
            return
        try:
            try:
                us.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            if scheme == "https":
                import ssl
                us = ssl.create_default_context().wrap_socket(us, server_hostname=host)
            backend_spec = backend_registry().by_url(up)
            backend_api_key = backend_spec.api_key if backend_spec else ""
            inject_key = self._upstream_key(self.path)
            req = build_ws_upstream_request(
                self.path, self.headers, up,
                inject_key=inject_key, backend_api_key=backend_api_key,
            )
            try:
                us.sendall(req)
            except OSError as e:
                COUNTERS["ws_upgrade_failures"] = COUNTERS.get("ws_upgrade_failures", 0) + 1
                log(f"ws upgrade failed: path={path_base} send request error ({type(e).__name__})")
                self._send_json(502, {"error": {"type": "upstream_error", "message": "WebSocket 升级请求发送失败"}})
                return
            head, extra = read_ws_response_headers(us, timeout=15.0)
            if head is None:
                COUNTERS["ws_upgrade_failures"] = COUNTERS.get("ws_upgrade_failures", 0) + 1
                log(f"ws upgrade failed: path={path_base} no response header from upstream")
                self._send_json(502, {"error": {"type": "upstream_error", "message": "WebSocket 上游未返回握手响应"}})
                return
            client_key = str(_header_get(self.headers, "Sec-WebSocket-Key") or "").strip()
            ok, code, why, _hdrs = validate_ws_upstream_response(head, client_key)
            if not ok and code != 101:
                # Forward upstream's non-101 HTTP error response as-is.
                try:
                    self.connection.sendall(head + extra)
                except OSError:
                    pass
                COUNTERS["ws_upgrade_failures"] = COUNTERS.get("ws_upgrade_failures", 0) + 1
                log(f"ws upgrade failed: path={path_base} upstream status={code}")
                return
            if not ok:
                COUNTERS["ws_upgrade_failures"] = COUNTERS.get("ws_upgrade_failures", 0) + 1
                log(f"ws upgrade failed: path={path_base} invalid 101 ({why})")
                self._send_json(502, {"error": {"type": "upstream_error", "message": "WebSocket 上游握手无效"}})
                return
            try:
                self.connection.sendall(head)
            except OSError:
                COUNTERS["ws_upgrade_failures"] = COUNTERS.get("ws_upgrade_failures", 0) + 1
                return
            COUNTERS["ws_upgrades"] = COUNTERS.get("ws_upgrades", 0) + 1
            log(f"ws upgrade ok: path={path_base} upstream={host}:{port}")
            try:
                self._ws_tunnel(self.connection, us, initial_upstream=extra, path=path_base)
            except Exception as e:
                COUNTERS["ws_tunnel_errors"] = COUNTERS.get("ws_tunnel_errors", 0) + 1
                log(f"ws tunnel error: path={path_base} err={type(e).__name__}")
        finally:
            try:
                us.close()
            except OSError:
                pass

    def _gate(self, path: str) -> bool:
        """放行返回 True；不放行就回 401 并返回 False，调用方必须直接 return。"""
        if OAUTH is None or self._is_open(path) or not self._needs_credential(path):
            return True
        if self._session() is not None or _authorized(self.headers):
            return True
        self._send_json(401, {"error": {"type": "not_logged_in", "code": "NOT_LOGGED_IN",
                                        "message": "对话需要先登录（或用 API token）"}})
        return False

    def _upstream_key(self, path: str) -> str:
        """转发时要补的引擎 key。返回空串表示不补、原样透传客户端的凭据。

        · 读类端点（监控页要用）→ 一律代持，这样不登录也能看监控；
        · 对话端点 → 只有**带会话**才代持 —— 这正是本次改动的目的：不再把 key 分发出去；
        · 其它路径（/load、/unload 这类）→ 不补，交给引擎自己按客户端的 key 判。
        """
        if OAUTH is not None and self._session() is not None:
            return API_KEY
        if path.split("?")[0] in self._READ_OPEN:
            return API_KEY
        return ""

    # ---- /auth/* 路由（委托至 platform/gateway/auth_routes.py）
    def _auth_get(self, path: str, query: dict):
        _gw_auth.handle_auth_get(self, path, query, OAUTH, log)

    def _auth_callback(self, query: dict):
        _gw_auth.handle_auth_callback(self, query, OAUTH, log)


    def _proxy(self, method: str, path: str, body: bytes | None, extra_headers: dict | None = None,
               stream_back: bool = True, new_body: bytes | None = None, up: str | None = None,
               fitted: bool = False, model: str | None = None, entry: dict | None = None,
               failover: bool = True, est_tokens: int | None = None):
        # [SSE long-context admission] cap concurrent LONG prompts so their KV fits VRAM residency
        # (--kv-resident). Uncapped concurrent long contexts exceed residency -> PCIe KV streaming thrash ->
        # decode stalls (0 rows/s) and everyone queues ("long time no response"). Short prompts bypass the gate.
        if method == "POST" and path.split("?")[0] in _INFER_PATHS and LONG_SEM is not None:
            if est_tokens is not None:
                est = int(est_tokens)
            else:
                b = new_body if new_body is not None else body
                est = 0
                try:
                    est = est_prompt_tokens((json.loads(b) or {}).get("messages") or [])
                except Exception:
                    est = 0
            if est > LONG_CTX_TOKENS:
                global _LONG_QUEUED
                acquired = LONG_SEM.acquire(blocking=False)
                if not acquired:
                    with _LONG_Q_LOCK:
                        if LONG_CTX_MAX_QUEUE > 0 and _LONG_QUEUED >= LONG_CTX_MAX_QUEUE:
                            COUNTERS["long_queue_rejects"] += 1
                            self._send_json(503, {"error": {"type": "overloaded_long_context",
                                                            "message": "长上下文队列已满，请稍后重试"}},
                                            headers={"Retry-After": "10", "Connection": "close"})
                            return
                        _LONG_QUEUED += 1
                    try:
                        deadline = time.monotonic() + float(LONG_CTX_MAX_WAIT_S)
                        while not acquired:
                            if self._client_gone():
                                COUNTERS["client_disconnects"] += 1
                                return
                            rem = deadline - time.monotonic()
                            if rem <= 0:
                                COUNTERS["long_queue_rejects"] += 1
                                self._send_json(503, {"error": {"type": "long_context_timeout",
                                                                "message": "长上下文排队超时，请稍后重试"}},
                                                headers={"Retry-After": "15", "Connection": "close"})
                                return
                            acquired = LONG_SEM.acquire(timeout=min(0.5, rem))
                    finally:
                        with _LONG_Q_LOCK:
                            _LONG_QUEUED = max(0, _LONG_QUEUED - 1)
                try:
                    if self._client_gone():
                        COUNTERS["client_disconnects"] += 1
                        return
                    return self._proxy_inner(method, path, body, extra_headers, stream_back, new_body, up,
                                             fitted, model, entry, failover)
                finally:
                    LONG_SEM.release()
        return self._proxy_inner(method, path, body, extra_headers, stream_back, new_body, up,
                                 fitted, model, entry, failover)

    def _proxy_inner(self, method: str, path: str, body: bytes | None, extra_headers: dict | None = None,
               stream_back: bool = True, new_body: bytes | None = None, up: str | None = None,
               fitted: bool = False, model: str | None = None, entry: dict | None = None,
               failover: bool = True):
        """转发到上游并（默认）原样流回响应。多实例时 up 指定落哪一台（会话粘性）。

        推理请求（/v1/chat/completions、/v1/messages）在这里登记进并发表：**一处登记**，
        RAG 与直通两条路径都覆盖、超窗重试复用同一条目（entry 透传），不重复计数。"""
        url = (up or CFG["upstream"]) + path
        if entry is None and method == "POST" and path.split("?")[0] in _INFER_PATHS:
            entry = reg_open(path.split("?")[0], up or CFG["upstream"], model, self.headers)
        rec = getattr(self, "_rec", None)          # 推理记录（没有就是没开记录，全部是空操作）
        exc = None
        req = urllib.request.Request(url, data=new_body if new_body is not None else body, method=method)
        backend_spec = backend_registry().by_url(up or CFG["upstream"])
        inject_key = self._upstream_key(path)
        for k, v in filter_upstream_headers(
            self.headers,
            inject_key=inject_key,
            backend_has_key=bool(backend_spec and backend_spec.api_key),
        ):
            req.add_header(k, v)
        if backend_spec and backend_spec.api_key:
            req.add_header("Authorization", f"Bearer {backend_spec.api_key}")
        elif inject_key:
            req.add_header("x-api-key", inject_key)
        # 鉴权策略（本次改动）：
        #   · 带有效会话（集市登录）→ **由代理代持引擎 key**。这正是这个功能的目的：
        #     不再把 key 分发给所有人，普通用户登录即可用。
        #   · 没会话但自带 key → 原样透传（开发者直连、脚本压测都还能用）。
        #   · 两者都没有 → 上面的 _gate 已经拦掉了，走不到这里。
        # 代理自身的内部调用（count_tokens 等）在各自函数里显式带 key，不走这里。
        if new_body is not None:
            req.add_header("Content-Length", str(len(new_body)))
        for k, v in (extra_headers or {}).items():
            req.add_header(k, v)
        sent = False               # 是否已给客户端写过响应头：写过就不能再改投另一台上游
        # [SSE 2026-11-03] 首字节看门狗：引擎「端口还在听、进程已经卡死」时 TCP 探活和 /v1/status 都看不出来，
        # 请求会一直挂到客户端自己超时（实测 20 分钟，还把快道批槽占满）。这里给「等到上游第一个字节」
        # 设上限；超时走 URLError 分支，按不可达改投兄弟道（还没给客户端写过字节）。头 + 首个 body 块
        # 用这个上限，之后放宽回 600 s —— SSE 的正常安静期不算失败。
        ttfb = float(CFG.get("first_byte_timeout_s") or 300)
        try:
            t_fwd = time.perf_counter()
            with urllib.request.urlopen(req, timeout=ttfb) as r:
                # [SSE 2026-11-05] xiaoqiu（vLLM）非流式：按  拆分 reasoning_content
                try:
                    xq = str(CFG.get("model_routes", {}).get("xiaoqiu") or "").rstrip("/")
                    ct = r.headers.get("Content-Type") or ""
                    req_stream = bool(json.loads(body).get("stream")) if body else False
                    if xq and (up or "").rstrip("/") == xq and not req_stream and "application/json" in ct:
                        raw = r.read()
                        if rec:
                            infer_store.capture(rec, raw)
                            infer_store.note_route(rec, stream=False, http_status=r.status)
                        obj = json.loads(raw)
                        obj = split_reasoning_content(obj)
                        self._send_json(200, obj)
                        sent = True
                        return
                    if xq and (up or "").rstrip("/") == xq and req_stream and "event-stream" in ct:
                        if rec:
                            infer_store.note_route(rec, stream=True, http_status=r.status)
                        stream_xiaoqiu_reasoning(self, r, rec)
                        sent = True
                        return
                except Exception as _e:
                    log(f"xiaoqiu reasoning split skipped: {_e!r}")
                if entry is not None:
                    entry["forward_at"] = time.time()
                    entry["state"] = "forwarding"
                    entry["stream"] = "event-stream" in (r.headers.get("Content-Type") or "")
                if rec:
                    infer_store.note_route(rec, stream="event-stream" in (r.headers.get("Content-Type") or ""),
                                           http_status=r.status)
                self.send_response(r.status)
                for k, v in r.headers.items():
                    if k.lower() in ("transfer-encoding", "connection", "content-length"):
                        continue
                    if k.lower() == "content-type" and "charset" not in v.lower() and (
                            v.lower().startswith("text/") or v.lower().startswith("application/json")):
                        v = v + "; charset=utf-8"     # 缺 charset 时客户端可能按 Latin-1 解码 → 中文乱码
                    self.send_header(k, v)
                self.send_header("Connection", "close")
                self.end_headers()
                sent = True
                if not stream_back:
                    return
                first = True
                while True:
                    # read1: http.client 的 read(n) 对 chunked 响应会攒满 n 字节才返回（SSE 每事件 ~150B，
                    # 8KB≈300ms 延迟！）；read1 有数据即回，逐事件转发
                    chunk = r.read1(8192)
                    if not chunk:
                        break
                    if first:
                        t0 = getattr(self, "_t0", t_fwd)
                        dbg(f"timing: forward {(t_fwd - t0) * 1000:.0f}ms, upstream headers "
                            f"{(time.perf_counter() - t_fwd) * 1000:.0f}ms, first chunk "
                            f"{(time.perf_counter() - t0) * 1000:.0f}ms after request")
                        if entry is not None:
                            entry["first_chunk_at"] = entry["first_chunk_at"] or time.time()
                            entry["state"] = "streaming"
                        if rec and not rec["first_chunk_at"]:
                            rec["first_chunk_at"] = entry["first_chunk_at"] if entry else time.time()
                        first = False
                        try:                       # [SSE 2026-11-03] 首块已到：读超时放宽回 600 s
                            r.fp.raw._sock.settimeout(600)
                        except Exception:          # noqa: BLE001  实现细节变了就退回默认（不影响转发）
                            pass
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    if rec:
                        infer_store.capture(rec, chunk)   # 只是 memcpy 进缓冲；解析留到后台
                    if entry is not None:          # 并发监控：只做字节计数，不解析响应体
                        entry["bytes_out"] += len(chunk)
                        # 流式：一个 `data:` 事件 ≈ 一个 token（实测 28 块 ≈ 24 token 的回答），
                        # 比按字节估准得多（后者把 SSE 的 JSON 开销也算成内容，短回答能差百倍）；
                        # 非流式：拿不到事件数，仍按字节 / tok 估。
                        entry["events"] += chunk.count(b"data:")
                        entry["est_tokens"] = entry["events"] if entry["stream"] else \
                            int(entry["bytes_out"] / max(1.0, CFG["chars_per_token"]))
                        entry["last_activity"] = time.time()
        except urllib.error.HTTPError as e:
            exc = e
            payload = e.read()
            raw_payload = payload
            # 窗口守卫的最后一道网：网关的计数与引擎自己数到的 prompt 长度之间总有残差（图片展开、
            # 缓存里的旧计数、Anthropic/OpenAI 模板差）。残差把请求放到窗口外时，引擎报的 400 里
            # 已经写了"这里最多还能给多少 max_tokens"——照它压一次重发，客户端就不该看见这个 400。
            # 但"提示词本身就超窗"另说：压 max_tokens 救不了它，重试只是白烧一个上游来回，还会把
            # serve 写给运维看的内部文案（#545）原样漏给终端用户——2026-10-19 书稿会话的三连 400。
            info = overfit_info(payload) if e.code == 400 else None
            if info is not None:
                window, prompt, room = info.get("window"), info.get("prompt"), info.get("room")
                prompt_over = window is not None and (
                    (prompt is not None and prompt + CFG["ctx_slack"] >= window)
                    or (room is not None and room < 1))
                if not prompt_over and not fitted and CFG.get("retry_on_overfit"):
                    sent = new_body if new_body is not None else body
                    if room is not None and sent:
                        patched = patch_max_tokens(sent, room)
                        if patched is not None:
                            COUNTERS["overfit_retries"] += 1
                            infer_store.note_retry(rec)
                            log(f"引擎 400 超窗：按引擎报的余量 {room} 压 max_tokens 后重试一次")
                            return self._proxy(method, path, body, extra_headers, stream_back, patched, up, True,
                                               model=model, entry=entry)
                if fitted:
                    COUNTERS["overfit_failures"] += 1
                    log("引擎重试后仍报超窗：提示词本身就超出窗口，压 max_tokens 救不了")
                elif prompt_over:
                    COUNTERS["overfit_failures"] += 1
                    log(f"引擎 400 超窗且提示词本身出界（实测 prompt {prompt} / 窗口 {window}）：不重试")
                payload = json.dumps(overfit_error(info), ensure_ascii=False).encode("utf-8")
            if rec:                                # 引擎原文留档（错误分析要看它），发客户端的是改写后的
                infer_store.capture(rec, raw_payload)
                infer_store.note_route(rec, http_status=e.code)
            self.send_response(e.code)
            self.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)
        except (urllib.error.URLError, TimeoutError) as e:
            # 连不上上游（拒绝/超时/DNS）。此时还没给客户端发过任何字节 → 可以换一台活着的 lane 重试一次。
            # 典型场景：换引擎重启期间，被 model_routes 钉到这条 lane 的请求；以前直接 502。
            # [SSE 2026-11-03] 读超时（首字节看门狗）在 py3.12 里是 TimeoutError，不会被 urllib 包成
            # URLError —— 只写 URLError 的话看门狗虽然掐断了连接，却走不到改投。
            cur = (up or CFG["upstream"]).rstrip("/")
            alt = failover_upstream(cur) if (failover and not sent) else None
            if alt is not None:
                COUNTERS["upstream_failover"] += 1
                log(f"upstream {cur} 不可达（{e!r}），改投 {alt}")
                if entry is not None:
                    entry["upstream"] = alt
                return self._proxy(method, path, body, extra_headers, stream_back, new_body, alt,
                                   fitted, model=model, entry=entry, failover=False)
            exc = e
            COUNTERS["upstream_errors"] += 1
            log("upstream error:", repr(e))
            if not sent:
                try:
                    self._send_json(502, {"error": {"message": f"rag proxy: upstream failed: {e!r}"}},
                                    headers={"Connection": "close"})
                except (BrokenPipeError, ConnectionResetError):
                    pass
        except (BrokenPipeError, ConnectionResetError) as e:
            # [SSE 2026-12-10] 客户端主动断流是正常取消，绝不计为 upstream_errors、绝不写 502、绝不触发降级重跑！
            exc = e
            COUNTERS["client_disconnects"] += 1
            dbg("client disconnected mid-stream:", repr(e))
        except Exception as e:
            exc = e
            COUNTERS["upstream_errors"] += 1
            log("upstream error:", repr(e))
            if not sent:
                try:
                    self._send_json(502, {"error": {"message": f"rag proxy: upstream failed: {e!r}"}},
                                    headers={"Connection": "close"})
                except (BrokenPipeError, ConnectionResetError):
                    pass
        finally:
            # 并发监控：把条目结掉（客户端断开 vs 上游出错分开记）。重试路径已结过 → 幂等跳过。
            if entry is not None:
                if exc is None:
                    reg_close(entry, "completed")
                    state = "completed"
                elif isinstance(exc, (BrokenPipeError, ConnectionResetError)):
                    reg_close(entry, "disconnected")
                    state = "disconnected"
                else:
                    reg_close(entry, "error", repr(exc))
                    state = "error"
                # 推理记录的状态跟着并发登记走（同一个事实，不重复判定）
                infer_store.note_route(rec, state=state, error=(repr(exc) if exc else None))

    def _guard_body(self, body: bytes | None) -> bytes | None:
        """RAG 逻辑没跑成时的最低守卫：用上界估算压一次 max_tokens。压不动（装得下）就返回 None 原样转发。"""
        if not body:
            return None
        try:
            req = json.loads(body.decode("utf-8"))
        except Exception:
            return None
        msgs = req.get("messages") if isinstance(req, dict) else None
        if not isinstance(msgs, list) or not msgs:
            return None
        extra_text = str(req.get("system") or "") + json.dumps(req.get("tools") or [], ensure_ascii=False)
        est = est_prompt_tokens(msgs, extra_text)
        win = lane_window(getattr(self, "_up", None))     # [SSE 2026-11-23] 降级守卫也按道取窗口
        req2, clamped = clamp_max_tokens(req, est, window=win)
        if not clamped:
            return None
        log_ctx(req2, est, "透传(降级·上界估算)", clamped=True, window=win)
        return json.dumps(req2, ensure_ascii=False).encode("utf-8")

    # ---- face service (independent process on loopback, public path /face/*)
    #
    # The face API has its own API-key system and must NOT inherit the LLM auth/RAG/window
    # logic.  Route it before _gate and before any body parsing so images pass through
    # untouched.  Everything is streamed back; only the hop-by-hop headers are dropped.
    _FACE_PREFIX = _maas_vision.FACE_PREFIX

    def _is_face_path(self) -> bool:
        return _maas_vision.is_face_path(self.path, self._FACE_PREFIX)

    def _read_body_limited(self, max_bytes: int) -> bytes | None:
        n = int(self.headers.get("Content-Length") or 0)
        if n > max_bytes:
            self._send_json(413, {"ok": False, "error": {
                "code": "payload_too_large", "message": f"body exceeds {max_bytes} bytes"}})
            return None
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            self._send_json(411, {"ok": False, "error": {
                "code": "length_required", "message": "Content-Length is required for /face requests"}})
            return None
        return self.rfile.read(n) if n else b""

    def _face_proxy(self, method: str):
        _maas_vision.proxy_face_request(self, CFG, method, COUNTERS, log, dbg)



    # ---- 工作空间 / 工具（都要登录会话或 API token；按用户隔离目录）
    def _ws_uid(self) -> str:
        claims = self._session()
        if claims is not None:
            sub = re.sub(r"[^A-Za-z0-9_.-]", "_", str(claims.get("sub") or "anon"))[:48]
            return "u-" + sub
        raw = (self.headers.get("X-Api-Key") or self.headers.get("Authorization") or "").strip()
        if raw.lower().startswith("bearer "):
            raw = raw[7:].strip()
        return "k-" + hashlib.sha256(raw.encode()).hexdigest()[:16] if raw else "anon"

    def _hub_body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        try:
            d = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}

    def _hub_route(self, method: str):
        _gw_hub.handle_hub_route(self, method, _GW_DEPS)

    # ---- 服务端 Agent Runner：提交/断线重连/停止（委托至 platform/gateway/agent_routes.py）
    def _agent_run_post(self):
        _gw_agent.handle_agent_run_post(self, _GW_DEPS)

    def _agent_stream_get(self):
        _gw_agent.handle_agent_stream_get(self, _GW_DEPS)

    def _agent_stop_post(self):
        _gw_agent.handle_agent_stop_post(self, _GW_DEPS)

    # ---- 胡桃 TTS（委托至 platform/gateway/tts_routes.py）
    def _tts_route(self, method: str):
        _gw_tts.handle_tts_route(self, method, _GW_DEPS)

    # ---- 体验页的通用反向代理（/spark/* → Spark 网关，/tts/* → Voice Studio）
    #
    # 浏览器到不了集群内网（10.42.x）也不能持有 Spark 的 key，所以由网关代持。
    # 和 /face 一样：先鉴权（登录会话或 API token），再原样流式转发。
    def _require_user(self) -> bool:
        if self._session() is not None or _authorized(self.headers):
            return True
        self._send_json(401, {"error": {"code": "NOT_LOGGED_IN",
                                        "message": "这个接口需要登录或 API token"}})
        return False

    def _passthrough(self, method: str):
        _gw_tts.handle_passthrough(self, method, _GW_DEPS)

    def _tool_get(self, path: str):
        _gw_hub.handle_tool_get(self, path, _GW_DEPS)

    # ---- 在途上限 + 单客户端公平限流（2026-11-30 P0-2 + 2026-12-10 稳定性加固）
    def _client_key(self) -> str:
        sess_fn = getattr(self, "_session", None)
        if callable(sess_fn):
            try:
                claims = sess_fn()
                if isinstance(claims, dict) and claims.get("sub"):
                    return f"u:{claims['sub']}"
            except Exception:
                pass
        hdrs = getattr(self, "headers", None)
        if hdrs is not None:
            key = hdrs.get("x-api-key") or hdrs.get("Authorization") or ""
            if key:
                return "k:" + hashlib.sha256(str(key).encode()).hexdigest()[:12]
            xff = hdrs.get("X-Forwarded-For")
            if xff:
                return "ip:" + str(xff).split(",")[0].strip()
        addr = getattr(self, "client_address", None)
        if isinstance(addr, tuple) and addr:
            return f"ip:{addr[0]}"
        return "anon"

    def _enter_inflight(self) -> bool:
        """占用全局与单客户端在途名额；超限分别快速返回 503 / 429（带 Retry-After）。"""
        gate = INFLIGHT
        per_cap = int(MAX_INFLIGHT_PER_CLIENT or 0)
        ckey = None
        if per_cap > 0:
            ckey = Handler._client_key(self)
            with _CLIENT_INFLIGHT_LOCK:
                cur = _CLIENT_INFLIGHT.get(ckey, 0)
                if cur >= per_cap:
                    COUNTERS["rate_limited_429"] += 1
                    self._send_json(429, {"error": {"type": "rate_limit_exceeded",
                                                    "message": f"单客户端并发请求已达上限（{per_cap}），请稍后重试"}},
                                    headers={"Retry-After": "3", "Connection": "close"})
                    return False
                _CLIENT_INFLIGHT[ckey] = cur + 1
            self._client_inflight_key = ckey
        if gate is not None:
            if not gate.acquire(blocking=False):
                if ckey is not None:
                    with _CLIENT_INFLIGHT_LOCK:
                        rem = _CLIENT_INFLIGHT.get(ckey, 1) - 1
                        if rem <= 0:
                            _CLIENT_INFLIGHT.pop(ckey, None)
                        else:
                            _CLIENT_INFLIGHT[ckey] = rem
                    self._client_inflight_key = None
                COUNTERS["inflight_503_rejects"] += 1
                self._send_json(503, {"error": {"type": "overloaded",
                                                "message": "网关繁忙：在途请求已达上限，请稍后重试"}},
                                headers={"Retry-After": "5"})
                return False
            self._inflight_held = True
        return True

    def _leave_inflight(self):
        ckey = getattr(self, "_client_inflight_key", None)
        if ckey is not None:
            self._client_inflight_key = None
            with _CLIENT_INFLIGHT_LOCK:
                rem = _CLIENT_INFLIGHT.get(ckey, 1) - 1
                if rem <= 0:
                    _CLIENT_INFLIGHT.pop(ckey, None)
                else:
                    _CLIENT_INFLIGHT[ckey] = rem
        if getattr(self, "_inflight_held", False):
            self._inflight_held = False
            gate = INFLIGHT
            if gate is not None:
                try:
                    gate.release()
                except ValueError:
                    pass

    # ---- routes
    def do_HEAD(self):
        self._rec = None
        self._inflight_held = False
        if _is_search_web_path(self.path):
            _handle_search_web_request(self, "HEAD", self.path)
            return
        if _is_infra_path(self.path):
            _handle_infra_request(self, "HEAD", self.path, gw_snapshot_fn=health, oauth_session_fn=self._session, concurrency_fn=concurrency, gov_control={"get": _infra_gov_get, "update": _infra_gov_update})
            return
        path0 = self.path.split("?")[0]
        if _serve_skill_md(self, "HEAD"):
            return
        if path0 == "/face/health":
            up = str(CFG.get("face_upstream") or "http://127.0.0.1:8095").rstrip("/")
            code = 502
            try:
                with urllib.request.urlopen(f"{up}/face/health", timeout=3) as r:
                    code = r.status
            except urllib.error.HTTPError as e:
                code = e.code
            except Exception:
                code = 502
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if not self._gate(path0):
            return
        if CFG.get("gateway_static_cache", True) and _STATIC_CACHE.enabled and _STATIC_CACHE.handles(path0):
            code, hdrs, body = _STATIC_CACHE.get(self.path, if_none_match=self.headers.get("If-None-Match"))
            self.send_response(code)
            for hk, hv in hdrs.items():
                self.send_header(hk, hv)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return
        if path0 in ("/health", "/rag/health", "/rag/status"):
            data = json.dumps(health(), ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            return
        if path0 == "/v1/models":
            data = json.dumps({"object": "list", "data": backend_registry().list_models(int(time.time()))},
                              ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        # HTTP/1.1 keep-alive 下同一个 Handler 实例会连着服务多个请求，而 self._rec 是实例属性 ——
        # 不在这里清掉，上一条对话的记录会被后面的（比如 /metrics）继续写进去。必须按请求复位。
        self._rec = None
        self._inflight_held = False
        if is_ws_upgrade_request("GET", self.path, self.headers):
            self._ws_proxy()
            return
        if _is_search_web_path(self.path):
            _handle_search_web_request(self, "GET", self.path)
            return
        if _is_infra_path(self.path):
            _handle_infra_request(self, "GET", self.path, gw_snapshot_fn=health, oauth_session_fn=self._session, concurrency_fn=concurrency, gov_control={"get": _infra_gov_get, "update": _infra_gov_update})
            return
        if self._is_face_path():
            self._face_proxy("GET")
            return
        path0 = self.path.split("?")[0]
        if _serve_skill_md(self, "GET"):
            return
        if self._is_auth_path(path0):
            self._auth_get(path0, self._query())
            return
        if not self._gate(path0):
            return
        if self.path.split("?")[0] in ("/health", "/rag/health", "/rag/status"):
            self._send_json(200, health())
            return
        if self.path.split("?")[0] == "/concurrency":
            # 并发监控数据（前端 Monitor 页）：各通道引擎状态 + 代理侧在途/最近请求。
            # 必须在这里拦截、绝不落到引擎——引擎只有单路视角，而且按路径哈希会落到另一条通道。
            # 鉴权不在这里再判一次：上面 _gate 已经保证了「有会话或有 key」。
            # （原来这里还有一层只认 key 的检查，那会把登录用户挡在外面——他们本来就不带 key。）
            self._send_json(200, concurrency())
            return
        if self.path.split("?")[0] == "/agent/stream":
            self._agent_stream_get()
            return
        if self.path.split("?")[0].startswith(("/tool/", "/workspace")):
            self._hub_route("GET")
            return
        if self.path.split("?")[0] in ("/tts/say", "/tts/voices", "/tts/health"):
            self._tts_route("GET")
            return
        if self.path.split("?")[0].startswith(("/spark", "/tts")):
            self._passthrough("GET")
            return
        if self.path.split("?")[0] == "/chats":
            # 对话同步：只认**登录会话**（没有账号就谈不上「多端」），没登录就明说
            claims = self._session()
            if claims is None:
                self._send_json(401, {"error": {"code": "NOT_LOGGED_IN", "message": "对话同步需要登录"}})
                return
            data = chats_load(str(claims.get("sub") or "anon"))
            self._send_json(200, data)
            return
        if self.path.split("?")[0].startswith("/infer/"):
            # 推理记录（前端「记录」页）。必须在这里拦下——落到引擎上就是 404。
            self._infer_get(self.path.split("?")[0], self._query())
            return
        if self.path.split("?")[0] == "/v1/models":
            now = int(time.time())
            self._send_json(200, {"object": "list", "data": backend_registry().list_models(now)})
            return
        gpath = self.path.split("?")[0]
        if CFG.get("gateway_static_cache", True) and _STATIC_CACHE.enabled and _STATIC_CACHE.handles(gpath):
            code, hdrs, body = _STATIC_CACHE.get(self.path, if_none_match=self.headers.get("If-None-Match"))
            self.send_response(code)
            for hk, hv in hdrs.items():
                self.send_header(hk, hv)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if body:
                self.wfile.write(body)
            return
        if gpath == "/v1/status" and "?" not in self.path:
            ttl = float(CFG.get("status_cache_ttl_s", 0.15) or 0.0)
            up = pick_upstream(self.headers.get("X-Strata-Session") or self.path)
            if ttl > 0:
                now = time.monotonic()
                with _STATUS_CACHE_LOCK:
                    if _STATUS_CACHE["key"] == up and (now - _STATUS_CACHE["ts"]) < ttl and _STATUS_CACHE["body"]:
                        code = _STATUS_CACHE["code"]
                        ct = _STATUS_CACHE["ct"]
                        body = _STATUS_CACHE["body"]
                        hit = True
                    else:
                        hit = False
                if hit:
                    self.send_response(code)
                    self.send_header("Content-Type", ct)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                try:
                    with _STATUS_FETCH_LOCK:
                        now2 = time.monotonic()
                        with _STATUS_CACHE_LOCK:
                            if _STATUS_CACHE["key"] == up and (now2 - _STATUS_CACHE["ts"]) < ttl and _STATUS_CACHE["body"]:
                                code = _STATUS_CACHE["code"]
                                ct = _STATUS_CACHE["ct"]
                                body = _STATUS_CACHE["body"]
                                hit = True
                        if not hit:
                            req = urllib.request.Request(f"{up}/v1/status", method="GET")
                            auth_h = self.headers.get("Authorization")
                            xkey_h = self.headers.get("x-api-key")
                            if auth_h:
                                req.add_header("Authorization", auth_h)
                            elif xkey_h:
                                req.add_header("x-api-key", xkey_h)
                            elif API_KEY:
                                req.add_header("Authorization", f"Bearer {API_KEY}")
                            with urllib.request.urlopen(req, timeout=5) as r:
                                body = r.read()
                                ct = r.headers.get("Content-Type", "application/json; charset=utf-8")
                                code = r.status
                            if code == 200 and body:
                                with _STATUS_CACHE_LOCK:
                                    _STATUS_CACHE.update({"key": up, "ts": time.monotonic(), "code": code, "ct": ct, "body": body})
                    self.send_response(code)
                    self.send_header("Content-Type", ct)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                except Exception:
                    pass
        if gpath in ("/", "/v1/status", "/slots", "/props", "/monitor") or gpath.startswith(("/web/", "/fonts/")):
            self._proxy("GET", self.path, None, up=pick_upstream(self.headers.get("X-Strata-Session") or self.path))
            return
        if not self._enter_inflight():
            return
        try:
            self._proxy("GET", self.path, None, up=pick_upstream(self.headers.get("X-Strata-Session") or self.path))
        finally:
            self._leave_inflight()

    # ---- 推理记录（只读）
    #
    # 元信息列表/统计：登录会话**或** API token 都能看（脚本做实验要能拉数据）。
    # **内容**（/infer/raw）多一道：只认登录会话 —— 它是用户输入与模型回复的原文，
    # 界面上不展示，只为错误分析留的口子。
    def _infer_get(self, path: str, q: dict):
        _gw_hub.handle_infer_get(self, path, q, _GW_DEPS)

    def do_POST(self):
        self._rec = None                      # 见 do_GET 里的说明：连接复用时要按请求复位
        self._inflight_held = False
        if _is_search_web_path(self.path):
            _handle_search_web_request(self, "POST", self.path)
            return
        if _is_infra_path(self.path):
            _handle_infra_request(self, "POST", self.path, gw_snapshot_fn=health, oauth_session_fn=self._session, concurrency_fn=concurrency, gov_control={"get": _infra_gov_get, "update": _infra_gov_update})
            return
        if self._is_face_path():
            self._face_proxy("POST")
            return
        path = self.path.split("?")[0]
        if self._is_auth_path(path):
            self._auth_get(path, self._query())
            return
        if not self._gate(path):
            return
        if path in ("/tts/say", "/tts/voices", "/tts/health"):
            self._tts_route("POST")
            return
        if path == "/agent/run":
            self._agent_run_post()
            return
        if path == "/agent/stop":
            self._agent_stop_post()
            return
        if path.startswith(("/spark", "/tts")):
            self._passthrough("POST")
            return
        if path.startswith(("/tool/", "/workspace")):
            self._hub_route("POST")
            return
        try:
            body = self._read_body()
        except _BadContentLength as e:
            self.close_connection = True
            self._send_json(400, {"error": {"type": "invalid_request_error", "message": str(e)}},
                            headers={"Connection": "close"})
            return
        except _BodyTooLarge as e:
            COUNTERS["body_413_rejects"] += 1
            self.close_connection = True
            self._send_json(413, {"error": {"type": "payload_too_large", "message": str(e)}},
                            headers={"Connection": "close"})
            return
        if path == "/chats":
            claims = self._session()
            if claims is None:
                self._send_json(401, {"error": {"code": "NOT_LOGGED_IN", "message": "对话同步需要登录"}})
                return
            try:
                data = json.loads(body.decode("utf-8") or "{}")
                if not isinstance(data, dict) or not isinstance(data.get("chats"), list):
                    raise ValueError("格式不对：需要 {chats: [...], activeId}")
                store_used = chats_save(str(claims.get("sub") or "anon"), data)
            except Exception as e:
                self._send_json(400, {"error": {"message": str(e)}})
                return
            self._send_json(200, {"ok": True, "store": store_used,
                                  "count": len(data.get("chats") or [])})
            return
        if path in ("/v1/chat/completions", "/v1/messages"):
            try:
                _m = json.loads(body.decode("utf-8") or "{}").get("model")
            except Exception:
                _m = None
            if _m == "xiaoqiu" and "xiaoqiu" not in (CFG.get("model_routes") or {}):
                self._send_json(503, {"error": {"type": "model_offline",
                                                "message": "xiaoqiu 已下线"}})
                return
            if not self._enter_inflight():         # 2026-11-30 P0-2: 满了快速 503，不堆线程/FD
                return
            # 推理记录：**在这里开一条**（不是在 _rag_request 里）——降级、透传、组装三条路都要留档。
            # 与转发并行：热路径只做字段赋值，收尾只是一次非阻塞入队，落盘/上传在后台线程。
            self._rec = infer_store.begin(path, body, self.headers)
            try:
                self._rag_request(path, body)
            except (BrokenPipeError, ConnectionResetError):
                COUNTERS["client_disconnects"] += 1
            except Exception as e:                 # RAG 自身出错 -> 透传，但**不是原样**：先按上界估算压 max_tokens
                log("rag path failed, passing through:", repr(e))
                COUNTERS["degraded"] += 1
                infer_store.note_route(self._rec, mode="degraded")
                # 降级不等于放弃窗口守卫：原样转发一个必然超窗的请求，就是把 400 交回客户端。
                self._proxy("POST", self.path, body, new_body=self._guard_body(body),
                            up=getattr(self, "_up", None))
            finally:
                _r = getattr(self, "_rec", None) or {}
                infer_store.finish(_r, _r.get("state") or "completed",
                                   http_status=_r.get("http_status"))
                self._leave_inflight()
            return
        self._proxy("POST", self.path, body,
                    up=pick_upstream(self.headers.get("X-Strata-Session") or self.path))

    def do_DELETE(self):
        if _is_search_web_path(self.path):
            self._rec = None
            _handle_search_web_request(self, "DELETE", self.path)
            return
        if _is_infra_path(self.path):
            _handle_infra_request(self, "DELETE", self.path, gw_snapshot_fn=health, oauth_session_fn=self._session, concurrency_fn=concurrency, gov_control={"get": _infra_gov_get, "update": _infra_gov_update})
            return
        self._rec = None
        if self.path.split("?")[0].startswith(("/tool/", "/workspace")):
            self._hub_route("DELETE")
            return
        if self._is_face_path():
            self._face_proxy("DELETE")
            return
        self._send_json(405, {"error": {"code": "method_not_allowed",
                                        "message": "only /face supports DELETE"}})

    def do_PUT(self):
        self._rec = None
        if self._is_face_path():
            self._face_proxy("PUT")
            return
        self._send_json(405, {"error": {"code": "method_not_allowed",
                                        "message": "only /face supports PUT"}})

    def do_PATCH(self):
        self._rec = None
        if _is_search_web_path(self.path):
            _handle_search_web_request(self, "PATCH", self.path)
            return
        if self._is_face_path():
            self._face_proxy("PATCH")
            return
        self._send_json(405, {"error": {"code": "method_not_allowed",
                                        "message": "only /face supports PATCH"}})

    def do_OPTIONS(self):
        self._rec = None
        if _is_search_web_path(self.path):
            _handle_search_web_request(self, "OPTIONS", self.path)
            return
        if self._is_face_path():
            self._face_proxy("OPTIONS")
            return
        self.send_response(204)
        self.send_header("Allow", "GET, POST, DELETE, PUT, PATCH, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    # ---- the RAG path
    def _rag_request(self, path: str, body: bytes):
        COUNTERS["requests"] += 1
        self._t0 = time.perf_counter()          # debug timing: request -> upstream forward
        rec = getattr(self, "_rec", None)
        try:
            req = json.loads(body.decode("utf-8"))
        except Exception:
            infer_store.note_route(rec, mode="direct")
            self._proxy("POST", self.path, body)
            return
        messages = req.get("messages") or []
        orig_req = req
        if not messages:
            infer_store.note_route(rec, mode="direct")
            self._proxy("POST", self.path, body)
            return
        sess_key = session_key(self.headers, req)
        up = route_upstream(req.get("model"), sess_key)   # 模型 ID 定通道；没登记的模型走默认通道
        self._up = up
        infer_store.note_route(rec, model=req.get("model"), lane=up, lane_label=lane_label(up),
                               session=sess_key[:24])
        t_parse = time.perf_counter()
        reg = backend_registry()
        req_model = str(req.get("model") or "").strip()
        backend_spec = (reg.resolve_model(req_model) if req_model else None) or reg.by_url(up)
        is_strata_backend = True if backend_spec is None else backend_spec.supports_strata_status
        tj_injected = False
        body_changed = False
        if is_strata_backend:
            # 思考预算守卫：客户端没表达过思考偏好时，给"答复"留一份预算（见 thinking_guard 的说明）
            req, tj_injected = thinking_guard(req)
            _req_s = qwen_thinking_sampling(req)
            sampling_injected = _req_s is not req
            req = _req_s
            body_changed = tj_injected or sampling_injected
        elif backend_spec and backend_spec.upstream_model:
            req = dict(req)
            req["model"] = backend_spec.upstream_model
            body_changed = True
        # 文档预处理：PDF/DOCX/XLSX/XLS/CSV/文本 part 在网关抽出可读文本（扫描 PDF 渲染成页面图），
        # 并按 256K 窗口的剩余预算截断，避免整份文档一次性把 prompt 顶爆（引擎从不截断，超窗即 400）。
        doc_info = None
        if CFG.get("documents", {}).get("enabled", True):
            try:
                parts = doc_extract.find_documents(req, path, CFG)
                if parts:
                    base_req = doc_extract.without_documents(req, parts)
                    base_msgs = base_req.get("messages") or []
                    base_extra = (str(base_req.get("system") or "") +
                                  json.dumps(base_req.get("tools") or [], ensure_ascii=False))
                    other = est_prompt_tokens(base_msgs, base_extra, count_image_blocks(base_msgs))
                    # Reserve what the client actually asked to generate: in RAG-off mode the request
                    # is forwarded unchanged, so a huge max_tokens must not be hidden by gen_reserve_max.
                    try:
                        max_new = int(req.get("max_tokens") or req.get("max_completion_tokens")
                                      or CFG["gen_reserve_default"])
                    except (TypeError, ValueError):
                        max_new = int(CFG["gen_reserve_default"])
                    max_new = max(0, min(max_new, lane_window(up)))
                    docs_cfg = CFG.get("documents") or {}
                    room = (lane_window(up) - CFG["ctx_slack"] - other - max_new -
                            int(docs_cfg.get("reserve_tokens", 4096)))
                    doc_budget = min(int(docs_cfg.get("max_tokens", 120000)), room)
                    if doc_budget < 256:
                        raise doc_extract.DocumentError(
                            "document + conversation leaves no room in the 256K context; "
                            "shorten the conversation or lower max_tokens")
                    req, doc_info = doc_extract.transform(req, path, parts, doc_budget, CFG)
                    body_changed = True
                    COUNTERS["documents_parsed"] += len(parts)
                    COUNTERS["documents_chars"] += int(doc_info.get("chars") or 0)
                    if doc_info.get("truncated"):
                        COUNTERS["documents_truncated"] += 1
                    if doc_info.get("images"):
                        COUNTERS["documents_images"] += 1
                    log(f"document: {len(parts)} part(s) -> {doc_info['mode']} "
                        f"({doc_info.get('chars', 0)} chars, {doc_info.get('images', 0)} page images, "
                        f"budget {doc_budget} tok)")
            except doc_extract.DocumentError as e:
                COUNTERS["documents_errors"] += 1
                infer_store.note_route(rec, mode="doc_error", error=str(e))
                self._send_json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
        messages = req.get("messages") or []
        # RAG 关闭模式：不检索、不组装、不建会话，纯透传；窗口交给引擎原生 256K + 400/overfit 重试。
        # 用户明确要求“去掉 RAG、回调成 256K”；外面（客户端/中转）会自己控制上下文。
        if not CFG.get("rag_enabled", True) or not is_strata_backend:
            COUNTERS["no_rag"] += 1
            infer_store.note_route(rec, mode=(doc_info or {}).get("mode", "no_rag"))
            send_body = json.dumps(req, ensure_ascii=False).encode("utf-8") if body_changed else None
            est_for_proxy: int | None = None
            if is_strata_backend:
                window, slack = lane_window(up), CFG["ctx_slack"]
                tools_v = req.get("tools")
                extra = {"system": req.get("system"), "tools": tools_v}
                extra_text = str(req.get("system") or "") + (json.dumps(tools_v, ensure_ascii=False) if tools_v else "")
                est = est_prompt_tokens(messages, extra_text)
                est_for_proxy = est
                if est + count_margin(est) > window - slack:
                    dialect = "openai" if self.path.split("?")[0].startswith("/v1/chat/completions") else "anthropic"
                    n = count_tokens(messages, extra, up, dialect)
                    if n is not None:
                        n += image_allowance(messages)
                        if n + slack + count_margin(n) >= window:
                            COUNTERS["window_guard_rejects"] += 1
                            log(f"窗口预检(no_rag): prompt 实测 {n} + 残差 ≥ 窗口 {window}，本地拒绝（不进引擎、不浪费 GPU）")
                            infer_store.note_route(rec, http_status=400, mode="window_guard",
                                                   est=n, error=f"prompt {n} tokens 超出窗口 {window}（网关实测计数）")
                            self._send_json(400, overfit_error({"prompt": n, "window": window, "room": 0}))
                            return
                        req2, clamped = clamp_max_tokens(req, n, window=window)
                        if clamped:
                            if tj_injected:
                                req2 = refit_thinking_budget(req2)
                            send_body = json.dumps(req2, ensure_ascii=False).encode("utf-8")
                        log_ctx(req2 if clamped else req, n, "透传(no_rag·精确计数)", clamped=clamped, window=window)
                    else:
                        log("窗口预检(no_rag): 精确计数不可用，按原样透传（残差由引擎 400 改写网兜底）")
            self._proxy("POST", self.path, body, new_body=send_body, up=up,
                        model=req_model or req.get("model"), failover=is_strata_backend,
                        est_tokens=est_for_proxy)
            return
        gen_reserve = min(int(req.get("max_tokens") or CFG["gen_reserve_default"]), CFG["gen_reserve_max"])
        window = lane_window(up)                              # [SSE 2026-11-23] 按道取窗口（RAG 组装路径同口径）
        budget = window - CFG["ctx_slack"] - gen_reserve

        sess = get_session(sess_key)

        # 会话级串行锁：**从这里到组装结束**都不允许同一会话键上的第二个请求插进来。守卫比历史、
        # 分块入库、计数前缀缓存、组装块复用共享同一份会话状态，交错执行会让两个分叉的对话互相
        # 检索到对方的内容。转发放在锁外（上游是几十秒的长尾，不该占着锁）。
        send_body: bytes | None = None          # None = 原样转发客户端字节
        with sess.lock:
            # 会话完整性守卫：会话键是 hash(system+首条 user)，模板化客户端可能撞键——若本次消息序列与
            # 该会话已见历史对不上（公共前缀比"允许最后一轮不同"更短），立即重置检索状态，**绝不串上下文**
            hashes = [sha1(json.dumps(m, ensure_ascii=False, sort_keys=True)) for m in messages]
            k = 0
            while k < len(hashes) and k < len(sess.hist_hashes) and hashes[k] == sess.hist_hashes[k]:
                k += 1
            if sess.hist_hashes and k < len(sess.hist_hashes) - 1:
                log(f"session reset: history diverged at message {k}/{len(sess.hist_hashes)} (key {sess.key})")
                sess.reset()
            sess.hist_hashes = hashes

            sess.ingest(messages)                  # 无论走哪条路都先把新内容排进嵌入队列

            # 快速通道（关键性能路径）：**上界估算**都装得下时纯透传，连精确计数都不调。原因是 count_tokens
            # 对引擎而言是"另一次请求"：引擎默认不驻留已停车的对话，一次计数会把本会话的前缀状态挤出去，
            # 随后同会话生成从"复用前缀"退化为"整段重读"（实测 TTFT 0.1s→0.4s+，长提示更甚）。
            # 旧写法是 `est * 2 < budget`——那个 ×2 其实是在替估算兜底，一旦真实 token 超过估算的 2 倍就漏
            # （生产实测：估算 111k 放行 max_tokens 32000，引擎数到 231,775 → 400）。现在估算本身是上界
            # （按字符分类标定 + 每消息开销 + 图片展开），所以判据直接是 `est + 残差 ≤ 预算`。
            extra = {"system": req.get("system"), "tools": req.get("tools")}
            extra_text = str(req.get("system") or "") + json.dumps(req.get("tools") or [], ensure_ascii=False)
            imgs = count_image_blocks(messages)
            est = est_prompt_tokens(messages, extra_text, imgs)
            if est + count_margin(est) <= budget:
                COUNTERS["passthrough"] += 1
                infer_store.note_route(rec, mode="est", est=est)
                log_ctx(req, est, "透传(快通道·上界估算)", window=window)
                # 只有真的改了请求（注入思考预算 / 抽出文档）才重编码；否则一个字节都不动
                if body_changed:
                    send_body = json.dumps(req, ensure_ascii=False).encode("utf-8")
            else:
                # 精确计数（前缀复用）：客户端逐轮追加时，上次请求的 messages 是本次的前缀——只精算新增轮，
                # 超长会话（>256K）下把每轮"整段重计数"（秒级）压到"只算新轮"（毫秒级）
                t_count0 = time.perf_counter()
                kc = 0
                while kc < len(hashes) and kc < len(sess.count_hashes) and hashes[kc] == sess.count_hashes[kc]:
                    kc += 1
                if kc < len(sess.count_hashes):     # 历史被改写/截断：不能复用，整段重算
                    kc = 0
                total = None
                if kc > 0:
                    tail = messages[kc:]
                    # 前缀复用计数：新轮单独计数时也要带上 tools/system（它们是每轮都重发的固定开销）
                    n_tail = count_tokens(tail, extra, up) if tail else 0
                    if n_tail is not None:
                        total = sess.count_total + n_tail + CFG["msg_overhead_tokens"] + image_allowance(tail)
                        dbg(f"count: prefix {kc} msgs reused ({sess.count_total} tok) + {len(tail)} new ({n_tail} tok)")
                if total is None:
                    total = count_tokens(messages, extra, up)
                    if total is not None:
                        total += image_allowance(messages)     # count_tokens 把一张图只数 1 个 pad，引擎会展开成几百
                if total is not None:
                    sess.count_hashes, sess.count_total = hashes, total
                else:
                    total = est                            # 计数不可用：退化为**上界**估算（宁可多组装，不可超窗）
                dbg(f"timing: parse+session {(t_parse - self._t0) * 1000:.0f}ms, count "
                    f"{(time.perf_counter() - t_count0) * 1000:.0f}ms (est {est}, exact {total}, images {imgs}, "
                    f"prefix-reuse {kc > 0})")

                # 安全余量：计数走 Anthropic 渲染，引擎最终可能按 OpenAI 渲染（市场把 Anthropic 转成 OpenAI），
                # 两者模板不同会有几 % 的差；宁可早组装，绝不让引擎 400（引擎从不截断超窗请求）
                margin = count_margin(total)
                if total + margin <= budget:
                    COUNTERS["passthrough"] += 1
                    infer_store.note_route(rec, mode="exact", est=total)
                    req2, clamped = clamp_max_tokens(req, total, window=window)
                    if clamped and tj_injected:      # max_tokens 被压小 → 补的思考预算也要跟着压
                        req2 = refit_thinking_budget(req2)
                    log_ctx(req2, total, "透传(精确计数)", clamped=clamped, window=window)
                    if clamped or body_changed:
                        send_body = json.dumps(req2, ensure_ascii=False).encode("utf-8")
                else:
                    new_req, info = assemble(sess, req, messages, total, up)
                    assembled_tokens = info.get("final_tokens") or (info["recent_tokens"] + info["memory_tokens"])
                    new_req, clamped = clamp_max_tokens(new_req, assembled_tokens, window=window)
                    if clamped and tj_injected:      # 同上：组装路径也会压 max_tokens
                        new_req = refit_thinking_budget(new_req)
                    COUNTERS["assembled"] += 1
                    infer_store.note_route(rec, mode="assembled", est=total,
                                           recent_tokens=info.get("recent_tokens"),
                                           memory_tokens=info.get("memory_tokens"),
                                           block_reused=info.get("reused_block"),
                                           retrieve_ms=round(float(info.get("retrieve_ms") or 0), 1))
                    # RAG 的"前后对照"：这一段的全部依据（窗口/预算/查询指纹/每块明细）都留档，
                    # 出问题时要能复盘"当时为什么这么组装"，而不是只看最后的 token 数。
                    infer_store.note_rag(rec, info)
                    log_ctx(new_req, assembled_tokens,
                            "组装" + ("" if info.get("final_exact") else "(计数不可用·上界估算)"),
                            extra=info, was_total=total, clamped=clamped, window=window)
                    log(f"assembled: {total} tok -> {info['recent_tokens'] + info['memory_tokens']} tok "
                        f"(recent {info['recent_tokens']}, memory {info['memory_tokens']}, "
                        f"block {'reused' if info['reused_block'] else 'built'} in {info['retrieve_ms']:.0f}ms)")
                    send_body = json.dumps(new_req, ensure_ascii=False).encode("utf-8")

        # 记下「客户端原始请求」与「真正发往引擎的请求」——超窗组装后两者不同，错误分析要看这个差。
        # send_body is None = 一个字节都没动，发出去的就是客户端那份。
        try:
            sent = json.loads(send_body.decode("utf-8")) if send_body is not None else orig_req
        except ValueError:
            sent = None
        # client = 客户端原始请求（文档抽取/思考预算注入之前的版本），sent = 真正发往引擎的请求
        infer_store.note_request(rec, orig_req, sent, client_bytes=len(body),
                                 sent_bytes=len(send_body) if send_body is not None else len(body))
        self._proxy("POST", self.path, body, new_body=send_body, up=up, model=req.get("model"))


# ----------------------------------------------------------------------------- 并发监控
# 公网 8080 是唯一入口，这里也是唯一能同时看到"两条通道 + 全部在途请求"的地方：把每个推理请求的
# 生老病死登记下来（REG/RECENT），连同各通道引擎状态（LANE_CACHE，后台线程轮询）一起交给
# GET /concurrency，前端 Monitor 页据此展示并发。热路径只做整数累加与字段赋值，不解析任何响应体。

REG: dict[str, dict] = {}                  # 请求 id -> 在途条目
RECENT: deque = deque(maxlen=200)          # 已结束的条目，新的在后
REG_LOCK = threading.Lock()
_REG_SEQ = [0]
_INFER_PATHS = ("/v1/chat/completions", "/v1/messages")


def lane_label(url: str) -> str:
    """通道显示名：配置 lane_labels 优先，否则按 model_routes 反查，最后退化到端口号。"""
    labels = CFG.get("lane_labels") or {}
    if url in labels:
        return str(labels[url])
    for m, u in (CFG.get("model_routes") or {}).items():
        if str(u).rstrip("/") == url:
            return m
    return url.rsplit(":", 1)[-1]


def _authorized(headers) -> bool:
    """/concurrency 的鉴权：与引擎一致，接受 `Authorization: Bearer <key>` 或 `x-api-key`。"""
    if not API_KEY:
        return True
    given = headers.get("Authorization", "")
    given = given[7:].strip() if given.lower().startswith("bearer ") else (headers.get("x-api-key") or "")
    return hmac.compare_digest(given.encode("utf-8"), API_KEY.encode("utf-8"))


def reg_open(path: str, lane: str, model: str | None, headers) -> dict:
    """登记一个推理请求，返回它的条目（之后由持有它的请求线程单写，不额外加锁）。"""
    with REG_LOCK:
        _REG_SEQ[0] += 1
        rid = f"r{_REG_SEQ[0]}"
        now = time.time()
        entry = {"id": rid, "path": path, "lane": lane, "lane_label": lane_label(lane),
                 "model": model, "session": (headers.get("X-Strata-Session") or "")[:24] or None,
                 "state": "queued", "started_at": now, "forward_at": None, "first_chunk_at": None,
                 "bytes_out": 0, "events": 0, "est_tokens": 0, "last_activity": now,
                 "stream": None, "error": None, "closed": False}
        REG[rid] = entry
    return entry


def reg_close(entry: dict | None, state: str, error: str | None = None):
    """结束一个条目：移出在途表、进入最近列表。可重复调用（超窗重试会走两次）。"""
    if not entry or entry.get("closed"):
        return
    entry["closed"] = True
    entry["state"] = state
    entry["ended_at"] = time.time()
    if error:
        entry["error"] = str(error)[:300]
    with REG_LOCK:
        REG.pop(entry["id"], None)
        RECENT.append(dict(entry))


def _entry_view(e: dict, now: float) -> dict:
    """条目的对外视图：补上时长、首字延迟（TTFT）与实时估算速度。"""
    v = dict(e)
    v["elapsed_s"] = round(now - e["started_at"], 1)
    first = e.get("first_chunk_at")
    v["ttft_s"] = round(first - e["started_at"], 2) if first else None
    v["tok_s"] = round(e["est_tokens"] / (now - first), 1) if first and now > first else None
    return v


def lane_poller():
    return _LLM_ROUTER.lane_poller()


def _reap_stale_entries():
    """[SSE 2026-10-31] 并发台账的清道夫。引擎在流式中途死掉（换引擎/看门狗杀）时，代理这一路的
    `finally` 有时随线程一起没了执行机会，条目就永远停在 streaming/queued——监控页于是挂着一排
    "15 小时读取中"的幽灵（实测普道 19 条，bytes_out 冻死 90 分钟，而引擎 live=idle）。
    规则：未关闭且 `last_activity`（每转发一块就刷新，2486/1865）超过 stale_entry_s（默认 900s，
    0=关）→ 记 stale 结掉。真在出字的长思考流每块都刷新活动，不会被误杀。"""
    stale_s = float(CFG.get("stale_entry_s") or 900)
    if stale_s <= 0:
        return
    now = time.time()
    with REG_LOCK:
        dead = [e for e in REG.values()
                if not e.get("closed") and now - max(e.get("last_activity") or 0, e.get("started_at") or 0) > stale_s]
    for e in dead:
        reg_close(e, "stale", "watchdog: no bytes for too long")
    if dead:
        log(f"并发台账：回收 {len(dead)} 条无活动残留（>{int(stale_s)}s 未结且无字节）")




# ============================ 每用户工作空间（SSE 2026-11-02） ============================
#
# 每个登录用户（或每把 API token）一个独立目录，互不可见：
#   <root>/<uid>/skills/*.md      用户上传的 skill（会进 agent 的系统提示）
#   <root>/<uid>/mcp.json         用户自己的 MCP server 配置
#   <root>/<uid>/images/*.png     生成过的图片（留在工作空间里，刷新还在）
#
# 隔离口径：目录名来自 OAuth 的 sub 或 API token 的 sha256 前 16 位；所有路径都先过
# _ws_safe()，文件名不允许出现分隔符或 ".."，保证逃不出自己的目录。
# [SSE 2026-12-10] 工作空间文件/Lab/签名直链/检索已剥离至 /home/cloud/apps/workspace/files.py；
# 此处保留原符号薄委托，保证全量接口与既有调用方 100% 兼容。
_WS_FILES = _WorkspaceFiles(lambda: CFG, lambda: API_KEY, log)
WS_LOCK = _WS_FILES.ws_lock
_LAB_LOCK = _WS_FILES.lab_lock
_MCP_TOOL_TIMEOUT = _web_tools.MCP_TOOL_TIMEOUT


def _ws_root() -> Path:
    return _WS_FILES.ws_root()


def lab_cfg() -> dict:
    return _WS_FILES.lab_cfg()


def lab_dir(uid: str) -> Path:
    return _WS_FILES.lab_dir(uid)


def ensure_lab(uid: str, force: bool = False, backup: bool = True) -> Path:
    return _WS_FILES.ensure_lab(uid, force=force, backup=backup)


def ws_dir(uid: str) -> Path:
    return _WS_FILES.ws_dir(uid)


def ws_skills(uid: str) -> list:
    return _WS_FILES.ws_skills(uid)


def ws_mcp(uid: str) -> list:
    return _WS_FILES.ws_mcp(uid)


def ws_write_mcp(uid: str, servers: list) -> None:
    _WS_FILES.ws_write_mcp(uid, servers)


def _ws_img_sig(uid: str, name: str, exp: int) -> str:
    return _WS_FILES.ws_img_sig(uid, name, exp)


def ws_image_url(uid: str, name: str, days: int = 7) -> str:
    return _WS_FILES.ws_image_url(uid, name, days=days)


def ws_images(uid: str) -> list:
    return _WS_FILES.ws_images(uid)


def ws_path(uid: str, rel: str) -> Path:
    return _WS_FILES.ws_path(uid, rel)


def ws_tree(uid: str, max_entries: int = 4000) -> list:
    return _WS_FILES.ws_tree(uid, max_entries=max_entries)


def ws_search(uid: str, q: str, limit: int = 60) -> list:
    return _WS_FILES.ws_search(uid, q, limit=limit)


# [SSE 2026-12-10] 沙盒执行与后台任务已剥离至 /home/cloud/apps/workspace/sandbox.py；
# 此处保留原符号薄委托，保证全量接口与既有调用方 100% 兼容。
_SANDBOX_MGR = _SandboxManager(
    get_lab_cfg=lambda: lab_cfg(),
    get_ws_dir=lambda uid: ws_dir(uid),
    resolve_ws_path=lambda uid, rel: ws_path(uid, rel),
    sandbox_cfg=dict(_DEFAULT_SANDBOX),
)
SANDBOX = _SANDBOX_MGR.sandbox
JOBS = _SANDBOX_MGR.jobs
JOBS_LOCK = _SANDBOX_MGR.jobs_lock
JOB_MAX_RUNNING = _SANDBOX_MGR.job_max_running


def _sandbox_env(env_id: str) -> dict:
    return _SANDBOX_MGR.env_spec(env_id)


def _env_argv(env: dict) -> list[str]:
    return _SANDBOX_MGR.env_argv(env)


def _sandbox_limits(timeout_s: float, lab: bool = False):
    return _SANDBOX_MGR.sandbox_limits(timeout_s, lab)


def _sandbox_envvars(env: dict, work: Path) -> dict:
    return _SANDBOX_MGR.sandbox_envvars(env, work)


def run_code(uid: str, env_id: str, code: str, timeout_s: float = 30.0, files=None,
             stdin: str = "", in_place: bool = False, cwd_rel: str | None = None,
             force: bool = False) -> dict:
    return _SANDBOX_MGR.run_code(uid, env_id, code, timeout_s, files, stdin, in_place, cwd_rel, force)


def job_start(uid: str, env_id: str, args, files=None, cwd_rel: str | None = None,
              timeout_s: float = 1800.0, force: bool = False) -> dict:
    return _SANDBOX_MGR.job_start(uid, env_id, args, files, cwd_rel, timeout_s, force)


def job_status(uid: str, jid: str, offset: int = 0, max_bytes: int = 200_000) -> dict:
    return _SANDBOX_MGR.job_status(uid, jid, offset, max_bytes)


def job_stop(uid: str, jid: str) -> dict:
    return _SANDBOX_MGR.job_stop(uid, jid)


def job_list(uid: str, limit: int = 30) -> list:
    return _SANDBOX_MGR.job_list(uid, limit)


# ------------------------------------------------------------------ 个人知识库（RAG）
#
# 每个用户一个独立的小型向量库：<uid>/.kb/<doc>.json。文档切块后用 bge-m3 嵌入，
# 检索时先余弦召回、再用 bge-reranker-v2-m3 精排；两个服务都在集群内，走稳定 DNS。
# 这不是 1M 长上下文那条主 RAG（那条是 rag_enabled），而是给 agent 用的「我的资料」。
# [SSE 2026-12-10] 个人知识库（RAG）已剥离至 /home/cloud/apps/kb/store.py；
# 此处保留原符号薄委托，保证全量接口与既有调用方 100% 兼容。
_KB_STORE = _KnowledgeBaseStore(
    get_cfg=lambda: CFG,
    ws_dir_fn=lambda uid: ws_dir(uid),
    ws_path_fn=lambda uid, rel: ws_path(uid, rel),
    fetch_fn=lambda url, mc: tool_fetch(url, max_chars=mc),
    doc_extract_mod=doc_extract,
    dbg_fn=dbg,
)
KB_LOCK = _KB_STORE.lock


def _kb_root(uid: str) -> Path:
    return _KB_STORE.kb_root(uid)


def _embed_texts(texts: list[str]) -> list[list[float]]:
    return _KB_STORE.embed_texts(texts)


def _doc_text_from_bytes(data: bytes, name: str) -> str:
    return _KB_STORE.doc_text_from_bytes(data, name)


def kb_add(uid: str, name: str = "", text: str | None = None, path: str | None = None,
           url: str | None = None) -> dict:
    return _KB_STORE.add(uid, name=name, text=text, path=path, url=url)


def _kb_docs(uid: str) -> list[dict]:
    return _KB_STORE.docs(uid)


def kb_list(uid: str) -> dict:
    return _KB_STORE.list(uid)


def kb_delete(uid: str, doc_id: str) -> dict:
    return _KB_STORE.delete(uid, doc_id)


def _rerank(query: str, docs: list[str]) -> list[float] | None:
    return _KB_STORE.rerank(query, docs)


def kb_search(uid: str, q: str, k: int = 6, rerank: bool = True) -> dict:
    return _KB_STORE.search(uid, q, k=k, rerank=rerank)


# ------------------------------------------------------------------ 胡桃 TTS
#
# Voice Studio 的 9882 worker 已经常驻加载 run 122（胡桃）的权重；本 Pod 用 SSH 隧道
# 把 127.0.0.1:9882 映射过去（supervisor: tts-tunnel）。这里直接调 GPT-SoVITS 的 /tts，
# 不需要 Voice Studio 的 API Key，也不把任何密钥放进浏览器。
TTS_LOCK = threading.Lock()


def tts_cfg() -> dict:
    return _maas_tts.resolve_tts_cfg(CFG)


def tts_clean(text: str) -> str:
    return _maas_tts.clean_tts_text(text)


def tts_say(text: str, speed: float = 1.0) -> bytes:
    return _maas_tts.synthesize_wav(CFG, text, speed)


def ws_meta(uid: str) -> dict:
    return _WS_FILES.ws_meta(uid, kb_list, job_list)


def _safe_url(url: str) -> str:
    return _web_tools.safe_url(url)


def tool_fetch(url: str, max_chars: int = 8000) -> dict:
    return _web_tools.tool_fetch(url, max_chars=max_chars)


def tool_image_search(q: str, n: int = 6) -> dict:
    return _web_tools.tool_image_search(q, n=n)


def tool_fetch_image(url: str, max_bytes: int = 8 * 1024 * 1024) -> dict:
    return _web_tools.tool_fetch_image(url, max_bytes=max_bytes)


def tool_mcp_list(uid: str) -> dict:
    return _web_tools.tool_mcp_list(ws_mcp, mcp_client, uid)


def tool_mcp_call(uid: str, server: str, name: str, args: dict) -> dict:
    return _web_tools.tool_mcp_call(ws_mcp, mcp_client, uid, server, name, args, _MCP_TOOL_TIMEOUT)


# ======================== 工作空间结束 ========================

# ============================ 外部服务监控（SSE 2026-11-02） ============================
# 已剥离至 /home/cloud/platform/monitor/services.py 与 /home/cloud/apps/tools/web_tools.py；
# 此处保留原符号薄委托，保证全量接口与既有测试 100% 兼容。
_SVC_MONITOR = _ServiceMonitor(lambda: CFG, DEFAULTS, lambda: COUNTERS)
SVC_LOCK = _SVC_MONITOR.svc_lock
SVC_CACHE = _SVC_MONITOR.svc_cache
_GPU_LOCK = _SVC_MONITOR.gpu_lock
_GPU_CACHE = _SVC_MONITOR.gpu_cache
_SPARK_GPU = _SVC_MONITOR.spark_gpu


def spark_key() -> str:
    return _SVC_MONITOR.spark_key()


def service_defs() -> list:
    return _SVC_MONITOR.service_defs()


def svc_poller():
    return _SVC_MONITOR.poller_loop()


def services_snapshot() -> list:
    return _SVC_MONITOR.services_snapshot()


def gpu_snapshot() -> list:
    return _SVC_MONITOR.gpu_snapshot()


def _sample_spark_gpu():
    return _SVC_MONITOR.sample_spark_gpu()


def spark_snapshot() -> dict:
    return _SVC_MONITOR.spark_snapshot()


def tool_search(q: str, n: int = 5) -> dict:
    return _bing_rss_search(q, n)


# ======================= 外部服务监控结束 =======================

def concurrency() -> dict:
    """GET /concurrency：各通道引擎状态 + 代理侧全部在途/最近请求（前端 Monitor 页的数据源）。"""
    now = time.time()
    with REG_LOCK:
        live = [_entry_view(dict(e), now) for e in REG.values()]
        recent = [_entry_view(dict(e), now) for e in list(RECENT)[-60:]]
    with LANE_LOCK:
        cache = {u: dict(v) for u, v in LANE_CACHE.items()}
    lanes = []
    for u in upstreams():
        c = cache.get(u) or {}
        st, mt = c.get("status") or {}, c.get("metrics") or {}
        machine = st.get("machine") or {}
        lanes.append({
            "url": u, "label": lane_label(u), "model": st.get("model"),
            # 窗口：/health 的静态值优先（引擎未加载时别处的 0 会把占用率算成「无」）
            "max_context": (c.get("health") or {}).get("max_context") or (st.get("context") or {}).get("max_positions"),
            "up": bool(st) and not c.get("error"), "loaded": st.get("loaded"),
            "serving_slots": (st.get("concurrency") or {}).get("serving"),
            "in_flight": sum(1 for e in live if e["lane"] == u),
            "engine_in_flight": (st.get("activity") or {}).get("in_flight"),
            # [SSE 2026-11-30] 逐槽可观测性（serve 侧 /v1/status.concurrency）：前端 Monitor 页可直接画
            # “哪个槽在 prefill/decoding、卡了多久、谁占着控制行、几个在排队”。老引擎没有这些字段 → None。
            "slots": (st.get("concurrency") or {}).get("slots"),
            "waiting": (st.get("concurrency") or {}).get("waiting"),
            "ctl_holder": (st.get("concurrency") or {}).get("ctl_holder"),
            "uptime_s": st.get("uptime_s"), "gpu": machine.get("gpu"), "ram": machine.get("ram"),
            # 逐卡读数（带卡号）。老引擎不下发 `gpus` → 这里是 None，前端退回用 `gpu`（那张卡没号，标「未上报」）；
            # 层切分（一条道两张卡）时 `gpu` 是合计值、`gpus` 才是一张张的，监控页必须按 `gpus` 画。
            "gpus": machine.get("gpus"),
            "live": mt.get("live"), "totals": mt.get("totals"),
            # 每条道自己的引擎事实（窗口多大、专家驻留占多少显存）。监控页的「上下文占用」要**一条道一行**，
            # 而 `/metrics` 被会话粘性钉在一条道上，页面自己拿不到另一条道的窗口 —— 只能在这里顺路带上来。
            "engine": mt.get("engine"),
            "requests": (mt.get("requests") or [])[:12], "history": mt.get("history"),
            "error": c.get("error"), "last_seen": c.get("ts"), "last_ok": c.get("last_ok")})
    with SESSIONS_LOCK:
        sessions = len(SESSIONS)
    with EMB_LOCK:
        embed_cache = len(EMB_CACHE)
    return {"time": now, "mode": "single" if len(lanes) <= 1 else "multi", "lanes": lanes,
            "aggregate": {"lanes": len(lanes), "lanes_up": sum(1 for l in lanes if l["up"]),
                          "in_flight": len(live),
                          "generating": sum(1 for e in live if e["state"] == "streaming"),
                          "est_tokens_out": sum(e["est_tokens"] for e in live),
                          "tok_s": round(sum(e["tok_s"] or 0 for e in live), 1)},
            "in_flight": live, "recent": recent,
            "services": services_snapshot(), "gpus": gpu_snapshot(), "spark": spark_snapshot(),
            "proxy": {"uptime_s": int(now - START_TS), "counters": dict(COUNTERS), "sessions": sessions,
                      "embed_queue": EMB_QUEUE.qsize(), "embed_cache": embed_cache,
                      "metrics_lane": pick_upstream("/metrics")}}


_INFER_STATUS_LOCK = threading.Lock()
_INFER_STATUS_CACHE: dict = {"ts": 0.0, "val": None}


def _cached_infer_status() -> dict:
    ttl = float(CFG.get("health_upstream_cache_ttl_s", 1.0) or 0.0)
    if ttl <= 0:
        return infer_store.status()
    now = time.monotonic()
    with _INFER_STATUS_LOCK:
        if _INFER_STATUS_CACHE["val"] is not None and (now - _INFER_STATUS_CACHE["ts"]) < ttl:
            return _INFER_STATUS_CACHE["val"]
    val = infer_store.status()
    with _INFER_STATUS_LOCK:
        _INFER_STATUS_CACHE["ts"] = time.monotonic()
        _INFER_STATUS_CACHE["val"] = val
    return val


def health() -> dict:
    with SESSIONS_LOCK:
        sess_info = [{"key": s.key[:24], "chunks": len(s.chunks), "vectors": len(s.vectors),
                      "assemblies": s.assemblies, "age_s": int(time.time() - s.created)} for s in SESSIONS.values()]
    up_list = tuple(upstreams())
    up_ttl = float(CFG.get("health_upstream_cache_ttl_s", 1.0) or 0.0)
    ups = None
    if up_ttl > 0:
        now_m = time.monotonic()
        with _UPSTREAM_HEALTH_LOCK:
            if _UPSTREAM_HEALTH_CACHE["key"] == up_list and (now_m - _UPSTREAM_HEALTH_CACHE["ts"]) < up_ttl:
                ups = dict(_UPSTREAM_HEALTH_CACHE["ups"])
    if ups is None:
        ups = {}
        for u in up_list:
            try:
                r = http_json(f"{u}/health", None, 5)
                ups[u] = r.get("status", "?")
            except Exception as e:
                ups[u] = f"down: {e!r}"
        if up_ttl > 0:
            with _UPSTREAM_HEALTH_LOCK:
                _UPSTREAM_HEALTH_CACHE.update({"key": up_list, "ts": time.monotonic(), "ups": dict(ups)})
    up = "ok" if all(v == "ok" for v in ups.values()) else ("部分不可用" if any(v == "ok" for v in ups.values()) else "down")
    with EMB_LOCK:
        emb = len(EMB_CACHE)
    reg = backend_registry()
    return {"status": "ok", "uptime_s": int(time.time() - START_TS), "upstream": up, "upstreams": ups,
            "model_routes": reg.all_model_routes(),
            "backends": reg.summary(),
            "infer_store": _cached_infer_status(),
            "sessions": sess_info, "embed_cache": emb, "embed_dim": _RAG_CTX.emb_dim,
            "embed_queue": EMB_QUEUE.qsize(), "counters": dict(COUNTERS),
            "connections": _GW_SERVER.stats() if _GW_SERVER is not None else None,
            "static_cache": _STATIC_CACHE.stats(),
            "config": {k: CFG[k] for k in ("rag_enabled", "max_context", "recent_window_tokens", "chunk_tokens",
                                           "assembly_ttl_s", "score_w_rerank",
                                           "structure_chunking", "context_expand_ratio",
                                           "block_drift_rebuild", "block_relevance_min",
                                           "image_tokens", "clamp_margin_tokens", "retry_on_overfit",
                                           "documents")}}


# ============================ 服务端 Agent Runner（2026-11-05） ============================
#
# 为什么放在服务端：agent 的运行不能绑在浏览器标签页上。切页面/刷新/关标签后，
# 模型流和工具执行都要继续，页面回来时按事件 seq 重放即可。客户端只负责显示。
#
# 事件存两份：内存（在线客户端实时等） + /home/cloud/logs/agent-runs/<id>.jsonl（刷新重放）。
# [SSE 2026-12-10] 服务端 Agent Runner 已剥离至 /home/cloud/apps/agent/runner.py；
# 此处保留原符号薄委托，保证全量接口与既有调用方 100% 兼容。
def _agent_upstream(model: str) -> str:
    spec = backend_registry().resolve_model(model or "")
    if spec is not None:
        return spec.base_url
    routes = CFG.get("model_routes") or {}
    return str(routes.get(model) or CFG.get("default_upstream") or CFG["upstream"]).rstrip("/")


_AGENT_RUNNER = _AgentRunner(
    get_cfg=lambda: CFG,
    get_api_key=lambda: API_KEY,
    resolve_upstream_fn=_agent_upstream,
    ws_dir_fn=ws_dir,
    ws_path_fn=ws_path,
    ws_tree_fn=ws_tree,
    ws_search_fn=ws_search,
    ws_image_url_fn=ws_image_url,
    run_code_fn=run_code,
    job_start_fn=job_start,
    job_status_fn=job_status,
    job_stop_fn=job_stop,
    kb_add_fn=kb_add,
    kb_search_fn=kb_search,
    tool_search_fn=tool_search,
    tool_fetch_fn=tool_fetch,
    tool_image_search_fn=tool_image_search,
    concurrency_fn=concurrency,
    spark_key_fn=spark_key,
)
AGENT_RUNS = _AGENT_RUNNER.runs
AGENT_LOCK = _AGENT_RUNNER.lock
AGENT_DIR = _AGENT_RUNNER.agent_dir()


def _agent_log(run_id: str) -> Path:
    return _AGENT_RUNNER.log_path(run_id)


def _agent_meta_path(run_id: str) -> Path:
    return _AGENT_RUNNER.meta_path(run_id)


def _agent_write_meta(run: dict) -> None:
    _AGENT_RUNNER.write_meta(run)


def _agent_emit(run: dict, typ: str, **fields) -> None:
    _AGENT_RUNNER.emit(run, typ, **fields)


def agent_get(run_id: str) -> dict | None:
    return _AGENT_RUNNER.get(run_id)


def agent_events_after(run: dict, cursor: int) -> list:
    return _AGENT_RUNNER.events_after(run, cursor)


def agent_cleanup() -> None:
    _AGENT_RUNNER.cleanup()


def _agent_tool_uid(uid: str) -> str:
    return uid or "anon"


def agent_execute_tool(uid: str, name: str, args: dict) -> tuple[dict, str | None]:
    return _AGENT_RUNNER.execute_tool(uid, name, args)


def _agent_generate_image(uid: str, a: dict) -> tuple[dict, str | None]:
    return _AGENT_RUNNER.generate_image(uid, a)


def _agent_engine_stream(up: str, body: dict):
    return _AGENT_RUNNER.engine_stream(up, body)


def agent_worker(run: dict) -> None:
    _AGENT_RUNNER.worker(run)


def agent_start(uid: str, chat_id: str, model: str, messages: list, max_rounds: int = AGENT_MAX_ROUNDS,
                params: dict | None = None) -> str:
    return _AGENT_RUNNER.start(uid, chat_id, model, messages, max_rounds=max_rounds, params=params)


_GW_DEPS = sys.modules[__name__]


def main():
    global CFG, API_KEY, OAUTH, INFLIGHT
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    a = ap.parse_args()
    CFG = load_config(a.config)
    API_KEY = Path(CFG["api_key_file"]).read_text().strip()
    limit = int(CFG.get("max_inflight") or 0)
    INFLIGHT = threading.BoundedSemaphore(limit) if limit > 0 else None
    log(f"max_inflight={limit if limit > 0 else 'off'}")
    global MAX_INFLIGHT_PER_CLIENT, LONG_SEM, LONG_CTX_TOKENS, LONG_CTX_MAX, LONG_CTX_MAX_QUEUE, LONG_CTX_MAX_WAIT_S
    MAX_INFLIGHT_PER_CLIENT = int(CFG.get("max_inflight_per_client") or 0)
    LONG_CTX_TOKENS = int(CFG.get("long_ctx_tokens") or 8192)
    LONG_CTX_MAX = int(CFG.get("long_ctx_max") or 2)
    LONG_CTX_MAX_QUEUE = int(CFG.get("long_ctx_max_queue") or 8)
    LONG_CTX_MAX_WAIT_S = float(CFG.get("long_ctx_max_wait_s") or 90.0)
    LONG_SEM = threading.BoundedSemaphore(LONG_CTX_MAX) if LONG_CTX_MAX > 0 else None
    log(f"admission: max_inflight={limit or 'off'} per_client={MAX_INFLIGHT_PER_CLIENT or 'off'} "
        f"long_ctx=>{LONG_CTX_TOKENS}tok cap={LONG_CTX_MAX or 'off'} q={LONG_CTX_MAX_QUEUE} wait={LONG_CTX_MAX_WAIT_S:.0f}s")
    OAUTH = ssecho_auth.build(CFG, Path(a.config).parent)
    if OAUTH.cfg.configured():
        log(f"oauth: app_id={OAUTH.cfg.app_id} redirect={OAUTH.cfg.redirect_uri}")
    else:
        log("oauth: 未配置（缺 " + "、".join(OAUTH.cfg.missing()) + "）—— 登录接口会返回 503，"
            "此时只能在「关于 → 设置」里填 API token")
    threading.Thread(target=embedding_worker, daemon=True).start()
    threading.Thread(target=lane_poller, daemon=True).start()
    threading.Thread(target=svc_poller, daemon=True).start()
    _start_console_telemetry(health)   # 外部服务监控（face/邻居/Spark）   # 并发监控：后台轮询各通道引擎状态
    infer_store.init(CFG)                                       # 推理记录：元信息 + 内容留档（后台写盘/上传）
    global _GW_SERVER
    max_conns = int(CFG.get("max_connections") or 256)
    srv = RagHTTPServer((CFG["listen_host"], CFG["listen_port"]), Handler, log_fn=log, max_connections=max_conns)
    _GW_SERVER = srv
    if CFG.get("gateway_static_cache", True) and _STATIC_CACHE.enabled:
        n_warm = _STATIC_CACHE.prewarm()
        log(f"static_cache: prewarmed {n_warm} assets ({_STATIC_CACHE.stats()['bytes'] // 1024} KiB) from {_STATIC_CACHE.web_root}")
    # 客户端连接超时（防 keep-alive 线程/FD 泄漏）；配 0 或负数 = 关闭（回滚旋钮）
    tmo = float(CFG.get("client_timeout_s") or 0)
    Handler.timeout = tmo if tmo > 0 else None
    log(f"rag proxy on :{CFG['listen_port']} -> {CFG['upstream']} (rag_enabled={CFG.get('rag_enabled', True)}, "
        f"embed {CFG['embed_url']}, rerank {CFG['rerank_url']}, client_timeout={Handler.timeout})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
