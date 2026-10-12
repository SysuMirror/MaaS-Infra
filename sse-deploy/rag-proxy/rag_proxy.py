#!/usr/bin/env python3
"""Strata RAG 入口代理（P0）
================================================================================
放在 Strata 服务之前（客户端 → :8080 → 引擎回环 :8090），当对话超过模型窗口时，把"更早的历史"换成
"检索出来的片段"，让上下文始终落在原生 262144 以内；短对话原样透传（零改动）。

设计要点（对应 LONG-CONTEXT-RAG-PLAN.md §1）：
  * 零侵入：只改写 messages，其余请求/响应（含 SSE 流式、工具调用、图片）原样透传；
  * 增量嵌入：内容按哈希去重，后台异步嵌入（bge-m3，内网服务），请求路径永不等嵌入；
  * 检索：向量召回 top-K → bge-reranker-v2-m3 重排 → 分数 = 重排 + 时近衰减 + 结构权重
    → MMR 去冗余 → 按 score/token 贪心填满预算；
  * 组装：系统提示 + 检索块（更早历史）+ 最近逐字窗口 + 最新消息；**检索块在 TTL 内保持稳定**
    （前缀缓存友好），只在 TTL 到期 / 窗口将满（compaction）时重建；
  * 缓存：嵌入（内容哈希，永久）/ 重排（查询+候选哈希，TTL）/ 组装（会话级，TTL）——全部在内存；
  * 降级：嵌入/重排不可用时退化为"只保留最近窗口"，绝不因为 RAG 失败而让请求失败。

运行：  ~/Strata/.venv/bin/python ~/rag-proxy/rag_proxy.py [--config config.json]
测试：  ~/Strata/.venv/bin/python ~/rag-proxy/test_rag_proxy.py
运行记录/交接：见同目录 README.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------- config

DEFAULTS = {
    "listen_host": "0.0.0.0",
    "listen_port": 8081,
    "upstream": "http://127.0.0.1:8080",
    "api_key_file": "/home/cloud/logs/strata-api-key.txt",
    "embed_url": "http://10.42.0.233:8080/v1/embeddings",
    "embed_model": "bge-m3",
    "rerank_url": "http://10.42.0.71:8080/v1/rerank",
    # 窗口与预算（token）
    "max_context": 262144,
    "ctx_slack": 8,
    "gen_reserve_default": 8192,
    "gen_reserve_max": 32768,
    "recent_window_tokens": 65536,          # 最近逐字保留的窗口
    "memory_min_tokens": 4096,              # 低于此值不检索（没必要）
    # 分块
    "chunk_tokens": 768,
    "chunk_overlap_tokens": 128,
    "chars_per_token": 2.5,                 # 估算用（精确计数走 /v1/messages/count_tokens）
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
    "max_sessions": 64,
    "debug": False,
}


def load_config(path: str | None) -> dict:
    cfg = dict(DEFAULTS)
    if path and Path(path).exists():
        cfg.update(json.loads(Path(path).read_text(encoding="utf-8")))
    return cfg


CFG: dict = {}
API_KEY = ""
START_TS = time.time()

# ----------------------------------------------------------------------------- 统计与日志

COUNTERS = {
    "requests": 0, "passthrough": 0, "assembled": 0, "degraded": 0,
    "embeds_queued": 0, "embeds_done": 0, "embed_errors": 0,
    "rerank_calls": 0, "rerank_cache_hits": 0,
    "assembly_reused": 0, "assembly_rebuilt": 0,
    "upstream_errors": 0,
}


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def dbg(*a):
    if CFG.get("debug"):
        log(*a)


# ----------------------------------------------------------------------------- 工具

def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", "ignore")).hexdigest()


def est_tokens(text: str) -> int:
    return max(1, int(len(text) / CFG["chars_per_token"]))


def http_json(url: str, payload: dict | None, timeout: float, headers: dict | None = None):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST" if payload is not None else "GET")
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


_COUNT_CACHE: dict[str, int] = {}
_COUNT_LOCK = threading.Lock()


def count_tokens(messages: list) -> int | None:
    """精确计数（走本机 /v1/messages/count_tokens，不跑模型）；失败返回 None。"""
    key = sha1(json.dumps(messages, ensure_ascii=False))
    with _COUNT_LOCK:
        if key in _COUNT_CACHE:
            return _COUNT_CACHE[key]
    try:
        r = http_json(f"{CFG['upstream']}/v1/messages/count_tokens",
                      {"model": "strata", "messages": messages},
                      CFG["count_timeout_s"], {"x-api-key": API_KEY})
        n = int(r.get("input_tokens", 0))
    except Exception as e:
        dbg("count_tokens failed:", e)
        return None
    with _COUNT_LOCK:
        if len(_COUNT_CACHE) > 4096:
            _COUNT_CACHE.clear()
        _COUNT_CACHE[key] = n
    return n


# ----------------------------------------------------------------------------- 文本抽取与分块

def message_text(msg: dict) -> str:
    """从 OpenAI / Anthropic 两种消息形态里抽出纯文本（图片用占位符，工具块带标记）。"""
    c = msg.get("content")
    if isinstance(c, str):
        return c
    if not isinstance(c, list):
        return ""
    parts = []
    for b in c:
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "text" or t == "input_text":
            parts.append(b.get("text", ""))
        elif t in ("image_url", "image"):
            parts.append("[image]")
        elif t == "tool_use":
            parts.append(f"[tool_use {b.get('name','')}] {json.dumps(b.get('input', {}), ensure_ascii=False)}")
        elif t == "tool_result":
            inner = b.get("content")
            if isinstance(inner, list):
                inner = " ".join(x.get("text", "") for x in inner if isinstance(x, dict))
            parts.append(f"[tool_result] {inner if isinstance(inner, str) else ''}")
        elif t == "thinking":
            parts.append(b.get("thinking", ""))
    if isinstance(msg.get("tool_calls"), list):     # OpenAI 助手工具调用
        for tc in msg["tool_calls"]:
            parts.append(f"[tool_call {tc.get('function', {}).get('name', '')}] "
                         f"{tc.get('function', {}).get('arguments', '')}")
    return "\n".join(p for p in parts if p)


def split_long_text(text: str, target_tokens: int, overlap_tokens: int) -> list[str]:
    """按段落/句子切长文本，带重叠。"""
    target = max(200, int(target_tokens * CFG["chars_per_token"]))
    overlap = max(0, int(overlap_tokens * CFG["chars_per_token"]))
    if len(text) <= target:
        return [text]
    seps = re.split(r"(\n\s*\n|(?<=[。！？!?.])\s)", text)
    out, cur = [], ""
    for piece in seps:
        if not piece:
            continue
        if len(cur) + len(piece) > target and cur:
            out.append(cur)
            cur = cur[-overlap:] if overlap else ""
        cur += piece
    if cur:
        out.append(cur)
    # 兜底：还有超长的就硬切
    final = []
    for c in out:
        while len(c) > target * 1.5:
            final.append(c[:target])
            c = c[target - overlap:]
        final.append(c)
    return [c for c in final if c.strip()]


class Chunk:
    __slots__ = ("idx", "msg_idx", "role", "text", "hash", "tokens")

    def __init__(self, idx: int, msg_idx: int, role: str, text: str):
        self.idx, self.msg_idx, self.role, self.text = idx, msg_idx, role, text
        self.hash = sha1(f"{role}\x00{text}")
        self.tokens = est_tokens(text)


def chunk_messages(messages: list) -> list[Chunk]:
    chunks: list[Chunk] = []
    for i, m in enumerate(messages):
        text = message_text(m).strip()
        if not text:
            continue
        role = str(m.get("role", "?"))
        if est_tokens(text) <= CFG["chunk_tokens"]:
            chunks.append(Chunk(len(chunks), i, role, text))
        else:
            for piece in split_long_text(text, CFG["chunk_tokens"], CFG["chunk_overlap_tokens"]):
                chunks.append(Chunk(len(chunks), i, role, piece))
    return chunks


# ----------------------------------------------------------------------------- 嵌入（后台，增量，内容哈希缓存）

EMB_CACHE: dict[str, np.ndarray] = {}         # 内容哈希 -> 向量（“KV 形式”的预嵌入缓存）
EMB_DIM = 0
EMB_LOCK = threading.Lock()
EMB_QUEUE: "queue.Queue[str]" = queue.Queue()
EMB_SEEN: set[str] = set()                    # 已入队/已完成的哈希（防重复入队）


def embed_texts(texts: list[str]) -> list[np.ndarray] | None:
    try:
        r = http_json(CFG["embed_url"], {"input": texts, "model": CFG["embed_model"]},
                      CFG["embed_timeout_s"])
        data = sorted(r["data"], key=lambda d: d["index"])
        return [np.asarray(d["embedding"], dtype=np.float32) for d in data]
    except Exception as e:
        dbg("embed failed:", e)
        return None


def embedding_worker():
    global EMB_DIM
    backoff = 1.0
    while True:
        batch: list[tuple[str, str]] = []
        try:
            h = EMB_QUEUE.get(timeout=1.0)
            batch.append((h, EMB_TEXTS.get(h, "")))
            while len(batch) < CFG["embed_batch"]:
                try:
                    h2 = EMB_QUEUE.get_nowait()
                    batch.append((h2, EMB_TEXTS.get(h2, "")))
                except queue.Empty:
                    break
        except queue.Empty:
            continue
        texts = [t for _, t in batch]
        vecs = embed_texts(texts)
        if vecs is None:
            COUNTERS["embed_errors"] += 1
            time.sleep(min(backoff, 30.0))
            backoff = min(backoff * 2, 30.0)
            for h, _ in batch:                     # 放回去重试
                EMB_QUEUE.put(h)
            continue
        backoff = 1.0
        with EMB_LOCK:
            for (h, _), v in zip(batch, vecs):
                EMB_CACHE[h] = v
                EMB_DIM = len(v)
        COUNTERS["embeds_done"] += len(batch)
        for h, _ in batch:
            EMB_TEXTS.pop(h, None)


EMB_TEXTS: dict[str, str] = {}                 # 待嵌入的哈希 -> 文本


def enqueue_embed(chunks: list[Chunk]):
    global EMB_TEXTS
    with EMB_LOCK:
        for c in chunks:
            if c.hash in EMB_CACHE or c.hash in EMB_SEEN:
                continue
            EMB_SEEN.add(c.hash)
            EMB_TEXTS[c.hash] = c.text
            EMB_QUEUE.put(c.hash)
            COUNTERS["embeds_queued"] += 1


# ----------------------------------------------------------------------------- 重排

_RERANK_CACHE: dict[str, tuple[float, list[float]]] = {}
_RERANK_LOCK = threading.Lock()


def rerank(query: str, docs: list[str]) -> list[float] | None:
    key = sha1(query + "\x00" + "\x00".join(docs))
    with _RERANK_LOCK:
        hit = _RERANK_CACHE.get(key)
        if hit and time.time() - hit[0] < CFG["rerank_cache_ttl_s"]:
            COUNTERS["rerank_cache_hits"] += 1
            return hit[1]
    try:
        r = http_json(CFG["rerank_url"], {"query": query, "documents": docs}, CFG["rerank_timeout_s"])
        scores = [0.0] * len(docs)
        for item in r.get("results", []):
            i = int(item["index"])
            if 0 <= i < len(docs):
                scores[i] = float(item["relevance_score"])
    except Exception as e:
        dbg("rerank failed:", e)
        return None
    COUNTERS["rerank_calls"] += 1
    with _RERANK_LOCK:
        if len(_RERANK_CACHE) > 512:
            _RERANK_CACHE.clear()
        _RERANK_CACHE[key] = (time.time(), scores)
    return scores


# ----------------------------------------------------------------------------- 会话

class Session:
    def __init__(self, key: str):
        self.key = key
        self.created = self.updated = time.time()
        self.chunks: list[Chunk] = []
        self.hashes: set[str] = set()
        self.vectors: dict[str, np.ndarray] = {}
        self.stable_block: str | None = None       # 稳定的“检索块”（前缀缓存友好）
        self.stable_block_query = ""
        self.stable_block_at = 0.0
        self.assemblies = 0

    def ingest(self, messages: list) -> list[Chunk]:
        """把新出现的内容分块并排队嵌入；返回本次新增的块。"""
        fresh = []
        for c in chunk_messages(messages):
            if c.hash in self.hashes:
                continue
            self.hashes.add(c.hash)
            c.idx = len(self.chunks)
            self.chunks.append(c)
            fresh.append(c)
        if fresh:
            enqueue_embed(fresh)
        return fresh

    def refresh_vectors(self):
        with EMB_LOCK:
            for c in self.chunks:
                if c.hash not in self.vectors and c.hash in EMB_CACHE:
                    self.vectors[c.hash] = EMB_CACHE[c.hash]


SESSIONS: dict[str, Session] = {}
SESSIONS_LOCK = threading.Lock()


def get_session(key: str) -> Session:
    now = time.time()
    with SESSIONS_LOCK:
        if len(SESSIONS) >= CFG["max_sessions"] or (SESSIONS and not SESSIONS.get(key)):
            # 淘汰：TTL 过期 + 最久未用
            for k in [k for k, s in SESSIONS.items() if now - s.updated > CFG["session_ttl_s"]]:
                SESSIONS.pop(k, None)
            while len(SESSIONS) >= CFG["max_sessions"]:
                oldest = min(SESSIONS, key=lambda k: SESSIONS[k].updated)
                SESSIONS.pop(oldest, None)
        s = SESSIONS.get(key)
        if s is None:
            s = Session(key)
            SESSIONS[key] = s
        s.updated = now
        return s


def session_key(headers, body: dict) -> str:
    h = headers.get("X-Strata-Session") or headers.get("x-strata-session")
    if h:
        return "hdr:" + h.strip()[:128]
    msgs = body.get("messages") or []
    system = body.get("system") or ""
    if isinstance(system, list):
        system = " ".join(b.get("text", "") for b in system if isinstance(b, dict))
    first_user = ""
    for m in msgs:
        if m.get("role") == "user":
            first_user = message_text(m)
            break
    return "auto:" + sha1(str(system) + "\x00" + first_user)[:16]


# ----------------------------------------------------------------------------- 检索与组装

def cosine_matrix(sess: Session, query_vec: np.ndarray) -> list[tuple[Chunk, float]]:
    out = []
    qn = np.linalg.norm(query_vec) + 1e-9
    for c in sess.chunks:
        v = sess.vectors.get(c.hash)
        if v is None:
            continue
        out.append((c, float(np.dot(v, query_vec) / (np.linalg.norm(v) * qn + 1e-9))))
    return out


def query_text(messages: list) -> str:
    """查询 = 最后一条用户消息（找不到就退化为最后一条消息）。"""
    for m in reversed(messages):
        if m.get("role") == "user":
            return message_text(m)
    return message_text(messages[-1]) if messages else ""


def recent_window(messages: list, budget_tokens: int) -> tuple[list, int]:
    """从后往前收集逐字保留的消息（不动 system）。"""
    picked, total = [], 0
    for m in reversed(messages):
        if m.get("role") == "system":
            continue
        t = est_tokens(message_text(m)) + 8
        if picked and total + t > budget_tokens:
            break
        picked.append(m)
        total += t
    picked.reverse()
    return picked, total


def role_weight(role: str) -> float:
    return {"user": 1.0, "assistant": 0.8, "tool": 0.4, "system": 0.5}.get(role, 0.5)


def build_memory_block(sess: Session, messages: list, query: str, budget_tokens: int,
                       recent_msg_idx: set[int]) -> tuple[str, int, float]:
    """检索 + 重排 + MMR + 贪心填充，产出“更早历史”的检索块。"""
    t0 = time.time()
    sess.refresh_vectors()
    if not sess.vectors or EMB_DIM == 0:
        return "", 0, 0.0
    # 查询向量：lazy 入队（若没有就降级）
    qh = sha1("Q\x00" + query)
    with EMB_LOCK:
        qv = EMB_CACHE.get(qh)
    if qv is None:                              # 请求路径上等查询向量（有界），超时才降级
        EMB_TEXTS[qh] = query
        EMB_QUEUE.put(qh)
        deadline = time.time() + 5.0
        while qv is None and time.time() < deadline:
            time.sleep(0.1)
            with EMB_LOCK:
                qv = EMB_CACHE.get(qh)
        if qv is None:
            dbg("query embedding not ready - degrading")
            return "", 0, 0.0
    cands = [(c, s) for c, s in cosine_matrix(sess, qv) if c.msg_idx not in recent_msg_idx]
    if not cands:
        return "", 0, 0.0
    cands.sort(key=lambda x: -x[1])
    cands = cands[: CFG["retrieve_candidates"]]
    top = cands[: CFG["rerank_candidates"]]
    rr = rerank(query, [c.text for c, _ in top])
    if rr is None:
        rr = [0.0] * len(top)
    n = len(sess.chunks)
    scored = []
    for (c, cos), r in zip(top, rr):
        recency = float(np.exp(-(n - c.idx) / max(32.0, n * 0.5)))
        s = CFG["score_w_rerank"] * r + CFG["score_w_recency"] * recency + CFG["score_w_role"] * role_weight(c.role)
        scored.append((c, s, cos, r))
    scored.sort(key=lambda x: -x[1])
    # MMR：贪心选，λ*相关分 - (1-λ)*与已选的最高相似度（用 chunk 自己的向量，防同一话题刷屏）
    lam = float(CFG["mmr_lambda"])
    picked: list[tuple[Chunk, float, float, float]] = []
    used_tokens = 0
    while scored and len(picked) < 64:
        best, best_v = None, -1e9
        for cand in scored:
            c, s, cos, r = cand
            sim_max = 0.0
            for c2, *_ in picked:
                v1, v2 = sess.vectors.get(c.hash), sess.vectors.get(c2.hash)
                if v1 is None or v2 is None:
                    continue
                sim_max = max(sim_max, float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)))
            v = lam * s - (1 - lam) * sim_max
            if v > best_v:
                best, best_v = cand, v
        picked.append(best)
        scored.remove(best)
        used_tokens += est_tokens(best[0].text) + 24
        if used_tokens >= budget_tokens:
            break
    # 贪心填满预算
    chosen, used = [], 0
    for c, s, cos, r in sorted([p for p in picked], key=lambda x: -x[1]):
        t = est_tokens(c.text) + 24
        if used + t > budget_tokens:
            continue
        chosen.append(c)
        used += t
    chosen.sort(key=lambda c: c.idx)
    if not chosen:
        return "", 0, 0.0
    parts = ["[Earlier conversation excerpts retrieved for the current question]"]
    for c in chosen:
        parts.append(f"--- (turn {c.msg_idx}, {c.role}) ---\n{c.text}")
    return "\n\n".join(parts), used, time.time() - t0


def assemble(sess: Session, body: dict, messages: list, total_tokens: int) -> tuple[dict, dict]:
    """超窗时的 RAG 组装。返回 (新的请求体, 组装信息)。"""
    gen_reserve = body.get("max_tokens") or CFG["gen_reserve_default"]
    gen_reserve = min(int(gen_reserve), CFG["gen_reserve_max"])
    budget = CFG["max_context"] - CFG["ctx_slack"] - gen_reserve

    # 1) 最近逐字窗口
    recent, recent_tokens = recent_window(messages, CFG["recent_window_tokens"])
    recent_msg_idx = {i for i, m in enumerate(messages) if m in recent}

    # 2) 固定头部（system + tools 原文）
    system = body.get("system")
    head_tokens = est_tokens(str(system or "")) + est_tokens(json.dumps(body.get("tools") or [], ensure_ascii=False))
    memory_budget = max(0, budget - head_tokens - recent_tokens - CFG["memory_min_tokens"])

    q = query_text(messages)
    info = {"budget": budget, "recent_tokens": recent_tokens, "memory_budget": memory_budget,
            "memory_tokens": 0, "retrieve_ms": 0.0, "reused_block": False}

    # 3) 检索块：TTL 内且未压缩就复用（前缀缓存友好）
    fresh = (sess.stable_block and sess.stable_block_at
             and time.time() - sess.stable_block_at < CFG["assembly_ttl_s"])
    need_compact = memory_budget <= 0   # 最近窗口已吃满预算：必须重建（compaction）
    if fresh and not need_compact and est_tokens(sess.stable_block) <= memory_budget:
        block, bt = sess.stable_block, est_tokens(sess.stable_block)
        info["reused_block"] = True
        COUNTERS["assembly_reused"] += 1
    else:
        block, bt, ms = build_memory_block(sess, messages, q, memory_budget, recent_msg_idx)
        info["retrieve_ms"] = ms
        if block:
            sess.stable_block, sess.stable_block_query, sess.stable_block_at = block, q, time.time()
        COUNTERS["assembly_rebuilt"] += 1
    info["memory_tokens"] = bt
    sess.assemblies += 1

    # 4) 组装 messages：system + 检索块 + 最近窗口
    def build(blk: str) -> list:
        ms = []
        if blk:
            ms.append({"role": "user", "content": blk})
            ms.append({"role": "assistant", "content": "(noted - using those earlier excerpts as reference)"})
        return ms + list(recent)

    new_messages = build(block)
    # 精确复核（估算可能有偏差）：超了就把检索块逐步砍掉，仍超就丢整个块（退化到最近窗口）
    for _ in range(3):
        exact = count_tokens(new_messages)
        if exact is None or exact <= budget:
            break
        if block:
            block = block[: int(len(block) * 0.7)]
            info["shrunk"] = True
            new_messages = build(block)
        else:
            break
    else:
        block = ""
        new_messages = build("")
        info["shrunk"] = True
    new_body = dict(body)
    new_body["messages"] = new_messages
    return new_body, info


# ----------------------------------------------------------------------------- HTTP 服务

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "strata-rag-proxy/0.1"

    def log_message(self, fmt, *args):        # 静音默认访问日志（自己记有用的）
        dbg("http:", fmt % args)

    # ---- helpers
    def _read_body(self) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def _send_json(self, code: int, obj: dict):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _proxy(self, method: str, path: str, body: bytes | None, extra_headers: dict | None = None,
               stream_back: bool = True, new_body: bytes | None = None):
        """转发到上游并（默认）原样流回响应。"""
        url = CFG["upstream"] + path
        req = urllib.request.Request(url, data=new_body if new_body is not None else body, method=method)
        for k, v in self.headers.items():
            if k.lower() in ("host", "content-length", "connection", "x-strata-session"):
                continue
            req.add_header(k, v)
        # 鉴权严格透传：不替客户端补 key（8080 是外部唯一入口，补 key 等于绕过引擎鉴权）。
        # 代理自身的内部调用（count_tokens 等）在各自函数里显式带 key，不走这里。
        if new_body is not None:
            req.add_header("Content-Length", str(len(new_body)))
        for k, v in (extra_headers or {}).items():
            req.add_header(k, v)
        try:
            t_fwd = time.perf_counter()
            with urllib.request.urlopen(req, timeout=600) as r:
                self.send_response(r.status)
                for k, v in r.headers.items():
                    if k.lower() in ("transfer-encoding", "connection", "content-length"):
                        continue
                    self.send_header(k, v)
                self.send_header("Connection", "close")
                self.end_headers()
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
                        first = False
                    self.wfile.write(chunk)
                    self.wfile.flush()
        except urllib.error.HTTPError as e:
            payload = e.read()
            self.send_response(e.code)
            self.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)
        except Exception as e:
            COUNTERS["upstream_errors"] += 1
            log("upstream error:", repr(e))
            self._send_json(502, {"error": {"message": f"rag proxy: upstream failed: {e!r}"}})

    # ---- routes
    def do_GET(self):
        if self.path.split("?")[0] in ("/health", "/rag/health", "/rag/status"):
            self._send_json(200, health())
            return
        self._proxy("GET", self.path, None)

    def do_POST(self):
        path = self.path.split("?")[0]
        body = self._read_body()
        if path in ("/v1/chat/completions", "/v1/messages"):
            try:
                self._rag_request(path, body)
            except Exception as e:                 # RAG 自身出错 -> 原样透传（绝不让请求失败）
                log("rag path failed, passing through:", repr(e))
                COUNTERS["degraded"] += 1
                self._proxy("POST", self.path, body)
            return
        self._proxy("POST", self.path, body)

    # ---- the RAG path
    def _rag_request(self, path: str, body: bytes):
        COUNTERS["requests"] += 1
        self._t0 = time.perf_counter()          # debug timing: request -> upstream forward
        try:
            req = json.loads(body.decode("utf-8"))
        except Exception:
            self._proxy("POST", self.path, body)
            return
        messages = req.get("messages") or []
        if not messages:
            self._proxy("POST", self.path, body)
            return
        sess = get_session(session_key(self.headers, req))
        t_parse = time.perf_counter()
        gen_reserve = min(int(req.get("max_tokens") or CFG["gen_reserve_default"]), CFG["gen_reserve_max"])
        budget = CFG["max_context"] - CFG["ctx_slack"] - gen_reserve
        sess.ingest(messages)                      # 无论走哪条路都先把新内容排进嵌入队列

        # 快速通道（关键性能路径）：保守估算（1.5 字符/token，宁可高估）的两倍仍远低于预算时，纯透传——
        # 连精确计数都不调。原因是 count_tokens 对引擎而言是"另一次请求"：引擎默认不驻留已停车的对话，
        # 一次计数会把本会话的前缀状态挤出去，随后同会话生成从"复用前缀"退化为"整段重读"
        # （实测 TTFT 0.1s→0.4s+，长提示更甚）。只有接近窗口、需要组装时才值得付这个代价。
        est = sum(max(1, int(len(message_text(m)) / 1.5)) for m in messages)
        if est * 2 < budget:
            COUNTERS["passthrough"] += 1
            self._proxy("POST", self.path, body)
            return

        t_count0 = time.perf_counter()
        exact = count_tokens(messages)
        dbg(f"timing: parse+session {(t_parse - self._t0) * 1000:.0f}ms, count "
            f"{(time.perf_counter() - t_count0) * 1000:.0f}ms (est {est})")
        total = exact if exact is not None else est

        if total <= budget:
            COUNTERS["passthrough"] += 1
            self._proxy("POST", self.path, body)
            return

        new_req, info = assemble(sess, req, messages, total)
        COUNTERS["assembled"] += 1
        log(f"assembled: {total} tok -> {info['recent_tokens'] + info['memory_tokens']} tok "
            f"(recent {info['recent_tokens']}, memory {info['memory_tokens']}, "
            f"block {'reused' if info['reused_block'] else 'built'} in {info['retrieve_ms']:.0f}ms)")
        new_body = json.dumps(new_req, ensure_ascii=False).encode("utf-8")
        self._proxy("POST", self.path, body, new_body=new_body)


def health() -> dict:
    with SESSIONS_LOCK:
        sess_info = [{"key": s.key[:24], "chunks": len(s.chunks), "vectors": len(s.vectors),
                      "assemblies": s.assemblies, "age_s": int(time.time() - s.created)} for s in SESSIONS.values()]
    up = "ok"
    try:
        r = http_json(f"{CFG['upstream']}/health", None, 5)
        up = r.get("status", "?")
    except Exception as e:
        up = f"down: {e!r}"
    with EMB_LOCK:
        emb = len(EMB_CACHE)
    return {"status": "ok", "uptime_s": int(time.time() - START_TS), "upstream": up,
            "sessions": sess_info, "embed_cache": emb, "embed_dim": EMB_DIM,
            "embed_queue": EMB_QUEUE.qsize(), "counters": dict(COUNTERS),
            "config": {k: CFG[k] for k in ("max_context", "recent_window_tokens", "chunk_tokens",
                                           "assembly_ttl_s", "score_w_rerank")}}


def main():
    global CFG, API_KEY
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    a = ap.parse_args()
    CFG = load_config(a.config)
    API_KEY = Path(CFG["api_key_file"]).read_text().strip()
    threading.Thread(target=embedding_worker, daemon=True).start()
    srv = ThreadingHTTPServer((CFG["listen_host"], CFG["listen_port"]), Handler)
    log(f"rag proxy on :{CFG['listen_port']} -> {CFG['upstream']} (embed {CFG['embed_url']}, "
        f"rerank {CFG['rerank_url']})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
