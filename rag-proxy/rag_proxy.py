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
    "assembly_reused": 0, "assembly_rebuilt": 0, "block_rebuilds": 0,
    "upstream_errors": 0, "overfit_retries": 0, "overfit_failures": 0,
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


def upstreams() -> list[str]:
    """配置里的上游列表：`"upstreams": [...]` 用于"每卡一个引擎实例"的布局；没给就单个 `upstream`。"""
    us = CFG.get("upstreams") or [CFG["upstream"]]
    return [str(u).rstrip("/") for u in us]


def pick_upstream(key: str) -> str:
    """按会话键**粘性**选实例：同一会话永远落同一个引擎（前缀缓存/停车快照都在那台，换实例=整段重读）。"""
    us = upstreams()
    if len(us) == 1:
        return us[0]
    return us[int(sha1(key), 16) % len(us)]


def route_upstream(model: str | None, key: str) -> str:
    """双通道路由：模型 ID 优先（`strata-a`=快道 8091、`strata-b`=普道 8092），未登记的模型走默认
    （普道），没配默认才退回会话粘性。中转处按模型 ID 限流，网关只认 ID 不做并发限制。"""
    routes = CFG.get("model_routes") or {}
    m = (model or "").strip()
    if m in routes:
        return str(routes[m]).rstrip("/")
    d = CFG.get("default_upstream")
    if d:
        return str(d).rstrip("/")
    return pick_upstream(key)


_CJK_RE = re.compile(r"[　-〿぀-ヿ㐀-䶿一-鿿豈-﫿＀-￯]")
_DIGIT_RE = re.compile(r"[0-9]")
_IMAGE_TYPES = ("image", "image_url")


def text_tokens_upper(text: str) -> int:
    """一段文本的 token **上界**估算（对真引擎 count_tokens 标定过，见 README §5f）。

    旧公式 len/1.5 不是上界：数字串实测 1.00 tok/char、单字重复的 CJK 也是 1.00，都被低估 1.5 倍；
    反过来英文散文实测 0.19，旧公式又高估 3.5 倍。按字符分类取上界，才敢拿它决定"要不要问引擎"。"""
    if not text:
        return 0
    n_cjk = len(_CJK_RE.findall(text))
    n_dig = len(_DIGIT_RE.findall(text))
    n_other = len(text) - n_cjk - n_dig
    return 1 + int(n_cjk * CFG["tok_per_char_cjk"] + n_dig * CFG["tok_per_char_digit"]
                   + n_other * CFG["tok_per_char_other"])


def count_image_blocks(messages: list) -> int:
    """消息里图片块的数量。引擎 prepare() 把一张图展开成 ~230–800 个 token，
    而 /v1/messages/count_tokens 只数 1 个 pad —— 这块差额（实测 6 张 1024x768 = +4602）
    以前谁都没算，是"网关以为装得下、引擎 400"的一条真实通路。"""
    n = 0
    for m in messages or []:
        c = m.get("content")
        if isinstance(c, list):
            for b in c:
                if isinstance(b, dict) and b.get("type") in _IMAGE_TYPES:
                    n += 1
        elif isinstance(c, dict) and c.get("type") in _IMAGE_TYPES:
            n += 1
    return n


def image_allowance(messages: list) -> int:
    return count_image_blocks(messages) * CFG["image_tokens"]


def est_prompt_tokens(messages: list, extra_text: str = "", imgs: int | None = None) -> int:
    """提示词 token 的上界估算（不叫引擎）：分类字符上界 + 每消息模板开销 + 图片展开。"""
    n_img = image_allowance(messages) if imgs is None else imgs * CFG["image_tokens"]
    t = sum(text_tokens_upper(message_text(m)) + CFG["msg_overhead_tokens"] for m in messages or [])
    return t + text_tokens_upper(extra_text) + n_img


def count_margin(prompt_tokens: int) -> int:
    """计数与引擎最终渲染之间的残差：Anthropic/OpenAI 模板不同、缓存里的旧计数、图片展开的近似。"""
    return CFG["clamp_margin_tokens"] + prompt_tokens // CFG["clamp_margin_div"]


def clamp_max_tokens(req: dict, prompt_tokens: int) -> tuple[dict, bool]:
    """保证 提示词 + max_tokens + 边界 + 计数残差 ≤ 窗口：客户端要的输出超过剩余空间时压到余量。

    引擎对超窗请求**直接 400、从不截断**，所以这里是"自动压缩"的最后一道闸。prompt_tokens 是本次
    要发出去的提示词 token 数（精确计数或组装后的估算）。返回 (可能改过 max_tokens 的 req, 是否压过)。

    2026-10-08：余量里必须再减 count_margin()。生产实测网关按"精确计数 219021"放行了
    max_tokens 32000，引擎自己数到 231775 → 400（差 5.8%）。"""
    window, slack = CFG["max_context"], CFG["ctx_slack"]
    client_max = int(req.get("max_tokens") or req.get("max_completion_tokens") or 0)
    if client_max <= 0:                       # 没写 max_tokens：用默认值，不算超
        return req, False
    room = max(1, window - slack - prompt_tokens - count_margin(prompt_tokens))
    if client_max <= room:
        return req, False
    req = dict(req)
    req["max_tokens"] = room
    req.pop("max_completion_tokens", None)    # 只留一个口径，别让另一个字段绕过闸门
    return req, True


def thinking_guard(req: dict) -> tuple[dict, bool]:
    """客户端没表达过思考偏好时，给"答复"留一份预算：把思考上限压到 `max_tokens - 预留`。

    引擎默认一直思考到答复，思考一路吃到 `max_tokens` 就是"想完了却没有答案"——引擎自己的诊断原文
    （`serve/server.py` 的 #530）：`the reply reached max tokens while still thinking, so it has no
    answer`。实测 2026-10-08：`strata-a` 173 次、`strata-b` 81 次；受害最重的是 `max_tokens` 小
    的客户端（`strata-a` 上 2112 一档占 149 次、`strata-b` 上 512 一档占 49 次）。

    引擎支持**按请求**给 `reasoning_budget_tokens`（#123）：到达预算时它把思考按模型自己的方式收尾
    （`REASONING_WRAP_UP`：一句"想够了，给答案" + `</think>`）然后接着生成——**已经读进去的前缀不重读**，
    所以代价只是"思考短一点"，不是"再来一遍 prefill"。

    只管"没说话"的请求：客户端一旦自己给了 `thinking` / `output_config` / `reasoning_effort` /
    `reasoning_budget_tokens`，一律不碰（那是它的选择，改它就是越权）。上限本身留不出答复空间的
    （预算 < 64）也不补——补了没有余量收尾，结果一样。返回 (req 或改过的新 dict, 是否改过)。"""
    if not CFG.get("thinking_budget_guard", True) or not isinstance(req, dict):
        return req, False
    for k in ("thinking", "output_config", "reasoning_effort", "reasoning_budget_tokens"):
        if req.get(k) is not None:
            return req, False
    mt = int(req.get("max_tokens") or req.get("max_completion_tokens") or 0)
    if mt <= 0:                                 # 客户端没给输出上限：引擎按自己的默认走，不动它
        return req, False
    reserve = min(int(CFG.get("answer_reserve_tokens", 4096)),
                  max(64, mt // int(CFG.get("answer_reserve_div", 3))))
    budget = mt - reserve
    if budget < 64:
        return req, False
    out = dict(req)
    out["reasoning_budget_tokens"] = budget
    return out, True


def refit_thinking_budget(req: dict) -> dict:
    """`max_tokens` 被压小之后，网关补的那个思考预算可能反而**比它、甚至比它大**（那等于没有预算：
    思考照样能吃到上限）。按同一套规则重算一次——只能重算**网关自己补的**，客户端自带的绝不碰。
    这条正好落在窗口守卫的高压区：23 万 token 的提示词会让 `max_tokens` 从 32000 被压到 ~26k，
    不重算的话思考仍可能吃掉全部额度。"""
    tb = int(req.get("reasoning_budget_tokens") or 0)
    mt = int(req.get("max_tokens") or req.get("max_completion_tokens") or 0)
    if not tb or not mt or tb < mt:
        return req
    reserve = min(int(CFG.get("answer_reserve_tokens", 4096)),
                  max(64, mt // int(CFG.get("answer_reserve_div", 3))))
    room = mt - reserve
    out = dict(req)
    if room >= 64:
        out["reasoning_budget_tokens"] = room
    else:
        out.pop("reasoning_budget_tokens", None)
    return out


_OVERFIT_RE = re.compile(r"at most (\d+) here")


def overfit_room(payload: bytes) -> int | None:
    """引擎的超窗 400 里直接写了"这里最多还能给多少 max_tokens"（#545）。照这个数压一次，
    比网关再猜一遍计数准——它是引擎自己数到的真实 prompt 长度。"""
    try:
        msg = json.loads(payload.decode("utf-8", "replace")).get("error", {}).get("message", "")
    except Exception:
        msg = payload.decode("utf-8", "replace")
    if "exceeds the context" not in msg:
        return None
    m = _OVERFIT_RE.search(msg)
    return int(m.group(1)) if m else None


def patch_max_tokens(raw: bytes, room: int) -> bytes | None:
    """把请求体里的 max_tokens 压到 room。当前值已经 ≤ room 时返回 None（说明不是输出长度的问题）。"""
    try:
        req = json.loads(raw.decode("utf-8"))
    except Exception:
        return None
    if not isinstance(req, dict):
        return None
    room = max(1, room)
    cur = int(req.get("max_tokens") or req.get("max_completion_tokens") or 0)
    if 0 < cur <= room:
        return None
    req["max_tokens"] = room
    req.pop("max_completion_tokens", None)
    return json.dumps(req, ensure_ascii=False).encode("utf-8")


def log_ctx(req: dict, prompt_tokens: int, mode: str, extra: dict | None = None,
            was_total: int | None = None, clamped: bool = False):
    """每请求一行窗口算术：窗口 = 提示词 + 输出预留 + 安全边界，一眼看出有没有临窗/压缩。"""
    window, slack = CFG["max_context"], CFG["ctx_slack"]
    client_max = int(req.get("max_tokens") or req.get("max_completion_tokens") or 0)
    room = window - slack - prompt_tokens - count_margin(prompt_tokens)
    note = ""
    if clamped:
        note = f" | ⚠ max_tokens 超余量已压到 {req.get('max_tokens')}"
    elif client_max and client_max > room:
        note = f" | ⚠ 客户端 max_tokens {client_max} > 余量 {room}（未压缩，应已被压缩）"
    src = f"（原始 {was_total} tok）" if was_total and was_total != prompt_tokens else ""
    tail = ""
    if extra:
        tail = (f" 最近窗口 {extra.get('recent_tokens')} + 检索块 {extra.get('memory_tokens')}"
                + ("·块复用" if extra.get("reused_block") else ""))
    tb = int(req.get("reasoning_budget_tokens") or 0)      # 网关补的或客户端自带的思考预算，都写出来
    if tb:
        tail += f" 思考预算 {tb}"
    log(f"ctx[{mode}]: 窗口 {window} = 提示词 {prompt_tokens}{src} + max_tokens {req.get('max_tokens') or client_max or CFG['gen_reserve_default']}"
        f" + 边界 {slack} + 计数残差 {count_margin(prompt_tokens)} | 余量 {room}{note}{tail}")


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


def count_tokens(messages: list, extra: dict | None = None, up: str | None = None) -> int | None:
    """精确计数（走本机 /v1/messages/count_tokens，不跑模型）；失败返回 None。

    `extra` 必须带上**同请求里影响渲染的字段**（`tools`、Anthropic 的 `system`）。漏掉它们会严重
    低估提示词——Claude Code 这类客户端的工具定义就有上万 token，曾导致"网关以为装得下、引擎 400 拒绝"。"""
    body = {"model": "strata", "messages": messages}
    for k in ("system", "tools"):
        if extra and extra.get(k):
            body[k] = extra[k]
    key = sha1(json.dumps(body, ensure_ascii=False, sort_keys=True))
    with _COUNT_LOCK:
        if key in _COUNT_CACHE:
            return _COUNT_CACHE[key]
    try:
        r = http_json(f"{up or CFG['upstream']}/v1/messages/count_tokens", body,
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


# ---- 结构解析：先把 messages 解析成"回合"，再谈分块 ------------------------------------
#
# 为什么不能按长度切：agent 会话的最小语义单位是一条**回合**——用户输入 → agent 工具调用 →
# 工具返回 → agent 回答。按 768 token 硬切会把工具返回和产生它的工具调用劈成两块、把回合从中间
# 截断，检索带回的就是没有出处的碎片（1M 精度报告 §2.6 "张冠李戴"的根因之一：句式雷同的碎片
# 无法判断属于哪一轮，模型就把更近的相似事实搬过来）。所以顺序是：
#   解析回合 → 回合内按结构合并成块（块不跨回合）→ 只有单条消息本身超预算才按自然边界再切。

def classify(msg: dict) -> tuple[str, str]:
    """把一条消息归入对话结构，返回 (kind, 工具名)。kind ∈ system/user/assistant/tool_call/tool_result。

    注意 Anthropic 形态把工具返回放在 **user 消息**里（content 里是 tool_result 块）：这种消息是
    "工具返回"，不是新的用户输入，不能在这里开新回合——否则每个工具返回都会被当成一轮新问题。"""
    role = str(msg.get("role", "?"))
    c = msg.get("content")
    blocks = c if isinstance(c, list) else []
    names: list[str] = []
    has_tool_use = has_tool_result = False
    for b in blocks:
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "tool_use":
            has_tool_use = True
            names.append(str(b.get("name", "")))
        elif t == "tool_result":
            has_tool_result = True
    if role in ("system", "developer"):
        return "system", ""
    if role in ("tool", "function"):
        return "tool_result", ""
    if role == "assistant":
        if isinstance(msg.get("tool_calls"), list):
            names += [str((tc.get("function") or {}).get("name", "")) for tc in msg["tool_calls"]
                      if isinstance(tc, dict)]
        if msg.get("tool_calls") or has_tool_use:
            return "tool_call", ",".join(n for n in names if n)
        return "assistant", ""
    if role == "user":
        return ("tool_result", "") if has_tool_result else ("user", "")
    return role, ""


class Unit:
    """一个结构单元 = 一条消息（用户输入 / agent 回复 / 工具调用 / 工具返回）。"""
    __slots__ = ("msg_idx", "turn", "kind", "role", "name", "text", "trimmed")

    def __init__(self, msg_idx: int, turn: int, kind: str, role: str, name: str,
                 text: str, trimmed: bool = False):
        self.msg_idx, self.turn, self.kind, self.role = msg_idx, turn, kind, role
        self.name, self.text, self.trimmed = name, text, trimmed


class Turn:
    """一条回合：一个用户输入 + 它引发的所有 agent 步骤（工具调用/工具返回/回答）。"""
    __slots__ = ("idx", "units", "msg_from", "msg_to")

    def __init__(self, idx: int, units: list[Unit], msg_from: int, msg_to: int):
        self.idx, self.units, self.msg_from, self.msg_to = idx, units, msg_from, msg_to

    def label(self) -> str:
        """给模型看的结构说明，例如 `user → assistant(tool_call: vault_get) → tool_result → assistant`。"""
        steps: list[str] = []
        for u in self.units:
            if u.kind == "tool_call":
                steps.append(f"assistant(tool_call: {u.name})" if u.name else "assistant(tool_call)")
            elif u.kind == "tool_result":
                steps.append("tool_result")
            else:
                steps.append(u.kind)
        out: list[str] = []
        for s in steps:                       # 压缩连续同类（一次回合里多次工具往返）
            if not out or out[-1] != s:
                out.append(s)
        return " → ".join(out)


def parse_turns(messages: list) -> list[Turn]:
    """把 messages 解析成回合；system 消息单独出去（不进检索、逐字保留在组装头部）。"""
    turns: list[Turn] = []
    cur: Turn | None = None
    for i, m in enumerate(messages):
        kind, name = classify(m)
        if kind == "system":
            continue
        text = message_text(m).strip()
        if not text:
            continue
        if kind == "user" or cur is None:            # 真正的用户输入才开新回合
            cur = Turn(len(turns), [], i, i)
            turns.append(cur)
        cur.units.append(Unit(i, cur.idx, kind, str(m.get("role", "?")), name, text))
        cur.msg_to = i
    return [t for t in turns if t.units]


# ---- 自然边界切分（只在单条消息本身超预算时用）----------------------------------------

def _pack(pieces: list[str], target: int, overlap: int) -> list[str]:
    """把**边界片段**装箱成 ≤target 字符的块。重叠只带整片段（整行/整句），不像旧版那样
    从字符位置回退 128 字符——那会把一行日志、一个 JSON 从中间劈开。"""
    out: list[str] = []
    cur, cur_pieces = "", []
    for p in pieces:
        if not p:
            continue
        if cur and len(cur) + len(p) > target:
            out.append(cur)
            carry, acc = [], 0
            for q in reversed(cur_pieces):
                if acc + len(q) > overlap:
                    break
                carry.insert(0, q)
                acc += len(q)
            cur, cur_pieces = "".join(carry), carry
        cur += p
        cur_pieces.append(p)
    if cur.strip():
        out.append(cur)
    return out


def split_unit(text: str, target_tokens: int, overlap_tokens: int) -> list[str]:
    """按自然边界切一条长内容，优先级：**行**（日志/代码/表格类工具输出）→ 段落 → 句子 → 硬切。

    旧版是"768 token 字符窗口 + 128 字符重叠"，实测把 `…retry=2\\nline 27…` 切成下一块的
    `y stage 1 reported…`。这里块边界一定落在行/段/句上；只有单行或单句本身就超预算才硬切。"""
    target = max(400, int(target_tokens * CFG["chars_per_token"]))
    overlap = max(0, int(overlap_tokens * CFG["chars_per_token"]))
    if len(text) <= target:
        return [text]
    lines = text.split("\n")
    if len(lines) >= 8 and max(len(l) for l in lines) <= target * 0.6:
        parts = _pack([l + "\n" for l in lines], target, overlap)          # 行结构：整行装箱，绝不切行
    else:
        pieces: list[str] = []
        for p in re.split(r"(\n\s*\n)", text):                             # 段落级
            if not p:
                continue
            if len(p) > target:                                            # 段落本身超长 → 句子级
                pieces.extend(re.split(r"(?<=[。！？!?.])\s", p))
            else:
                pieces.append(p)
        parts = _pack(pieces, target, overlap)
    final: list[str] = []
    for c in parts:
        while len(c) > target * 1.5:                                       # 兜底：单行/单句超预算
            final.append(c[:target])
            c = c[max(1, target - overlap):]
        final.append(c)
    return [c for c in final if c.strip()]


def trim_at_line_tail(text: str, keep_chars: int) -> str:
    """保留尾部，并把切口往前挪到行首（最近窗口里的巨型消息也别从行中间开始）。"""
    if len(text) <= keep_chars:
        return text
    cut = len(text) - max(1, keep_chars)
    nl = text.find("\n", cut)
    if 0 <= nl < cut + 4096:
        cut = nl + 1
    return text[cut:]


class Chunk:
    """检索块：一个回合内相邻结构单元的合并，或一条超长消息按自然边界切出的一段。"""
    __slots__ = ("idx", "turn", "turn_label", "msg_idx", "msg_from", "msg_to", "role", "kind",
                 "text", "hash", "tokens", "part", "n_parts")

    def __init__(self, idx: int, turn: int, turn_label: str, msg_from: int, msg_to: int,
                 role: str, kind: str, text: str, part: int = 0, n_parts: int = 1):
        self.idx, self.turn, self.turn_label = idx, turn, turn_label
        self.msg_from, self.msg_to, self.msg_idx = msg_from, msg_to, msg_from
        self.role, self.kind, self.text = role, kind, text
        self.part, self.n_parts = part, n_parts
        # 嵌入键 = 角色 + 文本内容（不含位置）：同一内容再发一次、或在别的会话里再出现一次，
        # 哈希不变 → 直接复用已有向量。块边界只由**本条消息自己的结构**决定，不受邻居长度影响，
        # 所以逐轮追加历史时旧块哈希恒定（旧版重叠是"回退 128 字符"，邻居一变边界就漂）。
        self.hash = sha1(f"{role}\x00{text}")
        self.tokens = est_tokens(text)


def chunk_turn(turn: Turn) -> list[Chunk]:
    """把一个回合切成块：**一个结构单元 = 一块**（一条用户输入、一次工具调用、一次工具返回、
    一段回答各成一块），块绝不跨回合；只有单条消息本身超预算才按自然边界再切成 part/n_parts。

    为什么不在块里合并相邻单元（实测过，见 test_chunking.py §7 与 README §5e）：合并会让**进行中的
    回合**每来一条消息就把最后一块重新切一遍——40 轮真实 agent 会话逐条到达要白做 100 次嵌入、
    留下 100 个陈旧块（陈旧块还留在检索索引里当候选，等于自己给自己加噪声）。逐单元成块是唯一的
    **零重嵌**策略：一条消息一旦到达就不再变，它的块边界与哈希从此恒定，向量直接复用。
    回合的连贯性不靠"合并进同一块"来保证，而由 render_block 的回合标签 + expand_context 的
    结构补全在组装时还原——切分负责稳定，渲染负责语序。"""
    out: list[Chunk] = []
    target = CFG["chunk_tokens"]
    label = turn.label()
    for u in turn.units:
        if est_tokens(u.text) > target:                 # 单条超预算：按 行→段→句 再切
            pieces = split_unit(u.text, target, CFG["chunk_overlap_tokens"])
            for k, p in enumerate(pieces):
                out.append(Chunk(len(out), turn.idx, label, u.msg_idx, u.msg_idx,
                                 u.role, u.kind, p, k, len(pieces)))
            continue
        out.append(Chunk(len(out), turn.idx, label, u.msg_idx, u.msg_idx, u.role, u.kind, u.text))
    return out


def chunk_messages(messages: list) -> list[Chunk]:
    if not CFG.get("structure_chunking", True):
        return chunk_messages_legacy(messages)
    chunks: list[Chunk] = []
    for t in parse_turns(messages):
        for c in chunk_turn(t):
            c.idx = len(chunks)
            chunks.append(c)
    return chunks


def chunk_messages_legacy(messages: list) -> list[Chunk]:
    """旧的分块方式（按长度硬切），保留用于 A/B 对照与 `structure_chunking: false` 回退。"""
    chunks: list[Chunk] = []
    for i, m in enumerate(messages):
        text = message_text(m).strip()
        if not text:
            continue
        role = str(m.get("role", "?"))
        if est_tokens(text) <= CFG["chunk_tokens"]:
            c = Chunk(len(chunks), -1, "", i, i, role, role, text)
            chunks.append(c)
        else:
            pieces = split_unit(text, CFG["chunk_tokens"], CFG["chunk_overlap_tokens"])
            for k, p in enumerate(pieces):
                chunks.append(Chunk(len(chunks), -1, "", i, i, role, role, p, k, len(pieces)))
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
        batch = [(h, t) for h, t in batch if t]    # 文本已被并发请求取走的条目直接跳过，绝不拿空串去嵌入
        if not batch:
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
        # 会话级串行锁（2026-10-08）：一个会话键上的请求排队执行。历史守卫（比历史）、分块入库、
        # 计数前缀缓存、组装块复用这几步共享同一份会话状态，**都不允许两个请求同时在飞**：
        # 两个内容分叉、却都"与旧历史对得上"的并发请求会各自入库，随后互相检索到对方的内容——
        # 那是唯一一条"串上下文"的路（见技术文档 §5.3 的 R1/R2/R4）。用一个会话本来就是顺序的，
        # 排队不改变正常行为；锁在转发前释放，不占上游的长尾。
        self.lock = threading.RLock()
        self.created = self.updated = time.time()
        self.chunks: list[Chunk] = []
        self.hashes: set[str] = set()
        self.vectors: dict[str, np.ndarray] = {}
        self.stable_block: str | None = None       # 稳定的“检索块”（前缀缓存友好）
        self.stable_chunks: list[Chunk] = []       # 同一批块（优先级序）：复核超预算时按整块砍
        self.stable_block_query = ""
        self.stable_block_at = 0.0
        self.assemblies = 0
        # 精确计数的前缀复用：客户端逐轮追加时，上一次请求的 messages 是新请求的前缀，
        # 只需精算新增那几轮（超长会话下整段计数是秒级开销）
        self.count_hashes: list[str] = []
        self.count_total = 0
        self.hist_hashes: list[str] = []   # 最近一次请求的消息哈希序列（会话完整性守卫用）

    def reset(self):
        """同一会话键下的历史对不上（模板提示词撞 key 等）：清空检索状态，两段对话绝不互相污染。"""
        self.chunks, self.hashes, self.vectors = [], set(), {}
        self.stable_block, self.stable_block_query, self.stable_block_at = None, "", 0.0
        self.stable_chunks = []
        self.count_hashes, self.count_total = [], 0
        self.hist_hashes = []
        self.created = time.time()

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
    """查询 = 最后一条用户消息（找不到就退化为最后一条消息）。

    巨型消息（用户一次性粘贴超长文档）**不能整条当查询**：嵌入模型只吃 8192 token，
    整条送等于拿开头一截噪声做检索（还会把嵌入队列打爆→检索块为空）。超预算时取
    **头+尾**：头里常有"请阅读以下文档"之类的指令，尾里是真正的问题。"""
    for m in reversed(messages):
        if m.get("role") == "user":
            return bound_query(message_text(m))
    return bound_query(message_text(messages[-1])) if messages else ""


def bound_query(text: str) -> str:
    limit = int(CFG.get("query_max_tokens", 2048))
    if est_tokens(text) <= limit:
        return text
    keep = int(limit * CFG["chars_per_token"])
    return text[: keep // 4] + "\n...\n" + text[-(keep * 3 // 4):]   # 头 1/4 + 尾 3/4：问题通常在末尾


def recent_window(messages: list, turns: list[Turn], budget_tokens: int) -> tuple[list, set[int], set[int], int]:
    """从后往前按**整回合**收集逐字保留的消息，返回 (消息, 保留的回合号, 保留的消息序号, token 数)。

    回合对齐是关键：旧版按单条消息从后往前装，窗口可能停在回合中间——模型看到一个孤零零的工具
    返回，不知道它由哪个工具调用产生、回答的是哪个问题（语序失真的另一半来源）。这里窗口边界永远
    落在回合边界上：要么整回合在窗口里，要么整回合交给检索。

    最后一个回合本身就超预算时（一次性灌入的巨型回合）：先从头部**整单元整单元地**丢，只剩一条
    还装不下时才在那条消息内部按行截尾；被剪掉的部分仍在会话分块里，可由检索块按相关性召回
    （否则组装完全失效：检索拿不到候选，请求原样超窗被引擎 400 拒绝）。"""
    def cost_of(units: list[Unit]) -> int:
        return sum(est_tokens(u.text) + 8 for u in units)

    picked: list[Unit] = []
    turns_kept: set[int] = set()
    msgs_kept: set[int] = set()
    total = 0
    for t in reversed(turns):
        units = t.units
        cost = cost_of(units)
        if picked and total + cost > budget_tokens:
            break                                   # 窗口边界落在回合边界上
        if cost > budget_tokens:                    # 单回合就超预算（只可能是最后那条回合）
            units = list(t.units)
            # **先保住回合骨架**：按从小到大装箱，短单元（用户问题、工具调用、回答）整条留下，
            # 装不下的超长单元按行截尾、分剩余预算。旧版是从头部整条丢——结果常常把用户问题丢了、
            # 只留一坨巨型工具输出，模型完全不知道那坨输出是回答哪个问题的（语序失真）。
            room = budget_tokens
            keep: set[int] = set()
            for k in sorted(range(len(units)), key=lambda k: est_tokens(units[k].text)):
                c = est_tokens(units[k].text) + 8
                if c <= room:
                    room -= c
                    keep.add(k)
            for k in sorted(range(len(units)), key=lambda k: est_tokens(units[k].text)):
                if k in keep or room <= 512:
                    continue
                u = units[k]
                txt = trim_at_line_tail(u.text, max(1024, int(room * CFG["chars_per_token"])))
                if est_tokens(txt) + 8 <= room:
                    units[k] = Unit(u.msg_idx, u.turn, u.kind, u.role, u.name, txt, trimmed=True)
                    room -= est_tokens(txt) + 8
                    keep.add(k)
            if not keep:                            # 极端：连一条都装不下，保底留最后一条的尾巴
                u = units[-1]
                txt = trim_at_line_tail(u.text, max(512, int(budget_tokens * CFG["chars_per_token"])))
                units = [Unit(u.msg_idx, u.turn, u.kind, u.role, u.name, txt, trimmed=True)]
            else:
                units = [u for k, u in enumerate(units) if k in keep]
        turns_kept.add(t.idx)
        picked.extend(units)
        total += cost_of(units)
    picked.reverse()
    msgs_kept = {u.msg_idx for u in picked}
    out = [dict(messages[u.msg_idx], content=u.text) if u.trimmed else messages[u.msg_idx]
           for u in picked]
    return out, turns_kept, msgs_kept, total


def role_weight(role: str) -> float:
    return {"user": 1.0, "assistant": 0.8, "tool": 0.4, "system": 0.5}.get(role, 0.5)



def render_block(chosen: list[Chunk]) -> str:
    """按**原始先后顺序**渲染检索块，每换一条回合打一行结构标签。

    块顺序 = 回合顺序（不是分数顺序），模型读到的仍是事情发生的次序；结构标签
    （`user → assistant(tool_call: vault_get) → tool_result`）让每个片段带上出处——这正是
    §2.6 "张冠李戴"的对症处理：片段可归属，模型就不容易把相似事实从别的回合搬过来。"""
    if not chosen:
        return ""
    parts = ["[Earlier conversation excerpts retrieved for the current question]"]
    last_turn = None
    for c in sorted(chosen, key=lambda x: (x.turn, x.idx, x.part)):
        if c.turn != last_turn:
            parts.append(f"--- turn {c.turn} · {c.turn_label} ---" if c.turn_label
                         else f"--- turn {c.turn} ---")
            last_turn = c.turn
        tag = f" part {c.part + 1}/{c.n_parts}" if c.n_parts > 1 else ""
        parts.append(f"[{c.role}{tag}]\n{c.text}")
    return "\n\n".join(parts)


def expand_context(chosen: list[Chunk], sess: Session, budget_tokens: int, used: int) -> list[Chunk]:
    """结构补全：选中的块若属于某条回合，把它**同一消息的其余分段**、**紧邻的分段**、以及
    **回合锚点**（回合首块，通常是那条用户问题）在预算内带上——否则模型看到的仍是无头无尾的碎片
    （工具返回没有产生它的工具调用，回答没有它回答的问题）。"""
    ratio = float(CFG.get("context_expand_ratio", 0.25))
    expand_budget = min(int(budget_tokens * ratio), budget_tokens - used)
    if expand_budget <= 0:
        return []
    by_turn: dict[int, list[Chunk]] = {}
    for c in sess.chunks:
        by_turn.setdefault(c.turn, []).append(c)
    have = {c.idx for c in chosen}
    added: list[Chunk] = []
    spent = 0
    for c in list(chosen):
        siblings = by_turn.get(c.turn) or []
        if len(siblings) < 2:
            continue
        # 首选**整条回合补齐**：一条 agent 回合通常只有一两千 token，补齐它等于把"这段对话"完整
        # 带回（工具返回带上产生它的工具调用、回答带上它回答的那个问题），次序原样。
        whole = [s for s in siblings if s.idx not in have]
        cost = sum(est_tokens(s.text) + 24 for s in whole)
        if cost and spent + cost <= expand_budget:
            chosen.extend(whole)
            have.update(s.idx for s in whole)
            added.extend(whole)
            spent += cost
            continue
        # 预算不够整条补齐：退而补**同消息的其余分段**、**紧邻分段**、**回合锚点**（回合首块，
        # 通常是那条用户问题）——至少让每个片段有出处。
        anchor = siblings[0]
        for s in siblings:
            if s.idx in have:
                continue
            same_msg = s.msg_idx == c.msg_idx
            near = abs(s.idx - c.idx) <= 1
            is_anchor = s is anchor
            if not (same_msg or near or is_anchor):
                continue
            t = est_tokens(s.text) + 24
            if spent + t > expand_budget:
                continue
            chosen.append(s)
            have.add(s.idx)
            added.append(s)
            spent += t
    return added


def build_memory_block(sess: Session, messages: list, query: str, budget_tokens: int,
                       recent_turns: set[int], recent_msg_idx: set[int]) -> tuple[str, int, float, list[Chunk]]:
    """检索 + 重排 + MMR + 结构补全 + 贪心填充，产出“更早历史”的检索块。
    返回 (块文本, token 数, 耗时, 按优先级排序的块列表)——最后这项让"预算不够时砍块"
    砍的是**最低优先级的整块**，而不是像旧版那样把块文本按 0.7 比例从中间截一刀。"""
    t0 = time.time()
    sess.refresh_vectors()
    if EMB_DIM == 0:
        return "", 0, 0.0, []
    # 查询向量先入队：和本会话的块嵌入一起排队，等待期间它先算完
    qh = sha1("Q\x00" + query)
    # 入队必须在 EMB_LOCK 内、并与 EMB_SEEN 去重（2026-10-08）：两个并发同查询请求原本会各入队一次，
    # 第二次出队时 EMB_TEXTS 里的文本已被前一次 pop 掉 → 拿空串去嵌入，并把结果覆盖进 EMB_CACHE[qh]，
    # 之后这个查询向量就一直是错的（检索质量下降）。见技术文档 §5.3 的 R3。
    with EMB_LOCK:
        qv = EMB_CACHE.get(qh)
        if qv is None and qh not in EMB_SEEN:
            EMB_SEEN.add(qh)
            EMB_TEXTS[qh] = query
            EMB_QUEUE.put(qh)
    # 预处理等待：会话的块可能刚入队（一次性灌入整段历史），向量没算完检索就是空的。
    # 等到本会话的块**全部**嵌入完成（有界 `embed_wait_s`）——TTFT 付一次预处理代价，
    # 好过静默退化成"完全没有检索块"。嵌入服务异常（长时间没有进度）时提前放弃，行为同旧版。
    wait_s = float(CFG.get("embed_wait_s", 120))
    waited0 = time.time()
    last_missing, last_progress = None, time.time()
    while sess.chunks:
        sess.refresh_vectors()
        missing = sum(1 for c in sess.chunks if c.hash not in sess.vectors)
        with EMB_LOCK:
            qv = qv if qv is not None else EMB_CACHE.get(qh)
        if missing == 0 and qv is not None:
            break
        if missing != last_missing:
            last_missing, last_progress = missing, time.time()
        if time.time() - waited0 >= wait_s or time.time() - last_progress >= 15.0:
            break
        time.sleep(0.2)
    dt = time.time() - waited0
    if dt >= 2.0:
        log(f"embed wait: {len(sess.chunks) - (last_missing or 0)}/{len(sess.chunks)} blocks in {dt:.1f}s")
    if not sess.vectors:
        return "", 0, 0.0, []
    if qv is None:                              # 极端情况：块好了查询还没好（有界等待）
        deadline = time.time() + 10.0
        while qv is None and time.time() < deadline:
            time.sleep(0.1)
            with EMB_LOCK:
                qv = EMB_CACHE.get(qh)
        if qv is None:
            dbg("query embedding not ready - degrading")
            return "", 0, 0.0, []
    # 排除"已经在最近窗口里逐字保留"的内容：按**回合**排除（旧版按消息排除，回合被窗口从中间
    # 劈开时会把同一回合的另外半截又检索一遍——重复内容既费预算又诱导模型答两遍）。
    # 旧分块（structure_chunking=false）的块没有回合号（turn=-1），退回按消息序号排除。
    if CFG.get("structure_chunking", True):
        cands = [(c, s) for c, s in cosine_matrix(sess, qv) if c.turn not in recent_turns]
    else:                                   # 旧分块没有回合号，退回按消息序号排除
        cands = [(c, s) for c, s in cosine_matrix(sess, qv) if c.msg_idx not in recent_msg_idx]
    if not cands:
        return "", 0, 0.0, []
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
    while scored and len(picked) < 512:   # 块上限：252K 窗口可容 ~460 块（768 tok/块），64 块只用到预算的 1/4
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
    # 贪心填满预算（chosen 保持**优先级顺序**，渲染时才按原始次序排——砍块要砍优先级最低的）
    chosen, used = [], 0
    for c, s, cos, r in sorted([p for p in picked], key=lambda x: -x[1]):
        t = est_tokens(c.text) + 24
        if used + t > budget_tokens:
            continue
        chosen.append(c)
        used += t
    if not chosen:
        return "", 0, 0.0, []
    added = expand_context(chosen, sess, budget_tokens, used)
    used += sum(est_tokens(c.text) + 24 for c in added)
    if added:
        dbg(f"context expand: +{len(added)} sibling/anchor blocks ({used} tok)")
    return render_block(chosen), used, time.time() - t0, chosen


def assemble(sess: Session, body: dict, messages: list, total_tokens: int, up: str | None = None) -> tuple[dict, dict]:
    """超窗时的 RAG 组装。返回 (新的请求体, 组装信息)。"""
    gen_reserve = body.get("max_tokens") or CFG["gen_reserve_default"]
    gen_reserve = min(int(gen_reserve), CFG["gen_reserve_max"])
    budget = CFG["max_context"] - CFG["ctx_slack"] - gen_reserve

    # 1) 解析对话结构（回合）→ 最近逐字窗口（回合对齐）
    turns = parse_turns(messages)
    recent, recent_turns, recent_msg_idx, recent_tokens = recent_window(
        messages, turns, CFG["recent_window_tokens"])

    # 2) 固定头部：**系统提示词逐字保留，绝不进检索、绝不丢**——两种形态都要顾到：
    #    Anthropic 形态在 body["system"]，OpenAI 形态是 messages 里 role=system 的消息（旧版会把
    #    后者直接丢掉：recent_window 跳过 system，而组装只补 body["system"]）。
    system_msgs = [m for m in messages if classify(m)[0] == "system"]
    system = body.get("system")
    head_tokens = (est_tokens(str(system or ""))
                   + sum(est_tokens(message_text(m)) + 8 for m in system_msgs)
                   + est_tokens(json.dumps(body.get("tools") or [], ensure_ascii=False)))
    memory_budget = max(0, budget - head_tokens - recent_tokens - CFG["memory_min_tokens"])

    q = query_text(messages)
    info = {"budget": budget, "recent_tokens": recent_tokens, "memory_budget": memory_budget,
            "memory_tokens": 0, "retrieve_ms": 0.0, "reused_block": False,
            "turns_total": len(turns), "turns_recent": len(recent_turns)}

    # 3) 检索块：TTL 内且未压缩就复用（前缀缓存友好）
    fresh = (sess.stable_block and sess.stable_block_at
             and time.time() - sess.stable_block_at < CFG["assembly_ttl_s"])
    need_compact = memory_budget <= 0   # 最近窗口已吃满预算：必须重建（compaction）
    # 覆盖度判据：TTL 判定只看时间与窗口，**不看块对当前问题还有没有用**——提问阶段于是拿到灌入
    # 阶段为别的查询建好的旧块（实测同一份语料 TTL=3h 时召回从 6/6 掉到 0/6）。
    # 判据用**重排器**问一句："这个块里有没有真能回答当前问题的内容？"分数最高那块都答不上 → 重建。
    # 为什么不用嵌入余弦：句式相同的事实块它分不开（实测 0.70 vs 0.48，块里塞满填充后差距更小，
    # 于是"全历史更好 vs 块内最好"几乎永远不超阈值——实测 23 次组装只触发 1 次重建，召回 2/6）；
    # 重排器是交叉编码器，同一组文档实测 0.80 vs 0.0004。
    # 代价：每次超窗请求多一次重排调用（块内优先级最高的 ≤128 块、每块截 600 字符），
    # 换来的是"同话题追问照旧复用（前缀缓存不动），只有真漏了才付重建的钱"。
    chosen: list[Chunk] = list(sess.stable_chunks)
    if fresh and not need_compact and CFG.get("block_drift_rebuild") and chosen:
        docs = [c.text[: int(CFG.get("block_check_chars", 600))]
                for c in chosen[: int(CFG.get("block_check_docs", 128))]]
        sc = rerank(q, docs) if docs else None
        if sc:
            best = max(sc)
            info["block_cov"] = round(best, 3)
            if best < float(CFG.get("block_relevance_min", 0.30)):
                fresh = False
                COUNTERS["block_rebuilds"] += 1
                dbg(f"block rebuild: best relevance in block = {best:.4f}")
    if fresh and not need_compact and est_tokens(sess.stable_block) <= memory_budget:
        block, bt = sess.stable_block, est_tokens(sess.stable_block)
        chosen = list(sess.stable_chunks)
        info["reused_block"] = True
        COUNTERS["assembly_reused"] += 1
    else:
        block, bt, ms, chosen = build_memory_block(sess, messages, q, memory_budget,
                                                   recent_turns, recent_msg_idx)
        info["retrieve_ms"] = ms
        if block:
            sess.stable_block, sess.stable_block_query, sess.stable_block_at = block, q, time.time()
            sess.stable_chunks = list(chosen)
        COUNTERS["assembly_rebuilt"] += 1
    info["memory_tokens"] = bt
    info["memory_blocks"] = len(chosen)
    sess.assemblies += 1

    # 4) 组装 messages：系统提示词 + 检索块 + 最近窗口（顺序即语义顺序）
    def build(blk: str) -> list:
        ms = list(system_msgs)                      # ① 系统提示词永远在最前
        if blk:
            ms.append({"role": "user", "content": blk})
            ms.append({"role": "assistant", "content": "(noted - using those earlier excerpts as reference)"})
        return ms + list(recent)

    new_messages = build(block)
    # 精确复核（估算可能有偏差）：超了就砍检索块——**按优先级砍整块**（chosen 是优先级序，砍尾部），
    # 不再像旧版那样把块文本按 0.7 比例从中间截一刀（那会把一个块、一行日志截断在半截上）。
    # 计数超时/不可用时退化为**上界估算**（见 est_prompt_tokens 的标定），宁可多砍也不让请求超窗被引擎
    # 400 拒（引擎从不截断超窗请求）。计数必须带上 tools/system（它们也进提示词）与图片展开。
    extra = {"system": body.get("system"), "tools": body.get("tools")}
    extra_text = str(body.get("system") or "") + json.dumps(body.get("tools") or [], ensure_ascii=False)

    def fit_count(msgs: list) -> tuple[int, bool]:
        """-> (这条组装结果进引擎会占多少 token, 数字是否来自引擎计数)。"""
        n = count_tokens(msgs, extra, up)
        if n is None:
            return est_prompt_tokens(msgs, extra_text), False
        return n + image_allowance(msgs), True

    for _ in range(4):
        exact, _ = fit_count(new_messages)
        if exact + count_margin(exact) <= budget:
            break
        if chosen:
            keep_n = max(1, int(len(chosen) * 0.7))
            dropped = len(chosen) - keep_n
            chosen = chosen[:keep_n]
            block = render_block(chosen)
            bt = sum(c.tokens + 24 for c in chosen)
            info["shrunk"] = f"-{dropped} blocks"
            new_messages = build(block)
        else:
            break
    else:
        block, bt, chosen = "", 0, []
        new_messages = build("")
        info["shrunk"] = "block dropped"
    # 5) 最后一道保险：丢块之后仍超预算（估算偏差 / 计数不可用 / 图片展开）时继续砍，**必须收敛到装得下**：
    #    先把最长的非 system 消息从头部砍（砍掉的头部内容仍在会话分块里，检索还能带回），
    #    没有可砍的大消息了就丢最近窗口里最旧的整条消息。引擎对超窗请求直接 400、从不截断，
    #    所以这里绝不能"砍不动就作罢"——那正是把 400 交回客户端的那条路。
    head_n = len(system_msgs) + (2 if block else 0)
    for _ in range(64):
        n, _ = fit_count(new_messages)
        if n + count_margin(n) <= budget:
            break
        i = max(range(len(new_messages)), key=lambda k: len(message_text(new_messages[k]))
                if new_messages[k].get("role") != "system" else -1, default=-1)
        if i >= 0 and len(message_text(new_messages[i])) >= 4096:
            keep = max(2048, int(len(message_text(new_messages[i])) * 0.6))
            new_messages = list(new_messages)
            new_messages[i] = dict(new_messages[i], content=trim_at_line_tail(message_text(new_messages[i]), keep))
            info["shrunk"] = True
            continue
        dropped = None
        for k in range(head_n, len(new_messages)):          # 丢最近窗口里最旧的一条
            if new_messages[k].get("role") != "system":
                dropped = k
                break
        if dropped is None:
            dbg("assemble: 砍无可砍仍超预算，交给窗口守卫压 max_tokens")
            break
        new_messages = new_messages[:dropped] + new_messages[dropped + 1:]
        info["shrunk"] = True
        info["recent_dropped"] = info.get("recent_dropped", 0) + 1
    info["memory_tokens"] = bt
    info["memory_blocks"] = len(chosen)
    # 组装结果按**引擎口径**落账：精确计数 + 图片展开；计数不可用时用**上界**估算。
    # 拿不准的数字一律往大算——它直接决定 clamp_max_tokens 给客户端留多少 max_tokens，
    # 往小算就会放行一个引擎必然 400 的请求（生产实测：网关记 219,021、引擎数到 231,775 → 400）。
    final, final_exact = fit_count(new_messages)
    info["final_tokens"] = final
    info["final_exact"] = final_exact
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
               stream_back: bool = True, new_body: bytes | None = None, up: str | None = None,
               fitted: bool = False):
        """转发到上游并（默认）原样流回响应。多实例时 up 指定落哪一台（会话粘性）。"""
        url = (up or CFG["upstream"]) + path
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
                    if k.lower() == "content-type" and "charset" not in v.lower() and (
                            v.lower().startswith("text/") or v.lower().startswith("application/json")):
                        v = v + "; charset=utf-8"     # 缺 charset 时客户端可能按 Latin-1 解码 → 中文乱码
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
            # 窗口守卫的最后一道网：网关的计数与引擎自己数到的 prompt 长度之间总有残差（图片展开、
            # 缓存里的旧计数、Anthropic/OpenAI 模板差）。残差把请求放到窗口外时，引擎报的 400 里
            # 已经写了"这里最多还能给多少 max_tokens"——照它压一次重发，客户端就不该看见这个 400。
            if e.code == 400 and not fitted and CFG.get("retry_on_overfit"):
                room = overfit_room(payload)
                sent = new_body if new_body is not None else body
                if room is not None and sent:
                    patched = patch_max_tokens(sent, room)
                    if patched is not None:
                        COUNTERS["overfit_retries"] += 1
                        log(f"引擎 400 超窗：按引擎报的余量 {room} 压 max_tokens 后重试一次")
                        return self._proxy(method, path, body, extra_headers, stream_back, patched, up, True)
            if fitted:
                COUNTERS["overfit_failures"] += 1
                log("引擎重试后仍报超窗：提示词本身就超出窗口，压 max_tokens 救不了")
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
        req2, clamped = clamp_max_tokens(req, est)
        if not clamped:
            return None
        log_ctx(req2, est, "透传(降级·上界估算)", clamped=True)
        return json.dumps(req2, ensure_ascii=False).encode("utf-8")

    # ---- routes
    def do_GET(self):
        if self.path.split("?")[0] in ("/health", "/rag/health", "/rag/status"):
            self._send_json(200, health())
            return
        if self.path.split("?")[0] == "/v1/models":
            routes = CFG.get("model_routes") or {}
            now = int(time.time())
            self._send_json(200, {"object": "list", "data": [
                {"id": m, "object": "model", "created": now,
                 "owned_by": "strata", "lane": "fast" if str(u).endswith(":8091") else "normal"}
                for m, u in routes.items()]})
            return
        self._proxy("GET", self.path, None, up=pick_upstream(self.headers.get("X-Strata-Session") or self.path))

    def do_POST(self):
        path = self.path.split("?")[0]
        body = self._read_body()
        if path in ("/v1/chat/completions", "/v1/messages"):
            try:
                self._rag_request(path, body)
            except Exception as e:                 # RAG 自身出错 -> 透传，但**不是原样**：先按上界估算压 max_tokens
                log("rag path failed, passing through:", repr(e))
                COUNTERS["degraded"] += 1
                # 降级不等于放弃窗口守卫：原样转发一个必然超窗的请求，就是把 400 交回客户端。
                self._proxy("POST", self.path, body, new_body=self._guard_body(body),
                            up=getattr(self, "_up", None))
            return
        self._proxy("POST", self.path, body,
                    up=pick_upstream(self.headers.get("X-Strata-Session") or self.path))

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
        up = route_upstream(req.get("model"), sess.key)   # 模型 ID 定通道；没登记的模型走默认通道
        self._up = up
        t_parse = time.perf_counter()
        # 思考预算守卫：客户端没表达过思考偏好时，给"答复"留一份预算（见 thinking_guard 的说明）
        req, tj_injected = thinking_guard(req)
        gen_reserve = min(int(req.get("max_tokens") or CFG["gen_reserve_default"]), CFG["gen_reserve_max"])
        budget = CFG["max_context"] - CFG["ctx_slack"] - gen_reserve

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
                log_ctx(req, est, "透传(快通道·上界估算)")
                # 只有真的注入了思考预算才重编码；否则一个字节都不动（保住"短请求原样透传"）
                if tj_injected:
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
                    req2, clamped = clamp_max_tokens(req, total)
                    if clamped and tj_injected:      # max_tokens 被压小 → 补的思考预算也要跟着压
                        req2 = refit_thinking_budget(req2)
                    log_ctx(req2, total, "透传(精确计数)", clamped=clamped)
                    if clamped or tj_injected:
                        send_body = json.dumps(req2, ensure_ascii=False).encode("utf-8")
                else:
                    new_req, info = assemble(sess, req, messages, total, up)
                    assembled_tokens = info.get("final_tokens") or (info["recent_tokens"] + info["memory_tokens"])
                    new_req, clamped = clamp_max_tokens(new_req, assembled_tokens)
                    if clamped and tj_injected:      # 同上：组装路径也会压 max_tokens
                        new_req = refit_thinking_budget(new_req)
                    COUNTERS["assembled"] += 1
                    log_ctx(new_req, assembled_tokens,
                            "组装" + ("" if info.get("final_exact") else "(计数不可用·上界估算)"),
                            extra=info, was_total=total, clamped=clamped)
                    log(f"assembled: {total} tok -> {info['recent_tokens'] + info['memory_tokens']} tok "
                        f"(recent {info['recent_tokens']}, memory {info['memory_tokens']}, "
                        f"block {'reused' if info['reused_block'] else 'built'} in {info['retrieve_ms']:.0f}ms)")
                    send_body = json.dumps(new_req, ensure_ascii=False).encode("utf-8")

        self._proxy("POST", self.path, body, new_body=send_body, up=up)


def health() -> dict:
    with SESSIONS_LOCK:
        sess_info = [{"key": s.key[:24], "chunks": len(s.chunks), "vectors": len(s.vectors),
                      "assemblies": s.assemblies, "age_s": int(time.time() - s.created)} for s in SESSIONS.values()]
    ups = {}
    for u in upstreams():
        try:
            r = http_json(f"{u}/health", None, 5)
            ups[u] = r.get("status", "?")
        except Exception as e:
            ups[u] = f"down: {e!r}"
    up = "ok" if all(v == "ok" for v in ups.values()) else ("部分不可用" if any(v == "ok" for v in ups.values()) else "down")
    with EMB_LOCK:
        emb = len(EMB_CACHE)
    return {"status": "ok", "uptime_s": int(time.time() - START_TS), "upstream": up, "upstreams": ups,
            "model_routes": CFG.get("model_routes") or {},
            "sessions": sess_info, "embed_cache": emb, "embed_dim": EMB_DIM,
            "embed_queue": EMB_QUEUE.qsize(), "counters": dict(COUNTERS),
            "config": {k: CFG[k] for k in ("max_context", "recent_window_tokens", "chunk_tokens",
                                           "assembly_ttl_s", "score_w_rerank",
                                           "structure_chunking", "context_expand_ratio",
                                           "block_drift_rebuild", "block_relevance_min",
                                           "image_tokens", "clamp_margin_tokens", "retry_on_overfit")}}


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
