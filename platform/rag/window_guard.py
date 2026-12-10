"""Context window guard, token upper-bound estimation, thinking budget guard, and overfit helpers.

Extracted from rag-proxy/rag_proxy.py so the gateway stays thin while preserving
100% behavioral parity and unit-testability.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import urllib.request
from typing import Callable


_CJK_RE = re.compile(r"[　-〿぀-ヿ㐀-䶿一-鿿豈-﫿＀-￯]")
_DIGIT_RE = re.compile(r"[0-9]")
_IMAGE_TYPES = ("image", "image_url")
_OVERFIT_RE = re.compile(r"at most (\d+) here")
_PROMPT_TOK_RE = re.compile(r"prompt \((\d+) tokens\)")
_CTX_WIN_RE = re.compile(r"the context \((\d+)\)")


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", "ignore")).hexdigest()


def est_tokens(text: str, cfg: dict) -> int:
    return max(1, int(len(text) / cfg["chars_per_token"]))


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
            parts.append(f"[tool_use {b.get('name', '')}] {json.dumps(b.get('input', {}), ensure_ascii=False)}")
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


def text_tokens_upper(text: str, cfg: dict) -> int:
    """一段文本的 token **上界**估算（对真引擎 count_tokens 标定过，见 README §5f）。"""
    if not text:
        return 0
    n_cjk = len(_CJK_RE.findall(text))
    n_dig = len(_DIGIT_RE.findall(text))
    n_other = len(text) - n_cjk - n_dig
    return 1 + int(
        n_cjk * cfg["tok_per_char_cjk"]
        + n_dig * cfg["tok_per_char_digit"]
        + n_other * cfg["tok_per_char_other"]
    )


def count_image_blocks(messages: list) -> int:
    """消息里图片块的数量。"""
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


def image_allowance(messages: list, cfg: dict) -> int:
    return count_image_blocks(messages) * cfg["image_tokens"]


def est_prompt_tokens(messages: list, cfg: dict, extra_text: str = "", imgs: int | None = None) -> int:
    """提示词 token 的上界估算（不叫引擎）：分类字符上界 + 每消息模板开销 + 图片展开。"""
    n_img = image_allowance(messages, cfg) if imgs is None else imgs * cfg["image_tokens"]
    t = sum(text_tokens_upper(message_text(m), cfg) + cfg["msg_overhead_tokens"] for m in messages or [])
    return t + text_tokens_upper(extra_text, cfg) + n_img


def count_margin(prompt_tokens: int, cfg: dict) -> int:
    """计数与引擎最终渲染之间的残差。"""
    return cfg["clamp_margin_tokens"] + prompt_tokens // cfg["clamp_margin_div"]


def lane_window(up: str | None, cfg: dict, lane_cache: dict, lane_lock) -> int:
    """这条道自己的上下文窗口：引擎 /health 的静态 max_context 优先，其次 /v1/status，最后退回 CFG。"""
    with lane_lock:
        c = lane_cache.get(up or "") or {}
    w = (c.get("health") or {}).get("max_context") or (c.get("status") or {}).get("context", {}).get("max_positions")
    try:
        w = int(w)
    except (TypeError, ValueError):
        w = 0
    return w if w > 0 else int(cfg["max_context"])


def clamp_max_tokens(req: dict, prompt_tokens: int, cfg: dict, window: int | None = None) -> tuple[dict, bool]:
    """保证 提示词 + max_tokens + 边界 + 计数残差 ≤ 窗口：客户端要的输出超过剩余空间时压到余量。"""
    window, slack = int(window or cfg["max_context"]), cfg["ctx_slack"]
    client_max = int(req.get("max_tokens") or req.get("max_completion_tokens") or 0)
    if client_max <= 0:
        return req, False
    room = max(1, window - slack - prompt_tokens - count_margin(prompt_tokens, cfg))
    if client_max <= room:
        return req, False
    req = dict(req)
    req["max_tokens"] = room
    req.pop("max_completion_tokens", None)
    return req, True


def thinking_guard(req: dict, cfg: dict) -> tuple[dict, bool]:
    """客户端没表达过显式思考上限时，给答复留一份预算：把思考上限压到 min(max_tokens - 预留, cap)。"""
    if not cfg.get("thinking_budget_guard", True) or not isinstance(req, dict):
        return req, False
    if req.get("reasoning_budget_tokens") is not None:
        return req, False
    cap = int(cfg.get("thinking_budget_max", 16384))
    mt = int(req.get("max_tokens") or req.get("max_completion_tokens") or 0)
    if mt > 0:
        reserve = min(
            int(cfg.get("answer_reserve_tokens", 4096)),
            max(64, mt // int(cfg.get("answer_reserve_div", 3))),
        )
        budget = min(mt - reserve, cap)
    else:
        budget = cap
    if budget < 64:
        return req, False
    out = dict(req)
    out["reasoning_budget_tokens"] = budget
    return out, True


def qwen_thinking_sampling(req: dict) -> dict:
    """Qwen official thinking-mode sampling: temp 0.6 / top_p 0.95 / top_k 20 when thinking is on."""
    if not isinstance(req, dict):
        return req
    kw = req.get("chat_template_kwargs") or {}
    if kw.get("enable_thinking") is False:
        return req
    if str(req.get("reasoning_effort") or "").strip().lower() == "none":
        return req
    out = dict(req)
    if out.get("temperature") is None:
        out["temperature"] = 0.6
    if out.get("top_p") is None:
        out["top_p"] = 0.95
    if out.get("top_k") is None:
        out["top_k"] = 20
    return out


def refit_thinking_budget(req: dict, cfg: dict) -> dict:
    """max_tokens 被压小之后，按同一套规则重算网关补的思考预算。"""
    tb = int(req.get("reasoning_budget_tokens") or 0)
    mt = int(req.get("max_tokens") or req.get("max_completion_tokens") or 0)
    if not tb or not mt or tb < mt:
        return req
    reserve = min(
        int(cfg.get("answer_reserve_tokens", 4096)),
        max(64, mt // int(cfg.get("answer_reserve_div", 3))),
    )
    room = mt - reserve
    out = dict(req)
    if room >= 64:
        out["reasoning_budget_tokens"] = room
    else:
        out.pop("reasoning_budget_tokens", None)
    return out


def overfit_room(payload: bytes) -> int | None:
    """引擎的超窗 400 里直接写了"这里最多还能给多少 max_tokens"（#545）。"""
    try:
        msg = json.loads(payload.decode("utf-8", "replace")).get("error", {}).get("message", "")
    except Exception:
        msg = payload.decode("utf-8", "replace")
    if "exceeds the context" not in msg:
        return None
    m = _OVERFIT_RE.search(msg)
    return int(m.group(1)) if m else None


def patch_max_tokens(raw: bytes, room: int) -> bytes | None:
    """把请求体里的 max_tokens 压到 room。当前值已经 ≤ room 时返回 None。"""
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


def overfit_info(payload: bytes) -> dict | None:
    """从引擎/serve 的超窗 400 里解析出结构化数字（实测 prompt、窗口、最多可给的输出）。"""
    try:
        msg = json.loads(payload.decode("utf-8", "replace")).get("error", {}).get("message", "")
    except Exception:
        msg = payload.decode("utf-8", "replace")
    if "exceeds the context" not in msg and "leaves no room" not in msg:
        return None
    info: dict = {}
    m = _PROMPT_TOK_RE.search(msg)
    info["prompt"] = int(m.group(1)) if m else None
    m = _CTX_WIN_RE.search(msg)
    info["window"] = int(m.group(1)) if m else None
    m = _OVERFIT_RE.search(msg)
    info["room"] = int(m.group(1)) if m else None
    return info


def overfit_error(info: dict, cfg: dict) -> dict:
    """把 serve 的内部文案换成客户端能直接读的干净错误。"""
    window = info.get("window") or cfg["max_context"]
    prompt = info.get("prompt")
    room = info.get("room")
    if room is None and prompt is not None:
        room = max(0, window - cfg["ctx_slack"] - prompt - count_margin(prompt, cfg))
    avail = max(0, window - cfg["ctx_slack"])
    if prompt is not None and prompt >= avail:
        msg = f"prompt is too long: {prompt} tokens > {avail} maximum"
    else:
        msg = f"request does not fit: prompt {prompt} tokens plus desired output exceeds the {avail}-token window"
    return {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": msg,
            "prompt_tokens": prompt,
            "max_context": window,
            "max_output_tokens": max(0, room or 0),
            "hint": "提示词本身已超窗，压 max_tokens 救不了；请压缩对话（/compact）或开新会话后重试",
        },
    }


def log_ctx(
    req: dict,
    prompt_tokens: int,
    mode: str,
    cfg: dict,
    log_fn: Callable,
    extra: dict | None = None,
    was_total: int | None = None,
    clamped: bool = False,
    window: int | None = None,
):
    """每请求一行窗口算术：窗口 = 提示词 + 输出预留 + 安全边界。"""
    window, slack = int(window or cfg["max_context"]), cfg["ctx_slack"]
    client_max = int(req.get("max_tokens") or req.get("max_completion_tokens") or 0)
    margin = count_margin(prompt_tokens, cfg)
    room = window - slack - prompt_tokens - margin
    note = ""
    if clamped:
        note = f" | ⚠ max_tokens 超余量已压到 {req.get('max_tokens')}"
    elif client_max and client_max > room:
        note = f" | ⚠ 客户端 max_tokens {client_max} > 余量 {room}（未压缩，应已被压缩）"
    src = f"（原始 {was_total} tok）" if was_total and was_total != prompt_tokens else ""
    tail = ""
    if extra:
        tail = (
            f" 最近窗口 {extra.get('recent_tokens')} + 检索块 {extra.get('memory_tokens')}"
            + ("·块复用" if extra.get("reused_block") else "")
        )
    tb = int(req.get("reasoning_budget_tokens") or 0)
    if tb:
        tail += f" 思考预算 {tb}"
    log_fn(
        f"ctx[{mode}]: 窗口 {window} = 提示词 {prompt_tokens}{src} + max_tokens "
        f"{req.get('max_tokens') or client_max or cfg['gen_reserve_default']}"
        f" + 边界 {slack} + 计数残差 {margin} | 余量 {room}{note}{tail}"
    )


def http_json(url: str, payload: dict | None, timeout: float, headers: dict | None = None):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST" if payload is not None else "GET")
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class TokenCounter:
    """Cached exact token counter backed by the engine's /v1/.../count_tokens endpoint."""

    def __init__(
        self,
        get_cfg: Callable[[], dict],
        get_api_key: Callable[[], str],
        dbg_fn: Callable = lambda *a: None,
        http_json_fn: Callable = http_json,
    ):
        self._get_cfg = get_cfg
        self._get_api_key = get_api_key
        self._dbg = dbg_fn
        self._http_json = http_json_fn
        self.cache: dict[str, int] = {}
        self.lock = threading.Lock()

    def count_tokens(
        self,
        messages: list,
        extra: dict | None = None,
        up: str | None = None,
        dialect: str = "anthropic",
    ) -> int | None:
        cfg = self._get_cfg()
        body = {"model": "strata", "messages": messages}
        for k in ("system", "tools"):
            if extra and extra.get(k):
                body[k] = extra[k]
        key = sha1(dialect + json.dumps(body, ensure_ascii=False, sort_keys=True))
        with self.lock:
            if key in self.cache:
                return self.cache[key]
        path = (
            "/v1/chat/completions/count_tokens"
            if dialect == "openai"
            else "/v1/messages/count_tokens"
        )
        try:
            r = self._http_json(
                f"{up or cfg['upstream']}{path}",
                body,
                cfg["count_timeout_s"],
                {"x-api-key": self._get_api_key()},
            )
            n = int(r.get("input_tokens", 0))
        except Exception as e:
            self._dbg("count_tokens failed:", e)
            return None
        with self.lock:
            if len(self.cache) > 4096:
                self.cache.clear()
            self.cache[key] = n
        return n
