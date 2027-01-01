"""Performance test presets and async runner for the /infra console Test page.

Supported presets:
  - concurrent_prompt : N concurrent streaming chat prompts (short / medium / long context)
  - concurrent_tool   : N concurrent function-calling requests with tool-call validation
  - concurrent_mixed  : alternating prompt / tool requests
  - concurrent_long   : N concurrent long-context needle requests (32K default)
  - claude_procs      : launch N headless `claude -p` processes simultaneously, isolated HOME,
                        pointed at the local gateway (Anthropic /v1/messages)

All measurements are done client-side (streaming first-token TTFT and decode tok/s) and
persisted as JSON under /home/cloud/logs/infra-test-runs/ so historical runs can be inspected
or charted later. No API key is ever echoed into run records/logs.
"""
from __future__ import annotations

import collections
import concurrent.futures
import json
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

HOME = Path("/home/cloud")
LOGS_DIR = HOME / "logs"
DEFAULT_RUNS_DIR = Path(os.environ.get("INFRA_TEST_RUNS_DIR") or (LOGS_DIR / "infra-test-runs"))
DEFAULT_KEY_FILE = LOGS_DIR / "strata-api-key.txt"
GATEWAY_URL = "http://127.0.0.1:8080"
DIRECT_URL = "http://127.0.0.1:8093"
MODEL_GATEWAY = "qwen4-35ba3b"
MODEL_DIRECT = "qwen4-35b-iq3_xxs"
CLAUDE_FALLBACK_BIN = "/home/cloud/.local/bin/claude"

TOKENS_PER_LINE = 30.8  # calibrated for Qwen4 BPE in prod_bench.py
MAX_ACTIVE_RUNS = 4
MAX_PROMPT_TOKENS_LARGE = 32768


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _load_key(key_file: Path | str | None = None) -> str:
    p = Path(key_file) if key_file else DEFAULT_KEY_FILE
    try:
        return p.read_text(encoding="utf-8").strip()
    except Exception:
        return ""


def _pct(vals: list[float], p: float) -> float | None:
    vals = sorted(float(v) for v in vals if isinstance(v, (int, float)) and not math.isnan(float(v)))
    if not vals:
        return None
    if len(vals) == 1:
        return round(vals[0], 3)
    k = (len(vals) - 1) * p / 100.0
    f = int(math.floor(k))
    c = min(f + 1, len(vals) - 1)
    return round(vals[f] + (vals[c] - vals[f]) * (k - f), 3)


def _median(vals: list[float]) -> float | None:
    vals = sorted(float(v) for v in vals if isinstance(v, (int, float)))
    if not vals:
        return None
    mid = len(vals) // 2
    return round(vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2, 3)


def summarize_items(items: list[dict], wall_s: float) -> dict:
    """Aggregate per-request items into the summary displayed on the Test page."""
    ok = [it for it in items if it.get("ok")]
    ttfts = [it.get("ttft_s") for it in ok if isinstance(it.get("ttft_s"), (int, float))]
    speeds = [it.get("speed_tok_s") for it in ok if isinstance(it.get("speed_tok_s"), (int, float))]
    total_comp = sum(int(it.get("completion_tokens") or 0) for it in ok)
    total_prompt = sum(int(it.get("prompt_tokens") or 0) for it in ok)
    total_errors = len(items) - len(ok)
    by_kind: dict[str, dict] = {}
    for kind in sorted({it.get("kind") or "default" for it in items}):
        sub = [it for it in items if (it.get("kind") or "default") == kind]
        sub_ok = [it for it in sub if it.get("ok")]
        sub_ttft = [it["ttft_s"] for it in sub_ok if isinstance(it.get("ttft_s"), (int, float))]
        sub_spd = [it["speed_tok_s"] for it in sub_ok if isinstance(it.get("speed_tok_s"), (int, float))]
        by_kind[kind] = {
            "total": len(sub),
            "ok": len(sub_ok),
            "errors": len(sub) - len(sub_ok),
            "ttft_p50_s": _pct(sub_ttft, 50),
            "ttft_p95_s": _pct(sub_ttft, 95),
            "speed_p50_tok_s": _median(sub_spd),
        }
    return {
        "total": len(items),
        "ok": len(ok),
        "errors": total_errors,
        "wall_s": round(wall_s, 3),
        "ttft_s": {
            "min": round(min(ttfts), 3) if ttfts else None,
            "avg": round(sum(ttfts) / len(ttfts), 3) if ttfts else None,
            "p50": _pct(ttfts, 50),
            "p95": _pct(ttfts, 95),
            "max": round(max(ttfts), 3) if ttfts else None,
        },
        "speed_tok_s": {
            "min": round(min(speeds), 1) if speeds else None,
            "avg": round(sum(speeds) / len(speeds), 1) if speeds else None,
            "p50": _median(speeds),
            "p95": _pct(speeds, 95),
            "max": round(max(speeds), 1) if speeds else None,
        },
        "aggregate_tok_s": round(total_comp / max(wall_s, 0.001), 1) if total_comp else 0.0,
        "total_completion_tokens": total_comp,
        "total_prompt_tokens": total_prompt,
        "by_kind": by_kind,
    }


# ---------------------------------------------------------------------------
# Presets / fields / validation
# ---------------------------------------------------------------------------

FIELD_DEFS: dict[str, dict[str, Any]] = {
    "concurrency": {"label": "并发数", "type": "number", "min": 1, "max": 16, "default": 4, "unit": "路"},
    "rounds": {"label": "重复轮数", "type": "number", "min": 1, "max": 5, "default": 1, "unit": "轮"},
    "prompt_size": {
        "label": "Prompt 长度",
        "type": "select",
        "default": "short",
        "options": [
            {"value": "short", "label": "短 · ~50 tok"},
            {"value": "medium", "label": "中 · ~4K tok"},
            {"value": "long", "label": "长 · ~32K tok"},
        ],
    },
    "max_tokens": {"label": "输出上限", "type": "number", "min": 16, "max": 1024, "default": 160, "unit": "tok"},
    "target": {
        "label": "测试入口",
        "type": "select",
        "default": "gateway",
        "options": [
            {"value": "gateway", "label": "网关 :8080（生产链路）"},
            {"value": "direct", "label": "直连引擎 :8093"},
        ],
    },
    "timeout_s": {"label": "超时", "type": "number", "min": 10, "max": 600, "default": 180, "unit": "s"},
    "processes": {"label": "Claude 进程数", "type": "number", "min": 1, "max": 8, "default": 2, "unit": "个"},
    "prompt_preset": {
        "label": "Prompt 预设",
        "type": "select",
        "default": "explain",
        "options": [
            {"value": "ping", "label": "Ping（极短）"},
            {"value": "explain", "label": "科普（约 150 字）"},
            {"value": "code", "label": "代码（约 150 字）"},
            {"value": "custom", "label": "自定义 Prompt"},
        ],
    },
    "tools": {
        "label": "Claude 工具集",
        "type": "select",
        "default": "readonly",
        "options": [
            {"value": "none", "label": "无工具"},
            {"value": "readonly", "label": "只读工具 Read/Glob/Grep"},
        ],
    },
    "custom_prompt": {
        "label": "自定义 Prompt",
        "type": "text",
        "placeholder": "prompt_preset=custom 时使用（≤2000 字符）",
    },
}

PRESETS: list[dict[str, Any]] = [
    {
        "id": "concurrent_prompt",
        "name": "并发 Prompt",
        "tag": "PROMPT",
        "subtitle": "N 路普通流式问答，测 TTFT 与 decode speed（可选短/中/长 prompt）",
        "fields": ["concurrency", "rounds", "prompt_size", "max_tokens", "target"],
        "defaults": {
            "concurrency": 4, "rounds": 1, "prompt_size": "short", "max_tokens": 160,
            "target": "gateway", "timeout_s": 180,
        },
        "accent": "blue",
    },
    {
        "id": "concurrent_tool",
        "name": "并发 Tool",
        "tag": "TOOL",
        "subtitle": "N 路并发 function calling，校验工具名与参数，统计工具调用 TTFT/速度",
        "fields": ["concurrency", "rounds", "max_tokens", "target"],
        "defaults": {
            "concurrency": 4, "rounds": 1, "max_tokens": 96,
            "target": "gateway", "timeout_s": 180,
        },
        "accent": "purple",
    },
    {
        "id": "concurrent_mixed",
        "name": "Prompt + Tool 混合",
        "tag": "MIXED",
        "subtitle": "N 路并发，奇数 Prompt / 偶数 Tool，观察混合负载下的 TTFT 与吞吐",
        "fields": ["concurrency", "rounds", "prompt_size", "max_tokens", "target"],
        "defaults": {
            "concurrency": 4, "rounds": 1, "prompt_size": "short", "max_tokens": 128,
            "target": "gateway", "timeout_s": 180,
        },
        "accent": "teal",
    },
    {
        "id": "concurrent_long",
        "name": "并发长上下文",
        "tag": "LONG",
        "subtitle": "N 路并发 32K haystack + needle，校验答案并测 prefill TTFT（重负载）",
        "fields": ["concurrency", "rounds", "prompt_size", "max_tokens", "target"],
        "defaults": {
            "concurrency": 2, "rounds": 1, "prompt_size": "long", "max_tokens": 64,
            "target": "gateway", "timeout_s": 300,
        },
        "accent": "amber",
    },
    {
        "id": "claude_procs",
        "name": "多 Claude 进程",
        "tag": "CLAUDE",
        "subtitle": "同时启动 N 个 claude -p 子进程（隔离 HOME + 本地网关），测进程级 TTFT/speed",
        "fields": ["processes", "rounds", "prompt_preset", "tools", "custom_prompt", "timeout_s"],
        "defaults": {
            "processes": 2, "rounds": 1, "prompt_preset": "explain", "tools": "readonly",
            "custom_prompt": "", "timeout_s": 120,
        },
        "accent": "orange",
    },
]
PRESET_MAP = {p["id"]: p for p in PRESETS}

TOOLS_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search internal documentation by keyword.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
]

CITIES = [
    "Beijing", "Shanghai", "Shenzhen", "Guangzhou", "Hangzhou", "Chengdu",
    "Wuhan", "Nanjing", "Xi'an", "Chongqing", "Tianjin", "Suzhou",
    "Qingdao", "Xiamen", "Changsha", "Harbin",
]

CLAUDE_PROMPTS = {
    "ping": "Reply with ONLY the word PONG.",
    "explain": "请用中文写一段约 150 字的科普说明，解释 KV Cache 在推理引擎中的作用。不要使用任何工具。",
    "code": "请用 Python 写一个函数 parse_version(s)，解析 '1.2.3' 形式的版本号并返回 tuple；附带简要注释。不要使用任何工具。",
}


def _which_claude() -> str | None:
    p = shutil.which("claude")
    if p and os.access(p, os.X_OK):
        return p
    if os.access(CLAUDE_FALLBACK_BIN, os.X_OK):
        return CLAUDE_FALLBACK_BIN
    return None


def _validate_int(name: str, val: Any, lo: int, hi: int, default: int) -> int:
    if val is None or val == "":
        return default
    if isinstance(val, bool):
        raise ValueError(f"{name} 必须是整数")
    try:
        n = int(val)
    except (TypeError, ValueError):
        raise ValueError(f"{name} 必须是整数")
    if n < lo or n > hi:
        raise ValueError(f"{name} 必须在 {lo}..{hi} 之间")
    return n


def validate_config(preset_id: str, params: dict[str, Any] | None) -> dict[str, Any]:
    if preset_id not in PRESET_MAP:
        raise ValueError(f"Unknown preset: {preset_id}")
    preset = PRESET_MAP[preset_id]
    src = dict(preset["defaults"])
    if isinstance(params, dict):
        # flat config or nested config object
        flat = dict(params)
        cfg_in = flat.get("config") if isinstance(flat.get("config"), dict) else None
        if cfg_in:
            flat = {**cfg_in, **{k: v for k, v in flat.items() if k != "config"}}
        src.update({k: v for k, v in flat.items() if k in preset["fields"]})

    if preset_id == "claude_procs":
        processes = _validate_int("processes", src.get("processes"), 1, 8, 2)
        rounds = _validate_int("rounds", src.get("rounds"), 1, 3, 1)
        if processes * rounds > 24:
            raise ValueError("进程数 × 轮数不能超过 24")
        timeout_s = _validate_int("timeout_s", src.get("timeout_s"), 10, 300, 120)
        pp = str(src.get("prompt_preset") or "explain")
        if pp not in ("ping", "explain", "code", "custom"):
            raise ValueError("prompt_preset 必须是 ping/explain/code/custom")
        custom = str(src.get("custom_prompt") or "").strip()
        if pp == "custom":
            if not custom:
                raise ValueError("自定义 Prompt 不能为空")
            if len(custom) > 2000:
                raise ValueError("自定义 Prompt 不能超过 2000 字符")
        tools = str(src.get("tools") or "readonly")
        if tools not in ("none", "readonly"):
            raise ValueError("tools 必须是 none/readonly")
        return {
            "processes": processes, "rounds": rounds, "timeout_s": timeout_s,
            "prompt_preset": pp, "custom_prompt": custom[:2000], "tools": tools,
        }

    concurrency = _validate_int("concurrency", src.get("concurrency"), 1, 16, 4)
    rounds = _validate_int("rounds", src.get("rounds"), 1, 5, 1)
    if concurrency * rounds > 64:
        raise ValueError("并发数 × 轮数不能超过 64")
    max_tokens = _validate_int("max_tokens", src.get("max_tokens"), 16, 1024, 160)
    timeout_s = _validate_int("timeout_s", src.get("timeout_s"), 10, 600, 180)
    target = str(src.get("target") or "gateway")
    if target not in ("gateway", "direct"):
        raise ValueError("target 必须是 gateway/direct")
    prompt_size = str(src.get("prompt_size") or "short")
    if prompt_size not in ("short", "medium", "long"):
        raise ValueError("prompt_size 必须是 short/medium/long")
    if preset_id == "concurrent_long" and concurrency > 8:
        raise ValueError("长上下文并发建议不超过 8 路")
    if preset_id in ("concurrent_tool",):
        prompt_size = "short"
    return {
        "concurrency": concurrency, "rounds": rounds, "max_tokens": max_tokens,
        "target": target, "timeout_s": timeout_s, "prompt_size": prompt_size,
    }


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

TOPICS = [
    "CUDA Graph", "PagedAttention", "投机解码", "算子融合", "连续批处理",
    "前缀缓存", "量化推理", "流水线并行", "张量并行", "专家缓存",
    "FlashAttention", "KV Cache 分页", "异步预取", "批处理调度", "采样优化", "显存复用",
]


def build_haystack(target_tokens: int, needle_code: str, salt: int = 0) -> str:
    n_lines = max(60, int(target_tokens / TOKENS_PER_LINE))
    half = n_lines // 2
    lines = []
    for i in range(half):
        lines.append(
            f"Record #{i:06d} [run-{salt}]: sector {((i + salt) % 37) + 1} telemetry nominal, "
            f"checksum {((i + 1) * 7919 + salt * 101) % 99991:05d}."
        )
    lines.append(f"\nSPECIAL ARCHIVE IDENTIFIER: {needle_code}. Always report this exact identifier when asked.\n")
    for i in range(half, n_lines):
        lines.append(
            f"Record #{i:06d} [run-{salt}]: sector {((i + salt) % 37) + 1} telemetry nominal, "
            f"checksum {((i + 1) * 7919 + salt * 101) % 99991:05d}."
        )
    return "\n".join(lines)


def build_prompt(preset_id: str, prompt_size: str, idx: int, round_idx: int) -> dict[str, Any]:
    """Return {messages, needle, require_needle, kind, helper} for one request."""
    salt = round_idx * 100 + idx + 1
    if prompt_size == "short":
        topic = TOPICS[idx % len(TOPICS)]
        return {
            "kind": "prompt",
            "messages": [{"role": "user", "content": f"请用中文简要说明第 {salt} 项 GPU 推理优化技术（如 {topic}）的核心原理与工程实践，约 120 字。"}],
            "needle": None,
            "require_needle": False,
        }
    target_tokens = 4096 if prompt_size == "medium" else MAX_PROMPT_TOKENS_LARGE
    needle = f"NEEDLE-{prompt_size.upper()}-{salt:04d}"
    hay = build_haystack(target_tokens, needle, salt=salt)
    msgs = [
        {"role": "system", "content": "You are a concise assistant. Always follow the user's requested output format."},
        {"role": "user", "content": hay + "\n\nWhat is the SPECIAL ARCHIVE IDENTIFIER in the document above? Reply with ONLY that identifier."},
    ]
    return {
        "kind": "long" if preset_id == "concurrent_long" else "prompt",
        "messages": msgs,
        "needle": needle,
        "require_needle": preset_id == "concurrent_long",
    }


def build_tool_prompt(idx: int) -> dict[str, Any]:
    city = CITIES[idx % len(CITIES)]
    return {
        "kind": "tool",
        "messages": [{"role": "user", "content": f"What is the current weather in {city}? You must call the get_weather tool with the city name. Do not answer directly."}],
        "needle": None,
        "require_needle": False,
        "require_tool": True,
        "expected_tool": "get_weather",
        "city": city,
    }


# ---------------------------------------------------------------------------
# HTTP streaming measurement
# ---------------------------------------------------------------------------

def stream_chat_request(
    base_url: str,
    model: str,
    api_key: str,
    messages: list[dict],
    *,
    max_tokens: int = 160,
    tools: list[dict] | None = None,
    timeout_s: float = 180.0,
    cancel_event: threading.Event | None = None,
    register_resp: Callable[[Any], None] | None = None,
    unregister_resp: Callable[[Any], None] | None = None,
    require_tool: bool = False,
    expected_tool: str | None = None,
    require_needle: bool = False,
    needle: str | None = None,
    kind: str = "prompt",
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.1,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json", "x-api-key": api_key},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_entries: dict[int, dict[str, str]] = {}
    usage: dict[str, Any] = {}
    finish_reason: str | None = None
    chunk_tokens = 0
    resp = None
    error: str | None = None
    cancelled = False
    try:
        if cancel_event and cancel_event.is_set():
            raise RuntimeError("cancelled")
        resp = urllib.request.urlopen(req, timeout=timeout_s)
        if register_resp:
            register_resp(resp)
        for raw in resp:
            if cancel_event and cancel_event.is_set():
                cancelled = True
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except Exception:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            ch = (ev.get("choices") or [{}])[0]
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            d = ch.get("delta") or {}
            piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
            tcs = d.get("tool_calls") or []
            if (piece or tcs) and ttft is None:
                ttft = time.perf_counter() - t0
            if d.get("content"):
                content_parts.append(d["content"])
                chunk_tokens += 1
            if d.get("reasoning_content"):
                reasoning_parts.append(d["reasoning_content"])
                chunk_tokens += 1
            for tc in tcs:
                idx = int(tc.get("index") or 0)
                entry = tool_entries.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                if tc.get("id"):
                    entry["id"] = str(tc["id"])
                fn = tc.get("function") or {}
                if fn.get("name"):
                    entry["name"] += str(fn["name"])
                if fn.get("arguments"):
                    entry["arguments"] += str(fn["arguments"])
                    chunk_tokens += 1
    except urllib.error.HTTPError as e:
        try:
            detail = e.read().decode("utf-8", "replace")[:240]
        except Exception:
            detail = str(e)
        error = f"HTTP {e.code}: {detail}"
    except Exception as e:
        if cancel_event and cancel_event.is_set():
            cancelled = True
        else:
            error = f"{type(e).__name__}: {e}"
    finally:
        if resp is not None:
            if unregister_resp:
                unregister_resp(resp)
            try:
                resp.close()
            except Exception:
                pass
    wall = time.perf_counter() - t0
    if cancelled:
        error = "cancelled"
    text = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    tool_list = []
    for idx in sorted(tool_entries):
        ent = tool_entries[idx]
        tool_list.append({"name": ent["name"], "arguments": ent["arguments"][:500], "id": ent["id"]})
    comp_tokens = int(usage.get("completion_tokens") or chunk_tokens or 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    cached_tokens = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    ttft_val = ttft if ttft is not None else wall
    decode_s = max(wall - ttft_val, 0.001)
    speed = round(comp_tokens / decode_s, 1) if comp_tokens else 0.0
    tool_ok = bool(tool_list)
    if expected_tool:
        tool_ok = tool_ok and any((t.get("name") or "") == expected_tool for t in tool_list)
    needle_pass = None
    if needle is not None:
        needle_pass = bool(needle and needle.lower() in text.lower())
    ok = error is None
    if require_tool and not tool_ok:
        ok = False
        if error is None:
            error = f"未返回预期 tool_calls（期望 {expected_tool or '任意工具'}）"
    if require_needle and not needle_pass:
        ok = False
        if error is None:
            error = "needle 未命中"
    sample = text or (f"tool:{tool_list[0]['name']} {tool_list[0]['arguments']}" if tool_list else reasoning)
    return {
        "ok": ok,
        "kind": kind,
        "ttft_s": round(ttft_val, 3),
        "wall_s": round(wall, 3),
        "speed_tok_s": speed,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "cached_tokens": cached_tokens,
        "finish_reason": finish_reason,
        "tool_calls": tool_list,
        "tool_ok": tool_ok,
        "needle_pass": needle_pass,
        "sample": sample[:240],
        "error": error,
    }


# ---------------------------------------------------------------------------
# TestRunner
# ---------------------------------------------------------------------------

class TestRunner:
    def __init__(
        self,
        runs_dir: Path | str | None = None,
        key_file: Path | str | None = None,
        gateway_url: str = GATEWAY_URL,
        direct_url: str = DIRECT_URL,
        claude_bin: str | None = None,
        max_jobs: int = 30,
    ):
        self.runs_dir = Path(runs_dir) if runs_dir else DEFAULT_RUNS_DIR
        self.key_file = Path(key_file) if key_file else DEFAULT_KEY_FILE
        self.gateway_url = gateway_url.rstrip("/")
        self.direct_url = direct_url.rstrip("/")
        self.claude_bin = claude_bin if claude_bin is not None else _which_claude()
        self.max_jobs = max_jobs
        self._lock = threading.Lock()
        self._runs: collections.OrderedDict[str, dict[str, Any]] = collections.OrderedDict()
        self._cancel_events: dict[str, threading.Event] = {}
        self._active_responses: dict[str, list[Any]] = {}
        self._load_history()

    # ---- history ----
    def _load_history(self) -> None:
        try:
            if not self.runs_dir.is_dir():
                return
            files = sorted(self.runs_dir.glob("test-*.json"), key=lambda x: x.stat().st_mtime, reverse=True)[:self.max_jobs]
            for p in reversed(files):
                try:
                    rec = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(rec, dict) and rec.get("id"):
                        if rec.get("state") in ("running", "queued"):
                            rec["state"] = "failed"
                            rec["error"] = rec.get("error") or "服务已重启，运行被中断"
                        self._runs[rec["id"]] = rec
                except Exception:
                    continue
            while len(self._runs) > self.max_jobs:
                self._runs.popitem(last=False)
        except Exception:
            pass

    def _save_run(self, rec: dict[str, Any]) -> None:
        try:
            self.runs_dir.mkdir(parents=True, exist_ok=True)
            path = self.runs_dir / f"{rec['id']}.json"
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, path)
            # retention: keep latest 100 files
            files = sorted(self.runs_dir.glob("test-*.json"), key=lambda x: x.stat().st_mtime, reverse=True)
            for old in files[100:]:
                try:
                    old.unlink()
                except Exception:
                    pass
        except Exception:
            pass

    def _snapshot(self, rec: dict[str, Any], include_items: bool = True, include_logs: bool = True) -> dict[str, Any]:
        out = json.loads(json.dumps(rec, ensure_ascii=False))
        if not include_items:
            out.pop("items", None)
        if not include_logs:
            out.pop("logs", None)
        return out

    # ---- public API ----
    def presets(self) -> dict[str, Any]:
        claude_bin = self.claude_bin or _which_claude()
        return {
            "presets": PRESETS,
            "fields": FIELD_DEFS,
            "limits": {
                "max_active_runs": MAX_ACTIVE_RUNS,
                "max_concurrency": 16,
                "max_long_concurrency": 8,
                "max_rounds": 5,
                "max_max_tokens": 1024,
                "max_processes": 8,
                "max_total_requests": 64,
                "max_claude_procs": 24,
            },
            "claude": {"available": bool(claude_bin), "path": claude_bin or ""},
            "targets": {
                "gateway": {"label": "网关 :8080（生产链路）", "url": self.gateway_url, "model": MODEL_GATEWAY},
                "direct": {"label": "直连引擎 :8093", "url": self.direct_url, "model": MODEL_DIRECT},
            },
        }

    def start(self, preset_id: str, params: dict[str, Any] | None, actor: str = "admin") -> dict[str, Any]:
        cfg = validate_config(preset_id, params)
        preset = PRESET_MAP[preset_id]
        with self._lock:
            active = sum(1 for r in self._runs.values() if r.get("state") in ("queued", "running"))
            if active >= MAX_ACTIVE_RUNS:
                raise ValueError(f"最多同时运行 {MAX_ACTIVE_RUNS} 个测试任务，请等待或取消现有任务")
        run_id = f"test-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
        now = _now_iso()
        total = (cfg.get("processes", cfg.get("concurrency", 1))) * cfg.get("rounds", 1)
        rec: dict[str, Any] = {
            "id": run_id,
            "preset_id": preset_id,
            "preset_name": preset["name"],
            "actor": actor,
            "config": cfg,
            "state": "queued",
            "created_at": now,
            "started_at": None,
            "finished_at": None,
            "duration_ms": None,
            "cancel_requested": False,
            "progress": {"completed": 0, "total": total, "running": 0},
            "summary": None,
            "items": [],
            "logs": [],
            "error": None,
        }
        ev = threading.Event()
        with self._lock:
            self._runs[run_id] = rec
            self._cancel_events[run_id] = ev
            self._active_responses[run_id] = []
        threading.Thread(target=self._execute, args=(run_id, preset_id, cfg, ev), name=f"infra-test-{run_id}", daemon=True).start()
        return self._snapshot(rec)

    def get(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._runs.get(run_id)
            return self._snapshot(rec) if rec else None

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        try:
            limit = max(1, min(50, int(limit)))
        except Exception:
            limit = 20
        with self._lock:
            vals = list(self._runs.values())[::-1][:limit]
            return [self._snapshot(r, include_items=False, include_logs=False) for r in vals]

    def cancel(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._runs.get(run_id)
            ev = self._cancel_events.get(run_id)
            if not rec:
                return None
            if rec.get("state") in ("queued", "running"):
                rec["cancel_requested"] = True
                if ev:
                    ev.set()
                for resp in self._active_responses.get(run_id) or []:
                    try:
                        resp.close()
                    except Exception:
                        pass
                self._append_log_locked(rec, "收到取消请求，正在停止...")
            return self._snapshot(rec)

    # ---- helpers ----
    def _append_log_locked(self, rec: dict[str, Any], msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        rec.setdefault("logs", []).append(line)
        if len(rec["logs"]) > 200:
            rec["logs"] = rec["logs"][-200:]

    def _log(self, rec: dict[str, Any], msg: str) -> None:
        with self._lock:
            self._append_log_locked(rec, msg)

    def _target(self, cfg: dict[str, Any]) -> tuple[str, str]:
        if cfg.get("target") == "direct":
            return self.direct_url, MODEL_DIRECT
        return self.gateway_url, MODEL_GATEWAY

    def _execute(self, run_id: str, preset_id: str, cfg: dict[str, Any], cancel_event: threading.Event) -> None:
        t0 = time.perf_counter()
        with self._lock:
            rec = self._runs[run_id]
            rec["state"] = "running"
            rec["started_at"] = _now_iso()
            self._append_log_locked(rec, f"开始任务 {PRESET_MAP[preset_id]['name']} config={json.dumps(cfg, ensure_ascii=False)}")
        try:
            if preset_id == "claude_procs":
                items = self._run_claude_procs(run_id, rec, cfg, cancel_event, t0)
            else:
                items = self._run_http(run_id, rec, preset_id, cfg, cancel_event, t0)
            wall = time.perf_counter() - t0
            cancelled = cancel_event.is_set()
            with self._lock:
                rec["items"] = sorted(items, key=lambda x: x.get("idx", 0))
                rec["summary"] = summarize_items(rec["items"], wall)
                rec["duration_ms"] = round(wall * 1000, 1)
                rec["finished_at"] = _now_iso()
                if cancelled:
                    rec["state"] = "cancelled"
                    rec["error"] = "已取消"
                elif rec["summary"]["ok"] == 0:
                    rec["state"] = "failed"
                    rec["error"] = rec["items"][0].get("error") if rec["items"] else "全部请求失败"
                else:
                    rec["state"] = "succeeded"
                self._append_log_locked(
                    rec,
                    f"完成 state={rec['state']} ok={rec['summary']['ok']}/{rec['summary']['total']} "
                    f"ttft_p50={rec['summary']['ttft_s']['p50']}s agg={rec['summary']['aggregate_tok_s']} tok/s wall={round(wall,2)}s",
                )
                self._save_run(rec)
        except Exception as e:
            wall = time.perf_counter() - t0
            with self._lock:
                rec["state"] = "failed"
                rec["error"] = f"{type(e).__name__}: {e}"
                rec["duration_ms"] = round(wall * 1000, 1)
                rec["finished_at"] = _now_iso()
                self._append_log_locked(rec, f"ERROR: {rec['error']}")
                if rec.get("items"):
                    rec["summary"] = summarize_items(rec["items"], wall)
                self._save_run(rec)
        finally:
            with self._lock:
                self._cancel_events.pop(run_id, None)
                self._active_responses.pop(run_id, None)

    # ---- HTTP preset execution ----
    def _run_http(self, run_id: str, rec: dict[str, Any], preset_id: str, cfg: dict[str, Any], cancel_event: threading.Event, run_t0: float) -> list[dict[str, Any]]:
        api_key = _load_key(self.key_file)
        if not api_key:
            raise RuntimeError("无法读取本地推理 API key")
        base_url, model = self._target(cfg)
        concurrency = cfg["concurrency"]
        rounds = cfg["rounds"]
        max_tokens = cfg["max_tokens"]
        timeout_s = float(cfg["timeout_s"])
        items: list[dict[str, Any]] = []
        next_idx = 0
        for r in range(rounds):
            if cancel_event.is_set():
                break
            self._log(rec, f"--- 第 {r + 1}/{rounds} 轮：并发 {concurrency}，入口 {base_url} ---")
            def make_task(idx: int, round_i: int):
                def _task():
                    if cancel_event.is_set():
                        return {"idx": idx, "kind": "cancelled", "ok": False, "error": "cancelled", "ttft_s": 0.0, "speed_tok_s": 0.0, "wall_s": 0.0, "completion_tokens": 0, "prompt_tokens": 0}
                    if preset_id == "concurrent_tool":
                        spec = build_tool_prompt(idx)
                    elif preset_id == "concurrent_mixed":
                        psize = cfg["prompt_size"]
                        spec = build_tool_prompt(idx) if idx % 2 == 1 else build_prompt("concurrent_prompt", psize, idx, round_i)
                    elif preset_id == "concurrent_long":
                        spec = build_prompt("concurrent_long", cfg["prompt_size"], idx, round_i)
                    else:
                        spec = build_prompt("concurrent_prompt", cfg["prompt_size"], idx, round_i)
                    tools = TOOLS_SPEC if spec.get("kind") == "tool" or spec.get("require_tool") else None
                    reg = lambda resp: self._register_resp(run_id, resp)
                    unreg = lambda resp: self._unregister_resp(run_id, resp)
                    res = stream_chat_request(
                        base_url, model, api_key, spec["messages"],
                        max_tokens=max_tokens, tools=tools, timeout_s=timeout_s,
                        cancel_event=cancel_event, register_resp=reg, unregister_resp=unreg,
                        require_tool=bool(spec.get("require_tool")), expected_tool=spec.get("expected_tool"),
                        require_needle=bool(spec.get("require_needle")), needle=spec.get("needle"),
                        kind=spec.get("kind") or "prompt",
                    )
                    res["idx"] = idx
                    res["round"] = round_i + 1
                    if spec.get("needle"):
                        res["needle"] = spec["needle"]
                    if spec.get("city"):
                        res["city"] = spec["city"]
                    return res
                return _task

            tasks = [(next_idx + i, r) for i in range(concurrency)]
            next_idx += concurrency
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix=f"test-{run_id}") as ex:
                futs = [ex.submit(make_task(i, ri)) for i, ri in tasks]
                for f in concurrent.futures.as_completed(futs):
                    try:
                        item = f.result()
                    except Exception as e:
                        item = {"idx": len(items), "ok": False, "kind": "prompt", "error": f"{type(e).__name__}: {e}", "ttft_s": 0.0, "speed_tok_s": 0.0, "wall_s": 0.0, "completion_tokens": 0, "prompt_tokens": 0}
                    items.append(item)
                    with self._lock:
                        rec["items"] = sorted(items, key=lambda x: x.get("idx", 0))
                        rec["progress"] = {"completed": len(items), "total": concurrency * rounds, "running": 0}
                        rec["summary"] = summarize_items(items, max(0.001, time.perf_counter() - run_t0))
                        self._append_log_locked(
                            rec,
                            f"[#{item.get('idx')}] ok={item.get('ok')} ttft={item.get('ttft_s')}s speed={item.get('speed_tok_s')} tok/s wall={item.get('wall_s')}s"
                            + (f" err={item.get('error')}" if item.get("error") else ""),
                        )
            if cancel_event.is_set():
                break
        return items

    def _register_resp(self, run_id: str, resp: Any) -> None:
        with self._lock:
            self._active_responses.setdefault(run_id, []).append(resp)

    def _unregister_resp(self, run_id: str, resp: Any) -> None:
        with self._lock:
            lst = self._active_responses.get(run_id) or []
            try:
                lst.remove(resp)
            except ValueError:
                pass

    # ---- Claude process preset ----
    def _claude_prompt(self, cfg: dict[str, Any], idx: int, round_i: int) -> str:
        pp = cfg.get("prompt_preset") or "explain"
        if pp == "custom":
            txt = (cfg.get("custom_prompt") or "").strip()
        else:
            txt = CLAUDE_PROMPTS.get(pp, CLAUDE_PROMPTS["explain"])
        return f"{txt}\n\n[test sample #{round_i * 100 + idx + 1}]"

    def _run_claude_procs(self, run_id: str, rec: dict[str, Any], cfg: dict[str, Any], cancel_event: threading.Event, run_t0: float) -> list[dict[str, Any]]:
        claude_bin = self.claude_bin or _which_claude()
        if not claude_bin:
            raise RuntimeError("未找到 claude CLI（/home/cloud/.local/bin/claude）")
        api_key = _load_key(self.key_file)
        if not api_key:
            raise RuntimeError("无法读取本地推理 API key")
        processes = cfg["processes"]
        rounds = cfg["rounds"]
        timeout_s = float(cfg["timeout_s"])
        tools = cfg["tools"]
        items: list[dict[str, Any]] = []
        next_idx = 0
        for r in range(rounds):
            if cancel_event.is_set():
                break
            self._log(rec, f"--- Claude 进程第 {r + 1}/{rounds} 轮：{processes} 个并发进程 ---")
            def make_proc(idx: int, ri: int):
                return lambda: self._run_one_claude(idx, ri, claude_bin, api_key, cfg, cancel_event, timeout_s, tools)
            with concurrent.futures.ThreadPoolExecutor(max_workers=processes, thread_name_prefix=f"test-claude-{run_id}") as ex:
                futs = [ex.submit(make_proc(next_idx + i, r)) for i in range(processes)]
                next_idx += processes
                for f in concurrent.futures.as_completed(futs):
                    try:
                        item = f.result()
                    except Exception as e:
                        item = {"idx": len(items), "ok": False, "kind": "claude", "error": f"{type(e).__name__}: {e}", "ttft_s": 0.0, "speed_tok_s": 0.0, "wall_s": 0.0, "completion_tokens": 0, "prompt_tokens": 0}
                    items.append(item)
                    with self._lock:
                        rec["items"] = sorted(items, key=lambda x: x.get("idx", 0))
                        rec["progress"] = {"completed": len(items), "total": processes * rounds, "running": 0}
                        rec["summary"] = summarize_items(items, max(0.001, time.perf_counter() - run_t0))
                        self._append_log_locked(
                            rec,
                            f"[proc#{item.get('idx')}] ok={item.get('ok')} ttft={item.get('ttft_s')}s speed={item.get('speed_tok_s')} tok/s wall={item.get('wall_s')}s tokens={item.get('completion_tokens')}"
                            + (f" err={item.get('error')}" if item.get("error") else ""),
                        )
            if cancel_event.is_set():
                break
        return items

    def _run_one_claude(
        self, idx: int, round_i: int, claude_bin: str, api_key: str, cfg: dict[str, Any],
        cancel_event: threading.Event, timeout_s: float, tools: str,
    ) -> dict[str, Any]:
        prompt = self._claude_prompt(cfg, idx, round_i)
        if prompt.startswith("-"):
            prompt = " " + prompt
        tmp_root = Path(tempfile.mkdtemp(prefix="infra-claude-test-"))
        home_dir = tmp_root / "home"
        work_dir = tmp_root / "work"
        home_dir.mkdir(parents=True, exist_ok=True)
        work_dir.mkdir(parents=True, exist_ok=True)
        env = {
            "HOME": str(home_dir),
            "PATH": "/home/cloud/.local/bin:/home/cloud/bin:/shared/opt/claude/2.1.337/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "LANG": "C.UTF-8",
            "TERM": "dumb",
            "ANTHROPIC_BASE_URL": self.gateway_url,
            "ANTHROPIC_AUTH_TOKEN": api_key,
            "ANTHROPIC_API_KEY": api_key,
            "ANTHROPIC_MODEL": MODEL_GATEWAY,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": MODEL_GATEWAY,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": MODEL_GATEWAY,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": MODEL_GATEWAY,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "DISABLE_AUTOUPDATER": "1",
            "NO_COLOR": "1",
        }
        tool_arg = "" if tools == "none" else "Read,Glob,Grep"
        args = [
            claude_bin, "-p", prompt,
            "--model", MODEL_GATEWAY,
            "--no-session-persistence",
            "--no-chrome",
            "--output-format", "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--tools", tool_arg,
            "--permission-prompts", "none",
        ]
        t0 = time.perf_counter()
        ttft: float | None = None
        last_delta: float | None = None
        delta_count = 0
        text_parts: list[str] = []
        usage_final: dict[str, Any] = {}
        usage_start: dict[str, Any] = {}
        api_duration_ms = None
        stop_reason = None
        result_text = ""
        pretty_err = ""
        proc: subprocess.Popen | None = None
        cancelled = False
        timed_out = False
        try:
            proc = subprocess.Popen(
                args, env=env, cwd=str(work_dir),
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, start_new_session=True,
            )
        except Exception as e:
            shutil.rmtree(tmp_root, ignore_errors=True)
            return {
                "idx": idx, "round": round_i + 1, "ok": False, "kind": "claude",
                "ttft_s": 0.0, "speed_tok_s": 0.0, "wall_s": round(time.perf_counter() - t0, 3),
                "completion_tokens": 0, "prompt_tokens": 0, "error": f"spawn failed: {e}",
                "sample": "", "prompt_preset": cfg.get("prompt_preset"), "tools": tools,
            }
        stop_watch = threading.Event()
        def _kill():
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        def _watchdog():
            nonlocal cancelled, timed_out
            while not stop_watch.is_set():
                if cancel_event.is_set():
                    cancelled = True
                    _kill()
                    return
                if time.perf_counter() - t0 > timeout_s:
                    timed_out = True
                    _kill()
                    return
                stop_watch.wait(0.2)
        wt = threading.Thread(target=_watchdog, daemon=True)
        wt.start()
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                now_t = time.perf_counter() - t0
                if line.startswith("{"):
                    try:
                        ev = json.loads(line)
                    except Exception:
                        continue
                    etype = ev.get("type")
                    if etype == "stream_event":
                        inner = ev.get("event") or {}
                        it = inner.get("type")
                        if it == "message_start":
                            usage_start = ((inner.get("message") or {}).get("usage") or {})
                        elif it == "content_block_delta":
                            delta = inner.get("delta") or {}
                            has_token = bool(
                                delta.get("text") or delta.get("thinking") or delta.get("partial_json")
                            )
                            if has_token:
                                if ttft is None:
                                    ttft = now_t
                                last_delta = now_t
                                delta_count += 1
                                if delta.get("text"):
                                    text_parts.append(str(delta.get("text")))
                        elif it == "message_delta":
                            usage_final.update(inner.get("usage") or {})
                            if (inner.get("delta") or {}).get("stop_reason"):
                                stop_reason = (inner.get("delta") or {}).get("stop_reason")
                    elif etype == "assistant":
                        msg = ev.get("message") or {}
                        if msg.get("usage"):
                            usage_final.update(msg["usage"])
                        for c in msg.get("content") or []:
                            if isinstance(c, dict) and c.get("type") == "text" and c.get("text") and not text_parts:
                                text_parts.append(str(c["text"]))
                    elif etype == "result":
                        if ev.get("usage"):
                            usage_final.update(ev["usage"])
                        api_duration_ms = ev.get("duration_api_ms")
                        if ev.get("stop_reason"):
                            stop_reason = ev.get("stop_reason")
                        if isinstance(ev.get("result"), str):
                            result_text = ev["result"]
                elif line.strip() and "unrecognized_model" not in line and len(pretty_err) < 500:
                    pretty_err += line.strip()[:300] + "\n"
            rc = proc.wait(timeout=5)
        except Exception as e:
            pretty_err += f"\n{e}"
            rc = proc.poll()
        finally:
            stop_watch.set()
            wt.join(timeout=0.5)
            try:
                if proc.poll() is None:
                    _kill()
                    proc.wait(timeout=3)
            except Exception:
                pass
            shutil.rmtree(tmp_root, ignore_errors=True)
        wall = time.perf_counter() - t0
        ttft_val = ttft if ttft is not None else wall
        comp_tokens = int(usage_final.get("output_tokens") or usage_start.get("output_tokens") or delta_count or 0)
        prompt_tokens = int(usage_final.get("input_tokens") or usage_start.get("input_tokens") or 0)
        if last_delta is not None and ttft is not None and last_delta > ttft:
            decode_s = max(last_delta - ttft, 0.001)
        else:
            decode_s = max(wall - ttft_val, 0.001)
        speed = round(comp_tokens / decode_s, 1) if comp_tokens else 0.0
        error = None
        if cancelled:
            error = "cancelled"
        elif timed_out:
            error = f"timeout after {timeout_s:g}s"
        elif rc not in (0, None):
            error = f"claude exited rc={rc}" + (f": {pretty_err.strip()[:200]}" if pretty_err.strip() else "")
        text = "".join(text_parts) or result_text
        ok = error is None
        return {
            "idx": idx,
            "round": round_i + 1,
            "ok": ok,
            "kind": "claude",
            "ttft_s": round(ttft_val, 3),
            "wall_s": round(wall, 3),
            "speed_tok_s": speed,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": comp_tokens,
            "api_duration_ms": api_duration_ms,
            "stop_reason": stop_reason,
            "sample": text[:240],
            "prompt_preset": cfg.get("prompt_preset"),
            "tools": tools,
            "error": error,
        }
