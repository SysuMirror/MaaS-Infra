"""MaaS-Vision 代理与健康探测模块（收口 /face/* 路由与未来 VLM/OCR 适配入口）。

保持与原 rag_proxy.py Handler._face_proxy 100% 字节级协议兼容：
  - 请求体大小上限（默认 64 MiB）与禁止 chunked 校验（413 / 411）
  - 透传白名单请求头 + X-Forwarded-For/Proto/Host
  - 流式透传响应与原样 JSON HTTPError
  - 上游不可达返回 502 face_upstream_unavailable，不拖垮 LLM 网关
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Callable


FACE_PREFIX = "/face"
ALLOWED_FORWARD_HEADERS = (
    "content-type",
    "accept",
    "accept-language",
    "authorization",
    "x-api-key",
    "x-admin-key",
    "x-request-secret",
    "idempotency-key",
    "x-request-id",
    "user-agent",
    "origin",
    "access-control-request-method",
    "access-control-request-headers",
)
HOP_BY_HOP_RESPONSE_HEADERS = ("transfer-encoding", "connection", "content-length")


def is_face_path(path: str, prefix: str = FACE_PREFIX) -> bool:
    p = (path or "").split("?", 1)[0]
    return p == prefix or p.startswith(prefix + "/")


def resolve_face_upstream(cfg: dict[str, Any]) -> str:
    return str(cfg.get("face_upstream") or "http://127.0.0.1:8095").rstrip("/")


def resolve_face_max_body(cfg: dict[str, Any]) -> int:
    return int(cfg.get("face_max_body_mb", 64)) * 1024 * 1024


def build_forward_headers(headers: Any, client_ip: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in headers.items():
        if k.lower() in ALLOWED_FORWARD_HEADERS:
            out[k] = v
    prior = headers.get("X-Forwarded-For", "") if hasattr(headers, "get") else ""
    out["X-Forwarded-For"] = (prior + ", " + client_ip).strip(", ") if prior else client_ip
    out["X-Forwarded-Proto"] = "https"
    out["X-Forwarded-Host"] = headers.get("Host", "") if hasattr(headers, "get") else ""
    return out


def probe_face_health(cfg: dict[str, Any], timeout: float = 3.0) -> dict[str, Any]:
    up = resolve_face_upstream(cfg)
    try:
        with urllib.request.urlopen(up + "/face/health", timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
            return {"ok": r.status == 200, "status": r.status, "upstream": up, "data": data}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "upstream": up, "error": repr(exc)}


def proxy_face_request(
    handler: Any,
    cfg: dict[str, Any],
    method: str,
    counters: dict[str, Any],
    log_fn: Callable[..., None],
    dbg_fn: Callable[..., None],
    timeout: float = 300.0,
) -> None:
    max_body = resolve_face_max_body(cfg)
    body = handler._read_body_limited(max_body) if method in ("POST", "PUT", "PATCH", "DELETE") else b""
    if body is None:
        return
    up = resolve_face_upstream(cfg)
    req = urllib.request.Request(up + handler.path, data=(body or None), method=method)
    client = handler.client_address[0] if getattr(handler, "client_address", None) else ""
    for k, v in build_forward_headers(handler.headers, client).items():
        req.add_header(k, v)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            handler.send_response(r.status)
            for k, v in r.headers.items():
                if k.lower() in HOP_BY_HOP_RESPONSE_HEADERS:
                    continue
                handler.send_header(k, v)
            handler.send_header("Connection", "close")
            handler.end_headers()
            while True:
                chunk = r.read1(65536)
                if not chunk:
                    break
                handler.wfile.write(chunk)
        counters["face_requests"] = counters.get("face_requests", 0) + 1
    except urllib.error.HTTPError as e:
        payload = e.read()
        handler.send_response(e.code)
        handler.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
        for k, v in e.headers.items():
            if k.lower() not in (*HOP_BY_HOP_RESPONSE_HEADERS, "content-type"):
                handler.send_header(k, v)
        handler.send_header("Content-Length", str(len(payload)))
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(payload)
    except Exception as exc:  # noqa: BLE001 - never take the LLM gateway down for /face
        log_fn(f"face proxy error {method} {handler.path.split('?')[0]}: {exc!r}")
        handler._send_json(502, {"ok": False, "error": {
            "code": "face_upstream_unavailable",
            "message": "face service is unavailable; retry shortly"}})
    finally:
        dbg_fn(f"face: {method} {handler.path.split('?')[0]} "
               f"{(time.perf_counter() - t0) * 1000:.0f}ms")
