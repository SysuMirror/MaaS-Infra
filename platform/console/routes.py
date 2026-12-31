"""HTTP route handler for /infra and /api/infra/* mounted inside rag_proxy.py."""
from __future__ import annotations

import json
import re
import secrets
import urllib.parse
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any, Callable

from console.auth import ConsoleAuth
from console.ops import ConsoleOps

def _proxy_agent(
    handler,
    method: str,
    subpath: str,
    query: str = "",
    *,
    role: str = "guest",
    owner: str = "guest:anon",
    extra_set_cookie: str | None = None,
) -> None:
    """Stream-proxy /api/infra/agent/* requests to Pi Ops Agent (:18096) with trusted RBAC headers."""
    import http.client

    target_path = "/" + subpath.lstrip("/")
    if query:
        target_path += "?" + query
    body = b""
    if method in ("POST", "PUT", "PATCH"):
        cl = int(handler.headers.get("Content-Length") or 0)
        if cl > 12 * 1024 * 1024:
            _send_json(handler, 413, {"ok": False, "error": "Request too large"})
            return
        if cl > 0:
            body = handler.rfile.read(cl)

    conn = http.client.HTTPConnection("127.0.0.1", 18096, timeout=600)
    headers_sent = False
    try:
        hdrs = {
            "Content-Type": handler.headers.get("Content-Type") or "application/json",
            "X-Infra-Role": "admin" if role == "admin" else "guest",
            "X-Infra-Owner": "admin" if role == "admin" else str(owner or "guest:anon")[:80],
        }
        if body:
            hdrs["Content-Length"] = str(len(body))
        conn.request(method, target_path, body=body if body else None, headers=hdrs)
        resp = conn.getresponse()
        ctype = resp.getheader("Content-Type") or "application/json; charset=utf-8"
        is_sse = "text/event-stream" in ctype.lower()

        if is_sse:
            # HTTP/1.1 SSE without Transfer-Encoding: chunked MUST close cleanly at EOF
            handler.close_connection = True
            handler.send_response(resp.status)
            handler.send_header("Content-Type", ctype)
            handler.send_header("Cache-Control", "no-cache, no-store")
            handler.send_header("Connection", "close")
            handler.send_header("X-Accel-Buffering", "no")
            handler.send_header("X-Frame-Options", "DENY")
            handler.send_header("X-Content-Type-Options", "nosniff")
            if extra_set_cookie:
                handler.send_header("Set-Cookie", extra_set_cookie)
            handler.end_headers()
            headers_sent = True
            while True:
                chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(1024)
                if not chunk:
                    break
                try:
                    handler.wfile.write(chunk)
                    handler.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    break
        else:
            raw = resp.read()
            handler.send_response(resp.status)
            handler.send_header("Content-Type", ctype)
            handler.send_header("Content-Length", str(len(raw)))
            handler.send_header("Cache-Control", "no-store")
            handler.send_header("X-Frame-Options", "DENY")
            handler.send_header("X-Content-Type-Options", "nosniff")
            if extra_set_cookie:
                handler.send_header("Set-Cookie", extra_set_cookie)
            handler.end_headers()
            headers_sent = True
            try:
                handler.wfile.write(raw)
                handler.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
    except Exception as e:
        if not headers_sent:
            try:
                _send_json(handler, 502, {"ok": False, "error": f"Ops Agent unreachable: {e}"})
            except Exception:
                pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


DIST_DIR = Path(__file__).resolve().parent / "dist"
ASSETS_DIR = DIST_DIR / "assets"
OMNI_DIST_DIR = DIST_DIR / "omni"
OMNI_ASSETS_DIR = OMNI_DIST_DIR / "assets"

_OMNI_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob: data:; "
    "font-src 'self' data:; "
    "connect-src 'self' ws: wss:; "
    "worker-src 'self' blob:; "
    "object-src 'none'; "
    "frame-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)
_ASSET_MIME = {
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".woff2": "font/woff2",
    ".json": "application/json; charset=utf-8",
}

_SINGLETON_AUTH: ConsoleAuth | None = None
_SINGLETON_OPS: ConsoleOps | None = None


def get_console_singletons() -> tuple[ConsoleAuth, ConsoleOps]:
    global _SINGLETON_AUTH, _SINGLETON_OPS
    if _SINGLETON_AUTH is None:
        _SINGLETON_AUTH = ConsoleAuth()
    if _SINGLETON_OPS is None:
        _SINGLETON_OPS = ConsoleOps()
    return _SINGLETON_AUTH, _SINGLETON_OPS


def start_console_telemetry(gw_snapshot_fn: Callable[[], dict[str, Any]] | None = None) -> None:
    _, ops = get_console_singletons()
    ops.attach_gateway(gw_snapshot_fn)


def _send_bytes(handler, status: int, content_type: str, body: bytes, extra_headers: dict[str, str] | None = None, cache_control: str = "no-store"):
    try:
        handler.send_response(status)
        handler.send_header("Content-Type", content_type)
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Cache-Control", cache_control)
        handler.send_header("X-Frame-Options", "DENY")
        handler.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra_headers or {}).items():
            handler.send_header(k, v)
        handler.end_headers()
        if getattr(handler, "command", "GET") != "HEAD":
            handler.wfile.write(body)
    except (BrokenPipeError, ConnectionResetError):
        pass


def _send_json(handler, status: int, obj: Any, extra_headers: dict[str, str] | None = None):
    raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    _send_bytes(handler, status, "application/json; charset=utf-8", raw, extra_headers=extra_headers)


def _read_json_body(handler, max_bytes: int = 1024 * 1024) -> dict[str, Any]:
    cl = int(handler.headers.get("Content-Length") or 0)
    if cl <= 0:
        return {}
    if cl > max_bytes:
        raise ValueError("Request body too large")
    raw = handler.rfile.read(cl)
    if not raw:
        return {}
    obj = json.loads(raw.decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("JSON body must be an object")
    return obj


def _client_ip(handler) -> str:
    xff = handler.headers.get("X-Forwarded-For") or ""
    if xff:
        return xff.split(",")[0].strip()
    ca = getattr(handler, "client_address", None)
    return ca[0] if ca else "unknown"


def _sso_public(claims: dict[str, Any] | None) -> dict[str, Any] | None:
    if not claims or not isinstance(claims, dict):
        return None
    return {
        "id": str(claims.get("sub") or ""),
        "name": str(claims.get("name") or ""),
        "avatar": str(claims.get("avatar") or ""),
    }



_PUBLIC_READONLY_GET_PATHS = {
    "/api/infra/overview",
    "/api/infra/timeseries",
    "/api/infra/infer/analytics",
    "/api/infra/tokens",
    "/api/infra/infer/requests",
    "/api/infra/routing",
    "/api/infra/benchmarks",
    "/api/infra/storage",
    "/api/infra/releases",
    "/api/infra/search/stats",
}


def _is_public_readonly_get(method: str, path: str) -> bool:
    if method != "GET":
        return False
    if path in _PUBLIC_READONLY_GET_PATHS:
        return True
    if path.startswith("/api/infra/benchmarks/"):
        return True
    return False


def _sanitize_request_row(r: dict) -> dict:
    keep = (
        "ts", "iso", "model", "http_status", "state", "finish_reason",
        "ttft_ms", "decode_tok_s", "prompt_tokens", "completion_tokens",
        "cached_tokens", "total_ms", "is_stream", "has_image",
    )
    return {k: r.get(k) for k in keep if k in r}


def _sanitize_overview_public(d: dict) -> dict:
    out = dict(d)
    out["active_jobs"] = []
    if isinstance(out.get("recent_requests"), list):
        out["recent_requests"] = [_sanitize_request_row(r) for r in out["recent_requests"] if isinstance(r, dict)]
    if isinstance(out.get("gpus"), list):
        clean_gpus = []
        for g in out["gpus"]:
            if not isinstance(g, dict):
                continue
            gg = dict(g)
            if isinstance(gg.get("processes"), list):
                gg["processes"] = [
                    {
                        "pid": "-" if p.get("scope") != "local" else p.get("pid"),
                        "name": p.get("name") or "compute",
                        "scope": p.get("scope") or "local",
                        "mem_mib": p.get("mem_mib", 0),
                    }
                    for p in gg["processes"]
                    if isinstance(p, dict)
                ]
            clean_gpus.append(gg)
        out["gpus"] = clean_gpus
    return out


def _sanitize_requests_public(d: dict) -> dict:
    out = dict(d)
    if isinstance(out.get("items"), list):
        out["items"] = [_sanitize_request_row(r) for r in out["items"] if isinstance(r, dict)]
    return out


def _mask_upstream_url(url: str) -> str:
    u = str(url or "")
    if "127.0.0.1" in u or "localhost" in u:
        return "本机推理引擎"
    if "spark" in u.lower() or "gb10" in u.lower():
        return "远端 Spark 节点"
    if ".svc.cluster.local" in u:
        return "集群内部服务"
    return "受管推理节点"


_GUEST_COOKIE_NAME = "infra_guest_sid"
_GUEST_COOKIE_RE = re.compile(r"^[a-f0-9]{24}$")


def _resolve_guest_owner(handler, oauth_claims: dict[str, Any] | None) -> tuple[str, str | None]:
    """Return isolated (owner_key, optional_set_cookie_header) for non-admin Agent visitors."""
    if oauth_claims and isinstance(oauth_claims, dict) and oauth_claims.get("sub"):
        sub = re.sub(r"[^a-zA-Z0-9_.-]", "", str(oauth_claims.get("sub")))[:48]
        if sub:
            return f"sso:{sub}", None
    raw_cookie = handler.headers.get("Cookie") or ""
    if raw_cookie:
        c = SimpleCookie()
        try:
            c.load(raw_cookie)
            m = c.get(_GUEST_COOKIE_NAME)
            if m and _GUEST_COOKIE_RE.match(m.value):
                return f"guest:{m.value}", None
        except Exception:
            pass
    sid = secrets.token_hex(12)
    is_https = (handler.headers.get("X-Forwarded-Proto") or "").lower() == "https"
    parts = [
        f"{_GUEST_COOKIE_NAME}={sid}",
        "Path=/api/infra/agent",
        "HttpOnly",
        "SameSite=Lax",
        "Max-Age=604800",
    ]
    if is_https:
        parts.append("Secure")
    return f"guest:{sid}", "; ".join(parts)


def _sanitize_storage_public(d: dict) -> dict:
    """Strip raw server filesystem paths from storage telemetry for public/guest callers."""
    out = dict(d)
    if isinstance(out.get("dirs"), list):
        out["dirs"] = [
            {k: v for k, v in item.items() if k != "path"}
            for item in out["dirs"]
            if isinstance(item, dict)
        ]
    if isinstance(out.get("disks"), list):
        out["disks"] = [
            {k: v for k, v in item.items() if k != "device"}
            for item in out["disks"]
            if isinstance(item, dict)
        ]
    return out


def _sanitize_routing_public(d: dict) -> dict:
    out = dict(d)
    if isinstance(out.get("model_routes"), dict):
        out["model_routes"] = {k: _mask_upstream_url(v) for k, v in out["model_routes"].items()}
    if isinstance(out.get("endpoints"), list):
        out["endpoints"] = [
            {k: v for k, v in ep.items() if k not in ("url", "target", "host", "ip")}
            for ep in out["endpoints"]
            if isinstance(ep, dict)
        ]
    return out


def is_infra_path(path: str) -> bool:
    p = path.split("?", 1)[0]
    return (
        p == "/infra"
        or p.startswith("/infra/")
        or p.startswith("/api/infra/")
        or p == "/omni"
        or p.startswith("/omni/")
    )


def _serve_omni(handler, method: str, path: str) -> bool:
    """Serve the MiniCPM-o Omni Lab SPA (dist/omni) with its own relaxed-media CSP."""
    if path in ("/omni", "/omni/"):
        if method not in ("GET", "HEAD"):
            _send_json(handler, 405, {"ok": False, "error": "Method not allowed"})
            return True
        index_html = OMNI_DIST_DIR / "index.html"
        if not index_html.is_file():
            _send_json(handler, 500, {"ok": False, "error": "dist/omni/index.html missing; run npm run build in platform/console/web"})
            return True
        _send_bytes(
            handler,
            200,
            "text/html; charset=utf-8",
            index_html.read_bytes(),
            extra_headers={
                "Content-Security-Policy": _OMNI_CSP,
                "Referrer-Policy": "no-referrer",
            },
            cache_control="no-store",
        )
        return True

    if path.startswith("/omni/assets/"):
        if method not in ("GET", "HEAD"):
            _send_json(handler, 405, {"ok": False, "error": "Method not allowed"})
            return True
        rel = urllib.parse.unquote(path[len("/omni/assets/"):])
        if not rel or "/" in rel or "\\" in rel or ".." in rel or "\x00" in rel:
            _send_json(handler, 400, {"ok": False, "error": "Invalid asset path"})
            return True
        assets_root = OMNI_ASSETS_DIR.resolve()
        target = (assets_root / rel).resolve()
        if target.parent != assets_root:
            _send_json(handler, 400, {"ok": False, "error": "Invalid asset path"})
            return True
        if not target.is_file():
            _send_json(handler, 404, {"ok": False, "error": "Asset not found"})
            return True
        mime = _ASSET_MIME.get(target.suffix.lower(), "application/octet-stream")
        _send_bytes(handler, 200, mime, target.read_bytes(), cache_control="public, max-age=31536000, immutable")
        return True

    if path.startswith("/omni/"):
        _send_json(handler, 404, {"ok": False, "error": "Not found"})
        return True
    return False


def handle_infra_request(
    handler,
    method: str,
    raw_path: str,
    gw_snapshot_fn: Callable[[], dict[str, Any]] | None = None,
    oauth_session_fn: Callable[[], dict[str, Any] | None] | None = None,
    concurrency_fn: Callable[[], dict[str, Any]] | None = None,
    gov_control: dict[str, Callable[..., Any]] | None = None,
    auth: ConsoleAuth | None = None,
    ops: ConsoleOps | None = None,
) -> bool:
    """Handle /infra and /api/infra/*. Returns True if handled."""
    parsed = urllib.parse.urlsplit(raw_path)
    path = parsed.path
    if not is_infra_path(path):
        return False

    if path == "/omni" or path.startswith("/omni/"):
        return _serve_omni(handler, method, path)

    if auth is None or ops is None:
        a0, o0 = get_console_singletons()
        auth = auth or a0
        ops = ops or o0

    if gw_snapshot_fn is not None:
        ops.attach_gateway(gw_snapshot_fn)

    oauth_claims = oauth_session_fn() if oauth_session_fn else None

    # Serve Vue 3 + Vite SPA shell (dist/index.html)
    if path in ("/infra", "/infra/"):
        if method not in ("GET", "HEAD"):
            _send_json(handler, 405, {"ok": False, "error": "Method not allowed"})
            return True
        index_html = DIST_DIR / "index.html"
        if not index_html.is_file():
            _send_json(handler, 500, {"ok": False, "error": "dist/index.html missing; run npm run build in platform/console/web"})
            return True
        _send_bytes(
            handler,
            200,
            "text/html; charset=utf-8",
            index_html.read_bytes(),
            extra_headers={
                "Content-Security-Policy": (
                    "default-src 'self'; "
                    "script-src 'self'; "
                    "style-src 'self' 'unsafe-inline'; "
                    "img-src 'self' data: blob:; "
                    "font-src 'self' data:; "
                    "connect-src 'self'; "
                    "object-src 'none'; "
                    "frame-src 'none'; "
                    "base-uri 'self'; "
                    "form-action 'self'; "
                    "frame-ancestors 'none'"
                ),
                "Referrer-Policy": "no-referrer",
            },
            cache_control="no-store",
        )
        return True

    # Serve fingerprinted Vite static assets (dist/assets/*)
    if path.startswith("/infra/assets/"):
        if method not in ("GET", "HEAD"):
            _send_json(handler, 405, {"ok": False, "error": "Method not allowed"})
            return True
        rel = urllib.parse.unquote(path[len("/infra/assets/"):])
        if not rel or "/" in rel or "\\" in rel or ".." in rel or "\x00" in rel:
            _send_json(handler, 400, {"ok": False, "error": "Invalid asset path"})
            return True
        assets_root = ASSETS_DIR.resolve()
        target = (assets_root / rel).resolve()
        if target.parent != assets_root:
            _send_json(handler, 400, {"ok": False, "error": "Invalid asset path"})
            return True
        if not target.is_file():
            _send_json(handler, 404, {"ok": False, "error": "Asset not found"})
            return True
        mime = _ASSET_MIME.get(target.suffix.lower(), "application/octet-stream")
        _send_bytes(
            handler, 200, mime, target.read_bytes(),
            cache_control="public, max-age=31536000, immutable",
        )
        return True

    if path.startswith("/infra/"):
        _send_json(handler, 404, {"ok": False, "error": "Not found"})
        return True

    # Auth status (RBAC: admin / user / guest)
    if path == "/api/infra/me" and method == "GET":
        ok, actor = auth.check_request(handler.headers, oauth_claims=oauth_claims)
        role = "admin" if ok else ("user" if oauth_claims else "guest")
        pub_actor = actor if ok else (str(oauth_claims.get("name") or "user") if oauth_claims else "guest")
        _send_json(handler, 200, {
            "ok": True,
            "authenticated": ok,
            "is_admin": ok,
            "role": role,
            "can_write": ok,
            "public_readonly": True,
            "actor": pub_actor,
            "sso_user": _sso_public(oauth_claims),
            "sso_is_admin": auth.is_admin_claims(oauth_claims),
        })
        return True

    if path == "/api/infra/login" and method == "POST":
        ip = _client_ip(handler)
        if not auth.check_rate_limit(ip):
            _send_json(handler, 429, {"ok": False, "error": "Too many failed attempts; retry in 60s"})
            return True
        try:
            body = _read_json_body(handler)
        except Exception as e:
            _send_json(handler, 400, {"ok": False, "error": str(e)})
            return True
        tok = body.get("token", "")
        if not auth.verify_token(tok):
            auth.record_fail(ip)
            _send_json(handler, 401, {"ok": False, "error": "Invalid admin token"})
            return True
        auth.clear_fails(ip)

        bound = False
        if body.get("bind_sso") and oauth_claims and oauth_claims.get("sub"):
            auth.add_admin(
                str(oauth_claims.get("sub")),
                name=str(oauth_claims.get("name") or ""),
                added_by="self-bind-token",
            )
            try:
                ops.write_audit(
                    "admin.bind_sso",
                    {"sub": str(oauth_claims.get("sub")), "name": str(oauth_claims.get("name") or "")},
                    True, "bound via admin token", actor="self-bind",
                )
            except Exception:
                pass
            bound = True

        is_https = (handler.headers.get("X-Forwarded-Proto") or "").lower() == "https"
        _send_json(
            handler, 200,
            {"ok": True, "authenticated": True, "actor": "admin-session", "bound_sso": bound},
            extra_headers={"Set-Cookie": auth.make_set_cookie_header(secure=is_https)},
        )
        return True

    if path == "/api/infra/logout" and method == "POST":
        _send_json(
            handler, 200, {"ok": True},
            extra_headers={"Set-Cookie": auth.make_clear_cookie_header()},
        )
        return True

    # Tiered RBAC gate:
    # - /api/infra/agent/* is available to both Admin (full 13-tool SRE mode) and Guest (strict 6-tool sanitized read-only
    #   mode with per-visitor session isolation), EXCEPT /confirm which is strictly Admin-only.
    # - Other endpoints: guests may access sanitized public read-only showcase GETs; sensitive GETs & all mutations require Admin.
    is_admin, actor = auth.check_request(handler.headers, oauth_claims=oauth_claims)
    if path == "/api/infra/agent" or path.startswith("/api/infra/agent/"):
        sub = path[len("/api/infra/agent"):] or "/health"
        if not is_admin and re.match(r"^/sessions/[a-zA-Z0-9_-]+/confirm$", sub):
            _send_json(handler, 403, {"ok": False, "error": "Admin permission required"})
            return True
        if is_admin:
            _proxy_agent(handler, method, sub, query=parsed.query, role="admin", owner="admin")
        else:
            guest_owner, set_ck = _resolve_guest_owner(handler, oauth_claims)
            _proxy_agent(
                handler, method, sub, query=parsed.query,
                role="guest", owner=guest_owner, extra_set_cookie=set_ck,
            )
        return True

    # Standalone Hybrid Search Mid-Platform API (/api/infra/search/*)
    # - /stats (GET), /query (POST), /fetch (POST): available to both Admin and Guest/Agent (SSRF + SafeSearch locked)
    # - /ingest (POST), /cache/clear (POST): strictly Admin-only
    if path.startswith("/api/infra/search/"):
        from search.engine import get_search_engine
        eng = get_search_engine()
        try:
            if path.startswith("/api/infra/search/go/") and method in ("GET", "HEAD"):
                doc_id = path[len("/api/infra/search/go/"):].strip()
                hit = eng.resolve_click(doc_id)
                if not hit:
                    _send_json(handler, 404, {"ok": False, "error": "Unknown or unregistered redirect ID"})
                    return True
                _send_bytes(
                    handler,
                    302,
                    "text/plain; charset=utf-8",
                    b"",
                    extra_headers={
                        "Location": hit["url"],
                        "Referrer-Policy": "no-referrer",
                    },
                    cache_control="no-store",
                )
                return True
            if path == "/api/infra/search/stats" and method == "GET":
                if not is_admin:
                    _send_json(handler, 403, {"ok": False, "error": "Admin permission required"})
                    return True
                _send_json(handler, 200, {"ok": True, "data": eng.get_stats(public=False)})
                return True
            if path == "/api/infra/search/query" and method == "POST":
                _remote_ip = (getattr(handler, "client_address", ("",))[0] or "").strip()
                _has_xff = bool((handler.headers.get("X-Forwarded-For") or "").strip())
                _is_loopback = _remote_ip in ("127.0.0.1", "::1") and not _has_xff
                if not is_admin and not _is_loopback:
                    _send_json(handler, 401, {"ok": False, "code": "AUTH_REQUIRED", "error": "Authentication required"})
                    return True
                body = _read_json_body(handler)
                mode = str(body.get("mode") or "hybrid")
                cnt = int(body.get("count") or 5)
                queries = body.get("queries")
                if isinstance(queries, list) and queries:
                    data = eng.search_batch(queries, count_per_query=cnt, mode=mode)
                    q_log = " ; ".join(str(x) for x in queries[:3])
                else:
                    provs = body.get("providers") if isinstance(body.get("providers"), list) else None
                    q_log = str(body.get("query") or "")
                    data = eng.search(q_log, count=cnt, mode=mode, providers=provs)
                try:
                    eng.store.log_audit(
                        channel="infra_agent",
                        method="query",
                        tool_name="web_search",
                        client_name="infra-console",
                        user_agent=str(handler.headers.get("User-Agent") or ""),
                        caller_ip=(handler.headers.get("X-Forwarded-For") or "").split(",")[0].strip() or (getattr(handler, "client_address", ("",))[0]),
                        query_text=q_log,
                        result_count=int(data.get("count") or 0),
                        status="ok",
                        latency_ms=int(data.get("elapsed_ms") or 0),
                    )
                except Exception:
                    pass
                _send_json(handler, 200, {"ok": True, "data": data})
                return True
            if path == "/api/infra/search/fetch" and method == "POST":
                _remote_ip = (getattr(handler, "client_address", ("",))[0] or "").strip()
                _has_xff = bool((handler.headers.get("X-Forwarded-For") or "").strip())
                _is_loopback = _remote_ip in ("127.0.0.1", "::1") and not _has_xff
                if not is_admin and not _is_loopback:
                    _send_json(handler, 401, {"ok": False, "code": "AUTH_REQUIRED", "error": "Authentication required"})
                    return True
                body = _read_json_body(handler)
                max_c = int(body.get("max_chars") or 6000)
                urls = body.get("urls")
                if isinstance(urls, list) and urls:
                    data = eng.fetch_batch(urls, max_chars_per_page=max_c)
                    u_log = " ; ".join(str(x) for x in urls[:3])
                else:
                    u_log = str(body.get("url") or "")
                    data = eng.fetch_url(u_log, max_chars=max_c, force_refresh=bool(body.get("force_refresh")))
                try:
                    eng.store.log_audit(
                        channel="infra_agent",
                        method="fetch",
                        tool_name="web_fetch",
                        client_name="infra-console",
                        user_agent=str(handler.headers.get("User-Agent") or ""),
                        caller_ip=(handler.headers.get("X-Forwarded-For") or "").split(",")[0].strip() or (getattr(handler, "client_address", ("",))[0]),
                        query_text=u_log,
                        result_count=1,
                        status="ok",
                    )
                except Exception:
                    pass
                _send_json(handler, 200, {"ok": True, "data": data})
                return True
            if not is_admin:
                _send_json(handler, 403, {"ok": False, "error": "Admin permission required"})
                return True
            if path == "/api/infra/search/hotlist" and method == "GET":
                _send_json(handler, 200, {"ok": True, "data": eng.hotlist.get_admin_state()})
                return True
            if path == "/api/infra/search/hotlist/refresh" and method == "POST":
                _send_json(handler, 200, {"ok": True, "data": eng.hotlist.refresh_now(use_llm=True)})
                return True
            if path == "/api/infra/search/audit" and method == "GET":
                ch = (qs.get("channel") or [""])[0]
                qf = (qs.get("q") or [""])[0]
                lim = min(200, max(1, int((qs.get("limit") or ["60"])[0])))
                _send_json(handler, 200, {"ok": True, "data": eng.store.query_audit(channel=ch, q=qf, limit=lim)})
                return True
            if path == "/api/infra/search/ingest" and method == "POST":
                body = _read_json_body(handler)
                res = eng.ingest_url(str(body.get("url") or ""))
                _send_json(handler, 200, {"ok": True, "data": res})
                return True
            if path == "/api/infra/search/cache/clear" and method == "POST":
                cleared = eng.store.clear_query_cache()
                _send_json(handler, 200, {"ok": True, "data": {"cleared": cleared}})
                return True
            _send_json(handler, 404, {"ok": False, "error": f"Unknown search endpoint: {path}"})
            return True
        except ValueError as ve:
            _send_json(handler, 400, {"ok": False, "error": str(ve)})
            return True
        except Exception as e:
            _send_json(handler, 502, {"ok": False, "error": str(e)})
            return True

    if not is_admin and not _is_public_readonly_get(method, path):
        _send_json(handler, 403, {"ok": False, "error": "Admin permission required"})
        return True

    qs = urllib.parse.parse_qs(parsed.query)
    try:
        if method == "GET":
            if path == "/api/infra/overview":
                snap = gw_snapshot_fn() if gw_snapshot_fn else {}
                conc = concurrency_fn() if concurrency_fn else {}
                gov = gov_control["get"]() if (gov_control and "get" in gov_control) else {}
                ov_data = ops.get_overview(snap, conc, gov)
                if not is_admin:
                    ov_data = _sanitize_overview_public(ov_data)
                _send_json(handler, 200, {"ok": True, "data": ov_data})
                return True
            if path == "/api/infra/infer/analytics":
                rng = (qs.get("range") or ["24h"])[0]
                _send_json(handler, 200, {"ok": True, "data": ops.get_infer_analytics(rng)})
                return True

            if path == "/api/infra/tokens":
                data = ops.get_token_ledger(
                    period=(qs.get("period") or [""])[0],
                    date_from=(qs.get("from") or [""])[0],
                    date_to=(qs.get("to") or [""])[0],
                    model=(qs.get("model") or [""])[0],
                )
                _send_json(handler, 200, {"ok": True, "data": data})
                return True

            if path == "/api/infra/infer/requests":
                q_s = (qs.get("q") or [""])[0]
                mdl = (qs.get("model") or [""])[0]
                errs = (qs.get("errors_only") or ["0"])[0] in ("1", "true", "yes")
                lim = int((qs.get("limit") or ["40"])[0])
                off = int((qs.get("offset") or ["0"])[0])
                rq_data = ops.query_infer_requests(q=q_s if is_admin else "", model=mdl, errors_only=errs, limit=min(lim, 40), offset=off)
                if not is_admin:
                    rq_data = _sanitize_requests_public(rq_data)
                _send_json(handler, 200, {"ok": True, "data": rq_data})
                return True

            if path.startswith("/api/infra/infer/requests/"):
                rid = urllib.parse.unquote(path[len("/api/infra/infer/requests/"):])
                det = ops.get_infer_request_detail(rid)
                if not det:
                    _send_json(handler, 404, {"ok": False, "error": f"Request {rid} not found"})
                else:
                    _send_json(handler, 200, {"ok": True, "data": det})
                return True

            if path == "/api/infra/routing":
                rt_data = ops.get_routing_topology()
                if not is_admin:
                    rt_data = _sanitize_routing_public(rt_data)
                _send_json(handler, 200, {"ok": True, "data": rt_data})
                return True

            if path == "/api/infra/timeseries":
                _send_json(handler, 200, {"ok": True, "data": ops.get_timeseries()})
                return True
            if path == "/api/infra/storage":
                force = is_admin and ((qs.get("force") or ["0"])[0] == "1")
                st_data = ops.get_storage(force=force)
                if not is_admin:
                    st_data = _sanitize_storage_public(st_data)
                _send_json(handler, 200, {"ok": True, "data": st_data})
                return True
            if path == "/api/infra/releases":
                _send_json(handler, 200, {"ok": True, "data": ops.list_releases()})
                return True
            if path == "/api/infra/config":
                _send_json(handler, 200, {"ok": True, "data": ops.get_config()})
                return True
            if path == "/api/infra/admins":
                _send_json(handler, 200, {"ok": True, "data": auth.list_admins()})
                return True
            if path == "/api/infra/logs":
                source = (qs.get("source") or ["strata-llm"])[0]
                lines = int((qs.get("lines") or ["200"])[0])
                q = (qs.get("q") or [""])[0]
                _send_json(handler, 200, {"ok": True, "data": ops.tail_log(source, lines=lines, query=q)})
                return True
            if path == "/api/infra/logs/download":
                source = (qs.get("source") or ["strata-llm"])[0]
                lines = int((qs.get("lines") or ["1000"])[0])
                q = (qs.get("q") or [""])[0]
                res = ops.tail_log(source, lines=lines, query=q)
                raw = ("\n".join(res.get("lines") or []) + "\n").encode("utf-8")
                _send_bytes(
                    handler, 200, "text/plain; charset=utf-8", raw,
                    extra_headers={"Content-Disposition": f'attachment; filename="{source}.log"'},
                )
                return True
            if path == "/api/infra/benchmarks":
                _send_json(handler, 200, {"ok": True, "data": ops.list_benchmarks()})
                return True
            if path == "/api/infra/test/presets":
                _send_json(handler, 200, {"ok": True, "data": ops.test_runner.presets()})
                return True
            if path == "/api/infra/test/runs":
                lim = int((qs.get("limit") or ["20"])[0])
                _send_json(handler, 200, {"ok": True, "data": ops.test_runner.list_runs(limit=lim)})
                return True
            if path.startswith("/api/infra/test/runs/"):
                rid = urllib.parse.unquote(path[len("/api/infra/test/runs/"):]).strip("/")
                rec = ops.test_runner.get(rid) if rid else None
                if not rec:
                    _send_json(handler, 404, {"ok": False, "error": "Test run not found"})
                else:
                    _send_json(handler, 200, {"ok": True, "data": rec})
                return True
            if path.startswith("/api/infra/benchmarks/"):
                name = path[len("/api/infra/benchmarks/"):]
                _send_json(handler, 200, {"ok": True, "data": ops.read_benchmark(name)})
                return True
            if path == "/api/infra/audit":
                limit = int((qs.get("limit") or ["50"])[0])
                _send_json(handler, 200, {"ok": True, "data": ops.list_audit(limit=limit)})
                return True
            if path == "/api/infra/jobs":
                _send_json(handler, 200, {"ok": True, "data": ops.jobs.list_all(30)})
                return True
            if path.startswith("/api/infra/jobs/"):
                jid = path[len("/api/infra/jobs/"):]
                j = ops.jobs.get(jid)
                if not j:
                    _send_json(handler, 404, {"ok": False, "error": "Job not found"})
                else:
                    _send_json(handler, 200, {"ok": True, "data": j})
                return True

        elif method == "POST":
            body = _read_json_body(handler)
            if path == "/api/infra/governance/gateway":
                if not gov_control or "update" not in gov_control:
                    raise ValueError("Gateway live governance controller unavailable")
                res = gov_control["update"](body)
                ops.write_audit("governance.gateway", body, True, json.dumps(res, ensure_ascii=False)[:240], actor=actor)
                _send_json(handler, 200, {"ok": True, "data": res})
                return True
            if path == "/api/infra/governance/cleanup":
                target = str(body.get("target", "")).strip()
                res = ops.run_cleanup(target, actor=actor)
                _send_json(handler, 200, {"ok": True, "data": res})
                return True
            if path == "/api/infra/alerts/thresholds":
                th = ops.telemetry.save_thresholds(body.get("thresholds") or body)
                ops.write_audit("governance.alerts", th, True, "updated thresholds", actor=actor)
                _send_json(handler, 200, {"ok": True, "data": th})
                return True
            if path == "/api/infra/admins":
                sub = str(body.get("sub", "")).strip()
                name = str(body.get("name", "")).strip()
                admins = auth.add_admin(sub, name=name, added_by=actor)
                ops.write_audit("admin.add", {"sub": sub, "name": name}, True, "", actor=actor)
                _send_json(handler, 200, {"ok": True, "data": admins})
                return True
            if path == "/api/infra/admins/remove":
                sub = str(body.get("sub", "")).strip()
                admins = auth.remove_admin(sub)
                ops.write_audit("admin.remove", {"sub": sub}, True, "", actor=actor)
                _send_json(handler, 200, {"ok": True, "data": admins})
                return True
            if path == "/api/infra/gpu/llm":
                gpus = body.get("gpus")
                if not isinstance(gpus, list) or not gpus:
                    raise ValueError("gpus must be a non-empty list of GPU indices")
                res = ops.submit_gpu_llm([int(x) for x in gpus], bool(body.get("dry_run", False)), actor)
                _send_json(handler, 200, {"ok": True, "data": res})
                return True
            if path == "/api/infra/gpu/face":
                target = str(body.get("gpu", "")).strip()
                res = ops.submit_gpu_face(target, bool(body.get("dry_run", False)), actor)
                _send_json(handler, 200, {"ok": True, "data": res})
                return True
            if path == "/api/infra/gpu/release":
                gpu_idx = int(body["gpu"])
                ff = str(body.get("face_fallback", "cpu"))
                lf = body.get("llm_fallback")
                res = ops.submit_gpu_release(gpu_idx, ff, lf, bool(body.get("dry_run", False)), actor)
                _send_json(handler, 200, {"ok": True, "data": res})
                return True
            if path == "/api/infra/service":
                res = ops.submit_service_action(str(body.get("name", "")), str(body.get("action", "")), actor)
                _send_json(handler, 200, {"ok": True, "data": res})
                return True
            if path == "/api/infra/llm/unload":
                _send_json(handler, 200, {"ok": True, "data": ops.submit_llm_power("unload", actor)})
                return True
            if path == "/api/infra/llm/load":
                _send_json(handler, 200, {"ok": True, "data": ops.submit_llm_power("load", actor)})
                return True
            if path == "/api/infra/release/switch":
                res = ops.submit_release_switch(str(body.get("version", "")), bool(body.get("dry_run", False)), actor)
                _send_json(handler, 200, {"ok": True, "data": res})
                return True
            if path == "/api/infra/config/env":
                res = ops.update_llm_env(body.get("updates") or {}, bool(body.get("dry_run", True)), actor)
                _send_json(handler, 200, {"ok": True, "data": res})
                return True
            if path == "/api/infra/diag":
                res = ops.submit_diagnostic(str(body.get("kind", "")), actor)
                _send_json(handler, 200, {"ok": True, "data": res})
                return True
            if path == "/api/infra/test/runs":
                preset_id = str(body.get("preset_id") or body.get("preset") or "").strip()
                cfg_in = body.get("config") if isinstance(body.get("config"), dict) else body
                rec = ops.test_runner.start(preset_id, cfg_in, actor=actor)
                ops.write_audit(
                    "test.run_start",
                    {"preset_id": preset_id, "config": rec.get("config"), "run_id": rec.get("id")},
                    True, "", actor=actor,
                )
                _send_json(handler, 200, {"ok": True, "data": rec})
                return True
            if path.startswith("/api/infra/test/runs/") and path.endswith("/cancel"):
                rid = urllib.parse.unquote(path[len("/api/infra/test/runs/"):-len("/cancel")]).strip("/")
                rec = ops.test_runner.cancel(rid) if rid else None
                if not rec:
                    _send_json(handler, 404, {"ok": False, "error": "Test run not found"})
                else:
                    ops.write_audit("test.run_cancel", {"run_id": rid}, True, "", actor=actor)
                    _send_json(handler, 200, {"ok": True, "data": rec})
                return True

        _send_json(handler, 404, {"ok": False, "error": f"Unknown /api/infra route: {method} {path}"})
        return True
    except (BrokenPipeError, ConnectionResetError):
        return True
    except FileNotFoundError as e:
        _send_json(handler, 404, {"ok": False, "error": f"Not found: {e}"})
        return True
    except (ValueError, KeyError) as e:
        _send_json(handler, 400, {"ok": False, "error": str(e)})
        return True
    except Exception as e:
        _send_json(handler, 500, {"ok": False, "error": str(e)})
        return True
