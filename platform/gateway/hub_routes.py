"""Workspace, tool, and inference-record HTTP route handlers.

Extracted from rag-proxy/rag_proxy.py Handler._hub_route / _tool_get / _infer_get.
"""
from __future__ import annotations

import base64
import json
import shutil
import time
import uuid


_BINARY_MIMES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".xls": "application/vnd.ms-excel",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".zip": "application/zip",
    ".gz": "application/gzip",
}
_BINARY_EXTS = frozenset(_BINARY_MIMES) | {".bin"}


def handle_hub_route(handler, method: str, deps) -> None:
    """Handle /workspace/* and /tool/* endpoints."""
    # 图片直链：<img> 不带 Authorization，用带过期的签名代替登录态（其余端点照常要用户）
    if method == "GET" and handler.path.split("?")[0] == "/workspace/image":
        q0 = handler._query()
        try:
            exp = int(q0.get("exp") or 0)
        except ValueError:
            exp = 0
        uid0, name0 = q0.get("uid") or "", q0.get("name") or ""
        if exp > time.time() and uid0 and name0 and q0.get("sig") == deps._ws_img_sig(uid0, name0, exp):
            try:
                g = deps._ws_root() / deps._ws_safe(uid0) / "images" / deps._ws_safe(name0)
            except ValueError:
                g = None
            payload = g.read_bytes() if (g is not None and g.exists()) else None
            if payload is None:
                handler._send_json(404, {"error": {"message": "没有这张图"}})
                return
            handler.send_response(200)
            handler.send_header("Content-Type", "image/png")
            handler.send_header("Content-Length", str(len(payload)))
            handler.send_header("Cache-Control", "private, max-age=86400")
            handler.end_headers()
            handler.wfile.write(payload)
            return

    if not handler._require_user():
        return
    uid = handler._ws_uid()
    path = handler.path.split("?")[0]
    q = handler._query()
    try:
        if method == "GET":
            if path == "/workspace":
                handler._send_json(200, deps.ws_meta(uid))
                return
            if path == "/workspace/envs":
                handler._send_json(
                    200,
                    {"envs": [{k: e.get(k) for k in ("id", "label", "note", "ext", "compile", "lab")}
                              for e in deps.SANDBOX["envs"]]},
                )
                return
            if path == "/workspace/kb":
                handler._send_json(200, deps.kb_list(uid))
                return
            if path == "/workspace/job":
                handler._send_json(200, deps.job_status(uid, q.get("id") or "", int(q.get("offset") or 0)))
                return
            if path == "/workspace/jobs":
                handler._send_json(200, {"jobs": deps.job_list(uid)})
                return
            if path == "/workspace/search":
                handler._send_json(200, {"q": q.get("q") or "", "hits": deps.ws_search(uid, q.get("q") or "")})
                return
            if path == "/workspace/tree":
                handler._send_json(200, {"user": uid, "entries": deps.ws_tree(uid)})
                return
            if path == "/workspace/file":
                f = deps.ws_path(uid, q.get("path") or "")
                if not f.is_file():
                    handler._send_json(404, {"error": {"message": "没有这个文件"}})
                    return
                raw = f.read_bytes()
                ext = f.suffix.lower()
                if ext in _BINARY_EXTS:
                    mime = _BINARY_MIMES.get(ext, "application/octet-stream")
                    handler._send_json(
                        200,
                        {"path": q.get("path"), "mime": mime, "b64": base64.b64encode(raw).decode()},
                    )
                else:
                    handler._send_json(200, {"path": q.get("path"), "text": raw.decode("utf-8", "replace")})
                return
            if path == "/tool/status":
                handler._tool_get(path)
                return
            if path == "/workspace/skill":
                f = deps.ws_dir(uid) / "skills" / deps._ws_safe(q.get("name") or "")
                if not f.exists():
                    handler._send_json(404, {"error": {"message": "没有这个 skill"}})
                    return
                handler._send_json(200, {"name": f.stem, "content": f.read_text(encoding="utf-8", errors="replace")})
                return
            if path == "/workspace/image":
                f = deps.ws_dir(uid) / "images" / deps._ws_safe(q.get("name") or "")
                if not f.exists():
                    handler._send_json(404, {"error": {"message": "没有这张图"}})
                    return
                payload = f.read_bytes()
                handler.send_response(200)
                handler.send_header("Content-Type", "image/png")
                handler.send_header("Content-Length", str(len(payload)))
                handler.send_header("Cache-Control", "private, max-age=86400")
                handler.end_headers()
                handler.wfile.write(payload)
                return
            handler._send_json(404, {"error": {"message": "未知的工作空间端点"}})
            return

        body = handler._hub_body()

        if method == "POST":
            if path == "/workspace/skill":
                name = deps._ws_safe(body.get("name") or "")
                content = str(body.get("content") or "")
                if len(content) > deps._SKILL_MAX:
                    handler._send_json(413, {"error": {"message": f"skill 超过 {deps._SKILL_MAX} 字节"}})
                    return
                if name.endswith(".md"):
                    name = name[:-3]
                f = deps.ws_dir(uid) / "skills" / (name + ".md")
                with deps.WS_LOCK:
                    f.write_text(content, encoding="utf-8")
                handler._send_json(200, {"ok": True, "name": name})
                return
            if path == "/workspace/run":
                handler._send_json(
                    200,
                    deps.run_code(
                        uid, str(body.get("env") or "python"), str(body.get("code") or ""),
                        float(body.get("timeout") or 30), files=body.get("files"),
                        stdin=str(body.get("stdin") or ""),
                        in_place=bool(body.get("in_place")),
                        cwd_rel=body.get("cwd") or None,
                        force=bool(body.get("force")),
                    ),
                )
                return
            if path == "/workspace/lab":
                d = deps.ensure_lab(uid, force=bool(body.get("reset")), backup=bool(body.get("backup", True)))
                handler._send_json(200, {"ok": True, "dir": deps.lab_cfg()["dirname"], "path": str(d)})
                return
            if path == "/workspace/kb":
                handler._send_json(
                    200,
                    deps.kb_add(
                        uid, str(body.get("name") or ""),
                        text=body.get("text"), path=body.get("path"), url=body.get("url"),
                    ),
                )
                return
            if path == "/workspace/kb/search":
                handler._send_json(
                    200,
                    deps.kb_search(
                        uid, str(body.get("q") or ""),
                        int(body.get("k") or 6), rerank=bool(body.get("rerank", True)),
                    ),
                )
                return
            if path == "/workspace/job":
                handler._send_json(
                    200,
                    deps.job_start(
                        uid, str(body.get("env") or "lab"), body.get("args") or body.get("cmd") or [],
                        files=body.get("files"), cwd_rel=body.get("cwd") or None,
                        timeout_s=float(body.get("timeout") or 1800), force=bool(body.get("force")),
                    ),
                )
                return
            if path == "/workspace/job/stop":
                handler._send_json(200, deps.job_stop(uid, str(body.get("id") or "")))
                return
            if path == "/workspace/file":
                rel = str(body.get("path") or "")
                f = deps.ws_path(uid, rel)
                f.parent.mkdir(parents=True, exist_ok=True)
                if body.get("b64"):
                    f.write_bytes(base64.b64decode(str(body["b64"])[:24 * 1024 * 1024]))
                else:
                    f.write_text(str(body.get("text") or ""), encoding="utf-8")
                handler._send_json(200, {"ok": True, "path": rel})
                return
            if path == "/workspace/mkdir":
                deps.ws_path(uid, str(body.get("path") or "")).mkdir(parents=True, exist_ok=True)
                handler._send_json(200, {"ok": True})
                return
            if path == "/workspace/mcp":
                name = deps._ws_safe(body.get("name") or "")
                url = str(body.get("url") or "").strip()
                if not url.startswith(("http://", "https://")):
                    handler._send_json(400, {"error": {"message": "MCP 只支持 http/https 的远程地址"}})
                    return
                with deps.WS_LOCK:
                    servers = [s for s in deps.ws_mcp(uid) if s.get("name") != name]
                    servers.append({"name": name, "url": url, "headers": body.get("headers") or {}})
                    deps.ws_write_mcp(uid, servers)
                handler._send_json(200, {"ok": True})
                return
            if path == "/workspace/image":
                data = str(body.get("data") or "")
                if "," in data and data.startswith("data:"):
                    data = data.split(",", 1)[1]
                payload = base64.b64decode(data[:16 * 1024 * 1024])
                name = f"{int(time.time())}-{uuid.uuid4().hex[:6]}.png"
                (deps.ws_dir(uid) / "images" / name).write_bytes(payload)
                handler._send_json(200, {"ok": True, "name": name, "url": deps.ws_image_url(uid, name)})
                return
            if path == "/tool/search":
                handler._send_json(200, deps.tool_search(str(body.get("q") or ""), int(body.get("n") or 5)))
                return
            if path == "/tool/fetch":
                handler._send_json(200, deps.tool_fetch(str(body.get("url") or ""), int(body.get("max_chars") or 8000)))
                return
            if path == "/tool/image_search":
                handler._send_json(200, deps.tool_image_search(str(body.get("q") or ""), int(body.get("n") or 6)))
                return
            if path == "/tool/fetch_image":
                handler._send_json(200, deps.tool_fetch_image(str(body.get("url") or "")))
                return
            if path == "/tool/mcp/list":
                handler._send_json(200, deps.tool_mcp_list(uid))
                return
            if path == "/tool/mcp/call":
                res = deps.tool_mcp_call(
                    uid, str(body.get("server") or ""), str(body.get("tool") or ""), body.get("args") or {}
                )
                handler._send_json(200, res)
                return

        if method == "DELETE":
            if path == "/workspace/path":
                f = deps.ws_path(uid, q.get("path") or "")
                if f.is_dir():
                    shutil.rmtree(f, ignore_errors=True)
                elif f.exists():
                    f.unlink()
                handler._send_json(200, {"ok": True})
                return
            if path == "/workspace/skill":
                f = deps.ws_dir(uid) / "skills" / (deps._ws_safe(q.get("name") or "") + ".md")
                if f.exists():
                    f.unlink()
                handler._send_json(200, {"ok": True})
                return
            if path == "/workspace/kb":
                handler._send_json(200, deps.kb_delete(uid, q.get("id") or ""))
                return
            if path == "/workspace/mcp":
                name = deps._ws_safe(q.get("name") or "")
                with deps.WS_LOCK:
                    deps.ws_write_mcp(uid, [s for s in deps.ws_mcp(uid) if s.get("name") != name])
                handler._send_json(200, {"ok": True})
                return

        handler._send_json(404, {"error": {"message": "未知端点"}})
    except ValueError as e:
        handler._send_json(400, {"error": {"message": str(e)}})
    except Exception as e:  # noqa: BLE001
        deps.log(f"hub route error {method} {path}: {e!r}")
        handler._send_json(502, {"error": {"message": "调用失败", "detail": repr(e)[:200]}})


def handle_tool_get(handler, path: str, deps) -> None:
    """Handle /tool/status and GET /tool/search."""
    if not handler._require_user():
        return
    q = handler._query()
    if path == "/tool/status":
        lanes = []
        with deps.LANE_LOCK:
            cache = {u: dict(v) for u, v in deps.LANE_CACHE.items()}
        for u in deps.upstreams():
            c = cache.get(u) or {}
            st = c.get("status") or {}
            lanes.append({
                "url": u, "label": deps.lane_label(u), "up": bool(st) and not c.get("error"),
                "model": st.get("model"), "loaded": st.get("loaded"),
                "max_context": st.get("max_context"),
                "in_flight": (st.get("activity") or {}).get("in_flight"),
            })
        handler._send_json(
            200,
            {
                "time": time.time(), "lanes": lanes,
                "services": deps.services_snapshot(), "gpus": deps.gpu_snapshot(),
                "spark": deps.spark_snapshot(),
            },
        )
        return
    text = q.get("q") or ""
    if not text:
        n = int(handler.headers.get("Content-Length") or 0)
        if n:
            try:
                text = (json.loads(handler.rfile.read(n).decode("utf-8")) or {}).get("q") or ""
            except Exception:
                text = ""
    try:
        handler._send_json(200, deps.tool_search(text, int(q.get("n") or 5)))
    except Exception as exc:  # noqa: BLE001
        handler._send_json(502, {"error": {"message": "search failed", "detail": repr(exc)[:200]}})


def handle_infer_get(handler, path: str, q: dict, deps) -> None:
    """Handle read-only /infer/* endpoints."""
    def need_login():
        handler._send_json(401, {"error": {"code": "NOT_LOGGED_IN",
                                           "message": "推理记录需要登录（或用 API token）"}})

    if path == "/infer/raw":
        if handler._session() is None:
            need_login()
            return
        d = deps.infer_store.raw(q.get("id") or "")
        handler._send_json(200 if d else 404, d or {"error": {"message": "没有这条记录"}})
        return
    if handler._session() is None and not deps._authorized(handler.headers):
        need_login()
        return
    if path == "/infer/list":
        st = q.get("stream")
        f = {
            "model": q.get("model") or None, "state": q.get("state") or None,
            "lane": q.get("lane") or None, "mode": q.get("mode") or None,
            "q": q.get("q") or None, "limit": q.get("limit"), "offset": q.get("offset"),
            "stream": None if st in (None, "", "all") else (1 if st in ("1", "true") else 0),
            "since": float(q["since"]) if q.get("since") else None,
            "until": float(q["until"]) if q.get("until") else None,
            "min_ms": float(q["min_ms"]) if q.get("min_ms") else None,
        }
        out = deps.infer_store.query(**f)
        out["live"] = deps.infer_store.hot()[-10:]
        handler._send_json(200, out)
        return
    if path == "/infer/stats":
        handler._send_json(200, deps.infer_store.stats(int(q.get("days") or 7)))
        return
    if path == "/infer/item":
        d = deps.infer_store.detail(q.get("id") or "")
        handler._send_json(200 if d else 404, d or {"error": {"message": "没有这条记录"}})
        return
    if path == "/infer/rag":
        d = deps.infer_store.rag_meta(q.get("id") or "")
        handler._send_json(200 if d else 404, d or {"error": {"message": "没有这条记录"}})
        return
    handler._send_json(404, {"error": {"message": "未知的记录端点"}})
