"""TTS (/tts/voices, /tts/health, /tts/say) and reverse-proxy passthrough (/spark/*, /tts/*) handlers.

Extracted from rag-proxy/rag_proxy.py.
"""
from __future__ import annotations

import time
import urllib.error
import urllib.request


def handle_tts_route(handler, method: str, deps) -> None:
    if not handler._require_user():
        return
    path = handler.path.split("?")[0]
    if method == "GET" and path == "/tts/voices":
        v = deps.tts_cfg()["voice"]
        handler._send_json(
            200,
            {
                "voices": [{
                    "id": v.get("id") or "hutao",
                    "name": v.get("name") or "胡桃",
                    "description": "训练好的胡桃音色（Voice Studio run 122）",
                    "default": True,
                }]
            },
        )
        return
    if method == "GET" and path == "/tts/health":
        cfg = deps.tts_cfg()
        ok = False
        try:
            with urllib.request.urlopen(cfg["local_url"] + "/", timeout=3) as r:
                ok = r.status < 500
        except urllib.error.HTTPError as e:
            ok = e.code < 500
        except Exception:
            ok = False
        handler._send_json(
            200 if ok else 503,
            {"ok": ok, "voice": cfg["voice"].get("name"), "url": cfg["local_url"]},
        )
        return
    if method == "POST" and path == "/tts/say":
        body = handler._hub_body()
        text = str(body.get("text") or "")
        if not text.strip():
            handler._send_json(400, {"error": {"message": "没有要朗读的文字"}})
            return
        try:
            data = deps.tts_say(text, float(body.get("speed") or 1.0))
        except ValueError as e:
            handler._send_json(502, {"error": {"message": str(e)}})
            return
        handler.send_response(200)
        handler.send_header("Content-Type", "audio/wav")
        handler.send_header("Content-Length", str(len(data)))
        handler.send_header("Cache-Control", "private, max-age=86400")
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(data)
        return
    handler._send_json(404, {"error": {"message": "未知的 TTS 端点"}})


def handle_passthrough(handler, method: str, deps) -> None:
    """Reverse-proxy /spark/* -> Spark gateway and /tts/* -> Voice Studio."""
    if not handler._require_user():
        return
    p = handler.path.split("?")[0]
    if p == "/spark" or p.startswith("/spark/"):
        kind = "spark"
        rest = handler.path[len("/spark"):]
        base = str((deps.CFG.get("spark") or {}).get("base_url") or "https://spark.ssemarket.cn").rstrip("/")
    else:
        kind = "tts"
        rest = handler.path[len("/tts"):]
        base = str((deps.CFG.get("tts") or {}).get("base_url") or deps.DEFAULTS["tts"]["base_url"]).rstrip("/")
    url = base + (rest or "/")
    n = int(handler.headers.get("Content-Length") or 0)
    body = handler.rfile.read(n) if n and method in ("POST", "PUT", "PATCH") else b""
    req = urllib.request.Request(url, data=body or None, method=method)
    for k, v in handler.headers.items():
        if k.lower() in (
            "host", "content-length", "connection", "cookie",
            "authorization", "x-api-key", "x-voice-key",
        ):
            continue
        req.add_header(k, v)
    if kind == "spark":
        key = deps.spark_key()
        if key:
            req.add_header("Authorization", "Bearer " + key)
    else:
        vk = handler.headers.get("X-Voice-Key") or ""
        if vk:
            req.add_header("X-API-Key", vk)
    if body:
        req.add_header("Content-Length", str(len(body)))
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            handler.send_response(r.status)
            for k, v in r.headers.items():
                if k.lower() in ("transfer-encoding", "connection", "content-length"):
                    continue
                handler.send_header(k, v)
            handler.send_header("Connection", "close")
            handler.end_headers()
            while True:
                chunk = r.read1(65536)
                if not chunk:
                    break
                handler.wfile.write(chunk)
        deps.COUNTERS["hub_" + kind] = deps.COUNTERS.get("hub_" + kind, 0) + 1
    except urllib.error.HTTPError as e:
        payload = e.read()
        handler.send_response(e.code)
        handler.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
        handler.send_header("Content-Length", str(len(payload)))
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(payload)
    except Exception as exc:  # noqa: BLE001
        deps.log(f"passthrough {kind} error {p}: {exc!r}")
        handler._send_json(502, {"error": {"message": f"{kind} upstream unavailable", "detail": repr(exc)[:160]}})
    finally:
        deps.dbg(f"hub {kind}: {method} {p} {(time.perf_counter() - t0) * 1000:.0f}ms")
