"""Server-side Agent Runner HTTP route handlers (/agent/run, /agent/stream, /agent/stop).

Extracted from rag-proxy/rag_proxy.py.
"""
from __future__ import annotations

import json
import time


def handle_agent_run_post(handler, deps) -> None:
    if not handler._require_user():
        return
    try:
        body = json.loads(handler._read_body().decode("utf-8") or "{}")
        if not isinstance(body, dict):
            raise ValueError("body 需要是对象")
        rid = deps.agent_start(
            handler._ws_uid(),
            str(body.get("chat_id") or ""),
            str(body.get("model") or "qwen3.8-flash"),
            body.get("messages") or [],
            int(body.get("max_rounds") or deps.AGENT_MAX_ROUNDS),
            body.get("params") or {},
        )
        handler._send_json(200, {"run_id": rid, "status": "running"})
    except ValueError as e:
        handler._send_json(400, {"error": {"message": str(e)}})
    except Exception as e:  # noqa: BLE001
        deps.log(f"agent run start error: {e!r}")
        handler._send_json(502, {"error": {"message": "agent 启动失败", "detail": repr(e)[:200]}})


def handle_agent_stream_get(handler, deps) -> None:
    if not handler._require_user():
        return
    q = handler._query()
    rid = str(q.get("run_id") or "")
    try:
        cursor = int(q.get("cursor") or 0)
    except ValueError:
        cursor = 0
    run = deps.agent_get(rid)
    if not run:
        handler._send_json(404, {"error": {"message": "没有这个 agent run"}})
        return
    if run.get("uid") and run["uid"] != handler._ws_uid():
        handler._send_json(403, {"error": {"message": "无权查看这个 run"}})
        return
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("X-Accel-Buffering", "no")
    handler.send_header("Connection", "close")
    handler.end_headers()
    last = max(0, cursor)
    try:
        while True:
            evs = deps.agent_events_after(run, last)
            for ev in evs:
                handler.wfile.write(("data: " + json.dumps(ev, ensure_ascii=False) + "\n\n").encode("utf-8"))
                handler.wfile.flush()
                last = int(ev.get("seq") or last)
            if run.get("status") != "running" and not evs:
                break
            cond = run.get("cond")
            if cond is not None:
                with cond:
                    cond.wait(timeout=0.5)
            else:
                time.sleep(0.5)
    except (BrokenPipeError, ConnectionResetError, TimeoutError):
        pass
    finally:
        handler.close_connection = True


def handle_agent_stop_post(handler, deps) -> None:
    if not handler._require_user():
        return
    try:
        body = json.loads(handler._read_body().decode("utf-8") or "{}")
        rid = str((body or {}).get("run_id") or "")
    except Exception:
        rid = ""
    run = deps.agent_get(rid)
    if not run:
        handler._send_json(404, {"error": {"message": "没有这个 agent run"}})
        return
    if run.get("uid") and run["uid"] != handler._ws_uid():
        handler._send_json(403, {"error": {"message": "无权停止这个 run"}})
        return
    cancel = run.get("cancel")
    if cancel is not None and run.get("status") == "running":
        cancel.set()
        run["status"] = "cancelled"
        deps._agent_emit(run, "cancelled")
        deps._agent_write_meta(run)
    handler._send_json(200, {"ok": True, "run_id": rid})
