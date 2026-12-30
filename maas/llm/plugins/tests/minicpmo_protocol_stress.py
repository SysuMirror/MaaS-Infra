#!/usr/bin/env python3
"""CPU-only protocol stress / soak harness against a mock-engine MiniCPM server.

Starts nothing itself: point --port at a server started with ``--engine mock`` and the minicpmo
model plugin (no GPU, no modality workers needed for text-only paths).  Exercises concurrent
OpenAI/Anthropic/omni-http/WebSocket traffic, OpenAI Realtime text events, malformed frames,
disconnects, and cancellation, reporting latency and failures.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import random
import socket
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(os.path.dirname(os.path.abspath(__file__))))
from minicpmo_maas_harness import WSClient, http_json, http_req, sse_post  # noqa: E402


def stream_openai(base: str, prompt: str) -> tuple[int, str, int]:
    body = {"model": "MiniCPM-o-5.5", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 32, "stream": True}
    req = urllib.request.Request(base + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    chunks, text = 0, ""
    with urllib.request.urlopen(req, timeout=60) as r:
        for line in r:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            c = json.loads(payload)
            chunks += 1
            d = c["choices"][0].get("delta") or {}
            if d.get("content"):
                text += d["content"]
    return 200, text, chunks


def test_openai_stream(port: int) -> dict:
    base = f"http://127.0.0.1:{port}"
    st, text, chunks = stream_openai(base, "hello")
    assert st == 200 and text and chunks >= 1, (st, text, chunks)
    st2, js = http_json("POST", base + "/v1/chat/completions",
                        {"model": "MiniCPM-o-5.5", "messages": [{"role": "user", "content": "hi"}],
                         "max_tokens": 32})
    assert st2 == 200 and js["choices"][0]["message"]["content"], (st2, js)
    return {"stream_chunks": chunks, "nonstream_chars": len(js["choices"][0]["message"]["content"])}


def test_anthropic(port: int) -> dict:
    base = f"http://127.0.0.1:{port}"
    body = {"model": "MiniCPM-o-5.5", "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}]}
    st, js = http_json("POST", base + "/v1/messages", body)
    assert st == 200 and any(b.get("type") == "text" for b in js.get("content", [])), (st, js)
    return {"types": [b.get("type") for b in js.get("content", [])]}


def test_openai_realtime_text(port: int) -> dict:
    ws = WSClient("127.0.0.1", port, "/v1/realtime", timeout=30)
    try:
        ev = ws.recv_json(timeout=10)
        assert ev and ev["type"] == "session.created", ev
        ws.send_json({"type": "session.update", "session": {
            "instructions": "Be brief.", "modalities": ["text"]}})
        assert ws.recv_json(timeout=10)["type"] == "session.updated"
        ws.send_json({"type": "conversation.item.create", "item": {
            "type": "message", "role": "user",
            "content": [{"type": "input_text", "text": "hello"}]}})
        assert ws.recv_json(timeout=10)["type"] == "conversation.item.created"
        ws.send_json({"type": "response.create"})
        types, text, done = [], "", False
        while True:
            e = ws.recv_json(timeout=20)
            if e is None:
                break
            t = e.get("type")
            types.append(t)
            if t == "response.output_text.delta":
                text += e.get("delta", "")
            if t == "error":
                raise AssertionError(e)
            if t == "response.done":
                done = e["response"]["status"] == "completed"
                break
        assert done and text, (done, text, types)
        return {"chars": len(text), "events": len(types)}
    finally:
        ws.close()


def test_custom_ws_turn_based(port: int) -> dict:
    ws = WSClient("127.0.0.1", port, "/backend", timeout=30)
    try:
        ws.send_json({"type": "session.init", "payload": {
            "mode": "turn_based", "use_tts": False, "generate_audio": False,
            "system_prompt": "You are a helpful assistant."}})
        ev = ws.recv_json(timeout=10)
        assert ev and ev["type"] == "session.created", ev
        ws.send_json({"type": "input.append", "input": {
            "input_id": "u0", "streaming": True,
            "messages": [{"role": "user", "content": "hi"}],
            "generation": {"max_new_tokens": 32}}})
        types, text, done = [], "", False
        while True:
            e = ws.recv_json(timeout=20)
            if e is None:
                break
            t = e.get("type")
            types.append(t)
            if t == "response.output.delta" and e.get("kind") == "text":
                text += e.get("text") or ""
            if t == "error":
                raise AssertionError(e)
            if t == "response.done":
                done = True
                text = text or e.get("text") or ""
                break
        assert done and text, (done, text, types)
        ws.send_json({"type": "session.close"})
        return {"events": len(types), "chars": len(text)}
    finally:
        ws.close()


def test_ws_errors_and_disconnect(port: int) -> dict:
    # (a) protocol errors must not take the server down
    for payload in ({"type": "session.init", "payload": {"mode": "bogus"}},
                    {"type": "session.init", "payload": {"mode": "turn_based", "fc_duplex": True}},
                    {"type": "bogus"}):
        ws = WSClient("127.0.0.1", port, "/backend", timeout=10)
        try:
            ws.send_json(payload)
            evs = []
            for _ in range(3):
                e = ws.recv_json(timeout=3)
                if e is None:
                    break
                evs.append(e)
                if e.get("type") == "session.closed":
                    break
            assert any(e.get("type") == "session.closed" for e in evs) or payload.get("type") == "bogus", evs
        finally:
            ws.close()
    # (b) abrupt disconnects / half-open connections
    socks = []
    for _ in range(20):
        s = socket.create_connection(("127.0.0.1", port), timeout=5)
        key = base64.b64encode(os.urandom(16)).decode()
        s.sendall((f"GET /v1/realtime HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\n"
                   f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        socks.append(s)
    time.sleep(0.2)
    for s in socks:
        try:
            s.close()
        except Exception:
            pass
    # (c) malformed JSON / HTTP requests
    for method, path, data in (("POST", "/v1/chat/completions", b"{bad json"),
                               ("POST", "/v1/messages", b"[]"),
                               ("POST", "/v1/stream/decode", b"{}"),
                               ("GET", "/v1/stream/decode", None)):
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                     headers={"Content-Type": "application/json"}, method=method)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                st = r.status
        except urllib.error.HTTPError as e:
            st = e.code
        assert st in (400, 404, 405, 422), (method, path, st)
    st, _ = http_json("GET", f"http://127.0.0.1:{port}/health")
    assert st == 200
    return {"ok": True}


def test_omni_http_errors(port: int) -> dict:
    base = f"http://127.0.0.1:{port}"
    st, _ = http_json("POST", base + "/v1/stream/decode", {"stream": True})
    assert st == 400
    st, _ = http_json("POST", base + "/v1/stream/prefill", {"cnt": 1})
    assert st == 400
    st, _ = http_json("POST", base + "/sessions/x/close", {})
    assert st == 404
    return {"ok": True}


def test_cancel_mid_stream(port: int) -> dict:
    # OpenAI stream client disconnects early; server must stay healthy for the next request
    base = f"http://127.0.0.1:{port}"
    req = urllib.request.Request(base + "/v1/chat/completions",
        data=json.dumps({"model": "MiniCPM-o-5.5", "max_tokens": 16, "stream": True,
                         "messages": [{"role": "user", "content": "hello"}]}).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        r.readline()
    st, _ = http_json("GET", base + "/health")
    assert st == 200
    return {"ok": True}


def run_soak(port: int, duration: float, workers: int) -> dict:
    stop = time.time() + duration
    stats = {"ok": 0, "fail": 0, "timeouts": 0}
    lock = threading.Lock()
    errors: list[str] = []

    def worker(i: int):
        base = f"http://127.0.0.1:{port}"
        n = 0
        while time.time() < stop:
            n += 1
            try:
                mode = n % 5
                if mode == 0:
                    test_openai_stream(port)
                elif mode == 1:
                    st, js = http_json("POST", base + "/v1/chat/completions",
                                       {"model": "MiniCPM-o-5.5", "max_tokens": 16,
                                        "messages": [{"role": "user", "content": f"hi {n}"}]})
                    assert st == 200
                elif mode == 2:
                    ws = WSClient("127.0.0.1", port, "/v1/realtime", timeout=20)
                    try:
                        ws.recv_json(timeout=10)
                        ws.send_json({"type": "session.update", "session": {"modalities": ["text"]}})
                        ws.recv_json(timeout=10)
                        ws.send_json({"type": "conversation.item.create", "item": {
                            "type": "message", "role": "user",
                            "content": [{"type": "input_text", "text": "x"}]}})
                        ws.recv_json(timeout=10)
                        ws.send_json({"type": "response.create"})
                        for _ in range(50):
                            e = ws.recv_json(timeout=15)
                            if e is None or e.get("type") == "response.done":
                                break
                    finally:
                        ws.close()
                elif mode == 3:
                    test_anthropic(port)
                else:
                    test_ws_errors_and_disconnect(port)
                with lock:
                    stats["ok"] += 1
            except socket.timeout:
                with lock:
                    stats["timeouts"] += 1
            except Exception as exc:
                with lock:
                    stats["fail"] += 1
                    if len(errors) < 10:
                        errors.append(f"w{i}#{n}: {exc!r}")
    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(workers)]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=duration + 30)
    stats["sec"] = round(time.time() - t0, 1)
    stats["errors"] = errors
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18094)
    ap.add_argument("--soak-seconds", type=float, default=0.0,
                    help="run the concurrent random soak loop for this many seconds")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    checks = []
    for name, fn in (("openai_stream", test_openai_stream),
                     ("anthropic", test_anthropic),
                     ("openai_realtime_text", test_openai_realtime_text),
                     ("custom_ws_turn_based", test_custom_ws_turn_based),
                     ("ws_errors_disconnect", test_ws_errors_and_disconnect),
                     ("omni_http_errors", test_omni_http_errors),
                     ("cancel_mid_stream", test_cancel_mid_stream)):
        t0 = time.time()
        res = fn(args.port)
        checks.append((name, True, res, round(time.time() - t0, 3)))
        print(f"PASS {name} ({time.time()-t0:.2f}s) {res}")
    if args.soak_seconds > 0:
        stats = run_soak(args.port, args.soak_seconds, args.workers)
        print("SOAK", json.dumps(stats, ensure_ascii=False))
        if stats["fail"] > 0:
            return 1
    # server must still be healthy at the end
    st, _ = http_json("GET", f"http://127.0.0.1:{args.port}/health")
    assert st == 200
    print(f"ALL {len(checks)} protocol checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
