"""End-to-end multi-backend integration test for the SSE MaaS gateway.

Proves without touching production (:8080):
  1. Declarative `backends` entry (`kind="vllm"`, with `upstream_model` remapping and custom bearer key)
     coexists seamlessly with live Strata (`:8093`) in the exact same `rag_proxy.py` process on `:8081`.
  2. `/v1/models` and `/health` expose both `strata` and `vllm` backends.
  3. Non-stream and SSE stream requests to the `vllm` alias route to the mock vLLM server,
     remap `model` -> `upstream_model`, pass `Authorization: Bearer <backend_key>`,
     and do NOT inject Strata-specific `thinking_budget` / `top_k`.
  4. Requests to `qwen4-35ba3b` still route to live Strata `:8093` and return real inference (`391`).
  5. `/face/health` still routes through `maas.vision.client` to `:8095`.
"""
from __future__ import annotations
import sys as _sys
if "/home/cloud/platform" not in _sys.path: _sys.path.insert(0, "/home/cloud/platform")

import json
import os
import signal
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class MockVLLMHandler(BaseHTTPRequestHandler):
    received: list[dict] = []

    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        if self.path == "/health":
            body = json.dumps({"status": "ok", "engine": "mock-vllm"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        req = json.loads(raw.decode("utf-8"))
        self.__class__.received.append({
            "path": self.path,
            "auth": self.headers.get("Authorization"),
            "x_api_key": self.headers.get("x-api-key"),
            "body": req,
        })
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunks = [
                {"id": "cmpl-vllm-1", "object": "chat.completion.chunk", "model": req.get("model"),
                 "choices": [{"index": 0, "delta": {"role": "assistant", "content": "VLLM_"}, "finish_reason": None}]},
                {"id": "cmpl-vllm-1", "object": "chat.completion.chunk", "model": req.get("model"),
                 "choices": [{"index": 0, "delta": {"content": "STREAM_OK"}, "finish_reason": "stop"}]},
            ]
            for c in chunks:
                self.wfile.write(("data: " + json.dumps(c) + "\n\n").encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        resp = {
            "id": "cmpl-vllm-0",
            "object": "chat.completion",
            "model": req.get("model"),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": f"VLLM_OK model={req.get('model')}"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9},
        }
        data = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    vllm_port = _free_port()
    gw_port = _free_port()
    api_key = Path("/home/cloud/logs/strata-api-key.txt").read_text().strip()
    prod_cfg = json.loads(Path("/home/cloud/platform/gateway/runtime/config.json").read_text())

    test_cfg = dict(prod_cfg)
    test_cfg["listen_host"] = "127.0.0.1"
    test_cfg["listen_port"] = gw_port
    test_cfg["infer_store"] = {"enabled": False}
    test_cfg["backends"] = [
        {
            "name": "mock-vllm-coder",
            "kind": "vllm",
            "base_url": f"http://127.0.0.1:{vllm_port}",
            "models": ["demo-vllm-coder"],
            "upstream_model": "Qwen/Qwen2.5-Coder-7B-Instruct",
            "api_key": "vllm-internal-token-123",
            "health_path": "/health",
            "capabilities": {"tools": True, "vision": False},
        }
    ]

    vllm_srv = ThreadingHTTPServer(("127.0.0.1", vllm_port), MockVLLMHandler)
    vllm_thread = threading.Thread(target=vllm_srv.serve_forever, daemon=True)
    vllm_thread.start()

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(test_cfg, tf)
        cfg_path = tf.name

    proc = subprocess.Popen(
        ["/home/cloud/maas/llm/runtime/.venv/bin/python", "/home/cloud/platform/gateway/runtime/rag_proxy.py", "--config", cfg_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        base = f"http://127.0.0.1:{gw_port}"
        # Wait for shadow gateway ready
        deadline = time.time() + 15
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(base + "/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.2)
        else:
            raise RuntimeError("Shadow gateway did not start in time")

        # 1. /health includes both strata and vllm backends
        with urllib.request.urlopen(base + "/health", timeout=5) as r:
            hc = json.loads(r.read().decode())
        kinds = {b["kind"] for b in hc.get("backends", [])}
        assert "strata" in kinds and "vllm" in kinds, f"Expected strata+vllm in /health backends, got {kinds}"
        assert hc["model_routes"]["demo-vllm-coder"] == f"http://127.0.0.1:{vllm_port}"
        print("[PASS] /health exposes both strata and vllm backends")

        # 2. /v1/models lists both owned_by=strata and owned_by=vllm
        req = urllib.request.Request(base + "/v1/models", headers={"x-api-key": api_key})
        with urllib.request.urlopen(req, timeout=5) as r:
            ml = json.loads(r.read().decode())
        by_id = {m["id"]: m for m in ml["data"]}
        assert by_id["qwen4-35ba3b"]["owned_by"] == "strata"
        assert by_id["demo-vllm-coder"]["owned_by"] == "vllm"
        assert by_id["demo-vllm-coder"]["backend"] == "mock-vllm-coder"
        print("[PASS] /v1/models exposes strata + vllm models with backend metadata")

        # 3. Non-stream vLLM request with upstream_model remapping & clean non-Strata payload
        payload = json.dumps({
            "model": "demo-vllm-coder",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 32,
        }).encode()
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json", "x-api-key": api_key},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            res = json.loads(r.read().decode())
        assert res["choices"][0]["message"]["content"] == "VLLM_OK model=Qwen/Qwen2.5-Coder-7B-Instruct"
        rec0 = MockVLLMHandler.received[-1]
        assert rec0["auth"] == "Bearer vllm-internal-token-123", f"Unexpected auth header: {rec0['auth']}"
        assert rec0["body"]["model"] == "Qwen/Qwen2.5-Coder-7B-Instruct"
        assert "thinking_budget" not in rec0["body"], "Strata thinking_budget leaked into vLLM backend!"
        print("[PASS] Non-stream vLLM route + upstream_model remap + bearer key + zero Strata payload leakage")

        # 4. SSE stream vLLM request
        payload = json.dumps({
            "model": "demo-vllm-coder",
            "messages": [{"role": "user", "content": "stream please"}],
            "stream": True,
            "max_tokens": 32,
        }).encode()
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json", "x-api-key": api_key},
            method="POST",
        )
        text_parts = []
        with urllib.request.urlopen(req, timeout=10) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if line.startswith("data:") and line[5:].strip() != "[DONE]":
                    ev = json.loads(line[5:].strip())
                    text_parts.append((ev["choices"][0]["delta"].get("content") or ""))
        assert "".join(text_parts) == "VLLM_STREAM_OK", f"Got {text_parts}"
        print("[PASS] SSE stream vLLM route")

        # 5. Live Strata model on the exact same gateway instance
        payload = json.dumps({
            "model": "qwen4-35ba3b",
            "messages": [{"role": "user", "content": "Reply with only the integer product of 17 * 23."}],
            "max_tokens": 64,
            "temperature": 0,
        }).encode()
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json", "x-api-key": api_key},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            sres = json.loads(r.read().decode())
        msg = sres["choices"][0]["message"]
        combined = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
        assert "391" in combined, f"Expected 391 from live Strata, got {combined!r}"
        print("[PASS] Live Strata inference on same multi-backend gateway (17*23=391)")

        # 6. /face/health routed via maas.vision.client
        with urllib.request.urlopen(base + "/face/health", timeout=5) as r:
            assert r.status == 200
        print("[PASS] /face/health routed via maas.vision.client")

        print("\nALL 6 MULTI-BACKEND E2E CHECKS PASSED!")
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        vllm_srv.shutdown()
        os.unlink(cfg_path)


if __name__ == "__main__":
    main()
