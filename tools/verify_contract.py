#!/usr/bin/env python3
"""SSE-Strata 全量对外接口契约校验脚本（迁移前后必跑门禁）。

默认校验线上端口（gateway=8080, engine=8093, face=8095）；
也支持通过 --gateway-port / --engine-port 校验旁路影子实例。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

KEY_FILE = Path("/home/cloud/logs/strata-api-key.txt")


def load_key() -> str:
    try:
        return KEY_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def req(url: str, method: str = "GET", headers: dict | None = None,
        body: dict | None = None, timeout: float = 30.0) -> tuple[int, dict, bytes]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = dict(headers or {})
    if data is not None and "Content-Type" not in hdrs:
        hdrs["Content-Type"] = "application/json"
    r = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify SSE-Strata API contracts")
    ap.add_argument("--gateway-port", type=int, default=8080)
    ap.add_argument("--engine-port", type=int, default=8093)
    ap.add_argument("--face-port", type=int, default=8095)
    ap.add_argument("--skip-gateway", action="store_true")
    ap.add_argument("--skip-engine", action="store_true")
    ap.add_argument("--skip-face", action="store_true")
    ap.add_argument("--skip-infer", action="store_true")
    args = ap.parse_args()

    gw = f"http://127.0.0.1:{args.gateway_port}"
    eng = f"http://127.0.0.1:{args.engine_port}"
    face = f"http://127.0.0.1:{args.face_port}"
    key = load_key()
    auth_hdr = {"Authorization": f"Bearer {key}"} if key else {}
    anth_hdr = {"x-api-key": key, "anthropic-version": "2023-06-01"} if key else {}

    passed = 0
    failed = []

    def check(name: str, ok: bool, detail: str = ""):
        nonlocal passed
        if ok:
            passed += 1
            print(f"[PASS] {name}" + (f" ({detail})" if detail else ""))
        else:
            failed.append((name, detail))
            print(f"[FAIL] {name}: {detail}")

    # 1. Gateway health, status, web UI, sub-service proxies & auth gates
    if not args.skip_gateway:
        for path in ("/health", "/rag/health", "/rag/status", "/concurrency", "/v1/models", "/v1/status"):
            st, _, raw = req(f"{gw}{path}", timeout=10)
            ok = st == 200
            extra = ""
            if ok and path == "/health":
                d = json.loads(raw)
                ok = d.get("status") == "ok" and d.get("upstream") == "ok"
                extra = f"upstream={d.get('upstream')}, routes={len(d.get('model_routes', {}))}"
            elif ok and path == "/v1/status":
                d = json.loads(raw)
                ok = bool(d.get("loaded", True))
                extra = f"model={d.get('model')}"
            check(f"GW GET {path}", ok, extra or f"http={st}")

        # Static web UI assets served through gateway
        for path, expect_sub in (("/", b"<html"), ("/web/tokens.css", b"--"), ("/web/logo.svg", b"<svg")):
            st, _, raw = req(f"{gw}{path}", timeout=10)
            check(f"GW WEB {path}", st == 200 and expect_sub in raw.lower(), f"http={st}, bytes={len(raw)}")

        # Face proxy through gateway
        st, _, raw = req(f"{gw}/face/health", timeout=10)
        ok_face = st == 200 and json.loads(raw).get("ok") is True
        check("GW PROXY /face/health", ok_face, f"http={st}")

        # TTS route auth gate + authenticated reachability (even if neighbor pod-tts is down)
        st_unauth, _, _ = req(f"{gw}/tts/health", timeout=10)
        check("GW AUTH GATE /tts/health (no creds)", st_unauth in (401, 403), f"http={st_unauth}")
        st_auth, _, _ = req(f"{gw}/tts/health", headers=auth_hdr, timeout=10)
        check("GW ROUTE /tts/health (authed)", st_auth in (200, 502, 503), f"http={st_auth}")

        # Workspace auth gate must reject unauthenticated requests
        st, _, _ = req(f"{gw}/workspace", timeout=10)
        check("GW AUTH GATE /workspace (no creds)", st in (401, 403), f"http={st}")

    # 2. Engine adapter direct checks
    if not args.skip_engine:
        st, _, raw = req(f"{eng}/health", headers=auth_hdr, timeout=10)
        d = json.loads(raw) if st == 200 else {}
        check("ENG GET /health", st == 200 and d.get("loaded") is True,
              f"http={st}, model={d.get('model')}, ver={d.get('engine_version')}")

        st, _, raw = req(f"{eng}/v1/chat/completions/count_tokens", method="POST", headers=auth_hdr,
                         body={"model": "qwen4-35ba3b", "messages": [{"role": "user", "content": "hello world"}]}, timeout=15)
        check("ENG POST /v1/chat/completions/count_tokens", st == 200, f"http={st}")

        st, _, raw = req(f"{eng}/v1/messages/count_tokens", method="POST", headers=anth_hdr,
                         body={"model": "qwen4-35ba3b", "messages": [{"role": "user", "content": "hello world"}]}, timeout=15)
        check("ENG POST /v1/messages/count_tokens", st == 200, f"http={st}")

    # 3. Face service direct checks
    if not args.skip_face:
        st, _, raw = req(f"{face}/face/health", timeout=10)
        d = json.loads(raw) if st == 200 else {}
        check("FACE GET /face/health", st == 200 and d.get("ok") is True and d.get("data", {}).get("model_ready") is True,
              f"http={st}")

    # 4. Live E2E inference parity (OpenAI non-stream, OpenAI stream + legacy alias, Anthropic)
    if not args.skip_infer:
        target_base = gw if not args.skip_gateway else eng
        tag = "GW" if not args.skip_gateway else "ENG"

        # 4a. OpenAI non-stream (qwen4-35ba3b)
        t0 = time.time()
        st, _, raw = req(
            f"{target_base}/v1/chat/completions", method="POST", headers=auth_hdr,
            body={"model": "qwen4-35ba3b", "temperature": 0, "max_tokens": 128,
                  "messages": [{"role": "user", "content": "Compute 17 * 23. Reply with the integer only."}]},
            timeout=60,
        )
        txt = ""
        if st == 200:
            c = json.loads(raw)["choices"][0]["message"]
            txt = (c.get("content") or "") + (c.get("reasoning_content") or "")
        check(f"{tag} OpenAI non-stream (qwen4-35ba3b)", st == 200 and "391" in txt,
              f"http={st}, {time.time()-t0:.2f}s, out={txt.strip()[:60]!r}")

        # 4b. OpenAI streaming + legacy model alias (qwen3.8-flash)
        t0 = time.time()
        st, _, raw = req(
            f"{target_base}/v1/chat/completions", method="POST", headers=auth_hdr,
            body={"model": "qwen3.8-flash", "temperature": 0, "max_tokens": 128, "stream": True,
                  "messages": [{"role": "user", "content": "Compute 13 * 19. Reply with the integer only."}]},
            timeout=60,
        )
        stream_txt = raw.decode("utf-8", "replace")
        assembled = []
        for line in stream_txt.splitlines():
            if line.startswith("data:") and line[5:].strip() not in ("", "[DONE]"):
                try:
                    ev = json.loads(line[5:].strip())
                    delta = (ev.get("choices") or [{}])[0].get("delta") or {}
                    assembled.append(delta.get("content") or "")
                    assembled.append(delta.get("reasoning_content") or "")
                except Exception:
                    pass
        joined = "".join(assembled)
        check(f"{tag} OpenAI stream + alias (qwen3.8-flash)",
              st == 200 and "data:" in stream_txt and "247" in joined,
              f"http={st}, {time.time()-t0:.2f}s, out={joined.strip()[:60]!r}")

        # 4c. Anthropic /v1/messages
        t0 = time.time()
        st, _, raw = req(
            f"{target_base}/v1/messages", method="POST", headers=anth_hdr,
            body={"model": "qwen4-35ba3b", "temperature": 0, "max_tokens": 128,
                  "messages": [{"role": "user", "content": "Compute 19 * 21. Reply with the integer only."}]},
            timeout=60,
        )
        anth_txt = ""
        if st == 200:
            for blk in json.loads(raw).get("content", []):
                anth_txt += str(blk.get("text") or blk.get("thinking") or "")
        check(f"{tag} Anthropic /v1/messages", st == 200 and "399" in anth_txt,
              f"http={st}, {time.time()-t0:.2f}s, out={anth_txt.strip()[:60]!r}")

    print(f"\nSUMMARY: {passed} passed, {len(failed)} failed")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
