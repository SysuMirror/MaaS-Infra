#!/usr/bin/env python3
"""Unit tests for infra.gateway route handlers and RagHTTPServer."""
import io
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

if "/home/cloud" not in sys.path:
    sys.path.insert(0, "/home/cloud")
if "/home/cloud/platform" not in sys.path: sys.path.insert(1, "/home/cloud/platform")

from gateway.agent_routes import (
    handle_agent_run_post,
    handle_agent_stop_post,
    handle_agent_stream_get,
)
from gateway.auth_routes import handle_auth_get
from gateway.http_server import RagHTTPServer
from gateway.hub_routes import handle_hub_route, handle_infer_get, handle_tool_get
from gateway.tts_routes import handle_tts_route


class _MockHandler:
    OAUTH_CALLBACK = "/oauth/callback"

    def __init__(self, path="/", query=None, body=b"", authed=True, session=None, uid="u-1", headers=None):
        self.path = path
        self._q = dict(query or {})
        self._body = body
        self._authed = authed
        self._sess = session
        self._uid = uid
        self.headers = dict(headers or {})
        self.rfile = io.BytesIO(body)
        self.wfile = io.BytesIO()
        self.resp_code = None
        self.resp_json = None
        self.resp_html = None
        self.resp_redirect = None
        self.resp_headers = {}
        self.close_connection = False

    def _query(self):
        return self._q

    def _require_user(self):
        if not self._authed:
            self._send_json(401, {"error": {"code": "NOT_LOGGED_IN"}})
            return False
        return True

    def _session(self):
        return self._sess

    def _ws_uid(self):
        return self._uid

    def _read_body(self):
        return self._body

    def _hub_body(self):
        return json.loads(self._body.decode("utf-8")) if self._body else {}

    def _send_json(self, code, obj, headers=None):
        self.resp_code = code
        self.resp_json = obj

    def _send_html(self, code, title, detail, extra_headers=None):
        self.resp_code = code
        self.resp_html = (title, detail)

    def _send_redirect(self, location, cookies=None):
        self.resp_code = 302
        self.resp_redirect = (location, cookies or [])

    def send_response(self, code):
        self.resp_code = code

    def send_header(self, k, v):
        self.resp_headers[k] = v

    def end_headers(self):
        pass

    def _tool_get(self, path):
        handle_tool_get(self, path, self._deps)


class TestGatewayRoutes(unittest.TestCase):
    def test_hub_routes_workspace_and_signed_image(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_dir = root / "u-1" / "images"
            img_dir.mkdir(parents=True)
            (img_dir / "pic.png").write_bytes(b"\x89PNG\r\n")
            (root / "u-1" / "skills").mkdir(parents=True)
            (root / "u-1" / "note.txt").write_text("hello world", encoding="utf-8")

            deps = SimpleNamespace(
                _ws_img_sig=lambda u, n, e: f"sig-{u}-{n}-{e}",
                _ws_root=lambda: root,
                _ws_safe=lambda s: s,
                ws_meta=lambda u: {"user": u, "skills": []},
                ws_dir=lambda u: root / u,
                ws_path=lambda u, rel: root / u / rel,
                ws_tree=lambda u: ["note.txt"],
                ws_search=lambda u, q: [{"file": "note.txt", "q": q}],
                ws_mcp=lambda u: [],
                ws_write_mcp=lambda u, s: None,
                ws_image_url=lambda u, n: f"/workspace/image?uid={u}&name={n}",
                WS_LOCK=threading.Lock(),
                _SKILL_MAX=1024,
                SANDBOX={"envs": [{"id": "python", "label": "Python", "note": "", "ext": ".py", "compile": None, "lab": False}]},
                kb_list=lambda u: {"docs": []},
                kb_add=lambda u, n, **kw: {"ok": True, "name": n},
                kb_search=lambda u, q, k, rerank=True: {"hits": []},
                kb_delete=lambda u, i: {"ok": True},
                job_status=lambda u, i, o: {"id": i, "offset": o},
                job_list=lambda u: [],
                job_start=lambda *a, **kw: {"id": "j1"},
                job_stop=lambda u, i: {"ok": True},
                run_code=lambda *a, **kw: {"exit": 0, "stdout": "42"},
                ensure_lab=lambda u, **kw: root / u / "lab",
                lab_cfg=lambda: {"dirname": "lab"},
                tool_search=lambda q, n: {"results": [q]},
                tool_fetch=lambda url, mc: {"text": url},
                tool_image_search=lambda q, n: {"images": []},
                tool_fetch_image=lambda url: {"b64": ""},
                tool_mcp_list=lambda u: {"servers": []},
                tool_mcp_call=lambda u, s, t, a: {"ok": True},
                LANE_LOCK=threading.Lock(),
                LANE_CACHE={"http://127.0.0.1:8093": {"status": {"model": "qwen4", "loaded": True}}},
                upstreams=lambda: ["http://127.0.0.1:8093"],
                lane_label=lambda u: "main",
                services_snapshot=lambda: [],
                gpu_snapshot=lambda: [],
                spark_snapshot=lambda: {},
                log=lambda *a: None,
            )

            # Signed image works even when unauthenticated
            exp = int(time.time()) + 60
            h_img = _MockHandler(
                path="/workspace/image",
                query={"uid": "u-1", "name": "pic.png", "exp": str(exp), "sig": f"sig-u-1-pic.png-{exp}"},
                authed=False,
            )
            handle_hub_route(h_img, "GET", deps)
            self.assertEqual(h_img.resp_code, 200)
            self.assertEqual(h_img.wfile.getvalue(), b"\x89PNG\r\n")

            # Unauthenticated /workspace rejected
            h_unauth = _MockHandler(path="/workspace", authed=False)
            handle_hub_route(h_unauth, "GET", deps)
            self.assertEqual(h_unauth.resp_code, 401)

            # Authenticated GET /workspace & /workspace/file & /tool/status
            h_ws = _MockHandler(path="/workspace")
            handle_hub_route(h_ws, "GET", deps)
            self.assertEqual(h_ws.resp_code, 200)
            self.assertEqual(h_ws.resp_json["user"], "u-1")

            h_file = _MockHandler(path="/workspace/file", query={"path": "note.txt"})
            handle_hub_route(h_file, "GET", deps)
            self.assertEqual(h_file.resp_json["text"], "hello world")

            h_st = _MockHandler(path="/tool/status")
            h_st._deps = deps
            handle_hub_route(h_st, "GET", deps)
            self.assertEqual(h_st.resp_code, 200)
            self.assertEqual(h_st.resp_json["lanes"][0]["model"], "qwen4")

            # POST /workspace/skill + DELETE /workspace/skill
            h_sk = _MockHandler(path="/workspace/skill", body=json.dumps({"name": "demo", "content": "# hi"}).encode())
            handle_hub_route(h_sk, "POST", deps)
            self.assertEqual(h_sk.resp_code, 200)
            self.assertTrue((root / "u-1" / "skills" / "demo.md").exists())

            h_del = _MockHandler(path="/workspace/skill", query={"name": "demo"})
            handle_hub_route(h_del, "DELETE", deps)
            self.assertFalse((root / "u-1" / "skills" / "demo.md").exists())

    def test_agent_routes(self):
        cancel = threading.Event()
        runs = {}

        def start(uid, cid, model, msgs, mr, params):
            runs["r1"] = {"uid": uid, "status": "done", "cancel": cancel, "cond": None}
            return "r1"

        emitted = []
        deps = SimpleNamespace(
            agent_start=start,
            AGENT_MAX_ROUNDS=8,
            log=lambda *a: None,
            agent_get=lambda rid: runs.get(rid),
            agent_events_after=lambda run, last: [{"seq": 1, "type": "done"}] if last == 0 else [],
            _agent_emit=lambda run, typ: emitted.append(typ),
            _agent_write_meta=lambda run: None,
        )

        h_run = _MockHandler(body=json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": "hi"}]}).encode())
        handle_agent_run_post(h_run, deps)
        self.assertEqual(h_run.resp_code, 200)
        self.assertEqual(h_run.resp_json["run_id"], "r1")

        h_stream = _MockHandler(query={"run_id": "r1", "cursor": "0"})
        handle_agent_stream_get(h_stream, deps)
        self.assertEqual(h_stream.resp_code, 200)
        self.assertIn(b'"seq": 1', h_stream.wfile.getvalue())

        # Cross-user forbidden
        h_other = _MockHandler(query={"run_id": "r1"}, uid="u-2")
        handle_agent_stream_get(h_other, deps)
        self.assertEqual(h_other.resp_code, 403)

        runs["r1"]["status"] = "running"
        h_stop = _MockHandler(body=json.dumps({"run_id": "r1"}).encode())
        handle_agent_stop_post(h_stop, deps)
        self.assertEqual(h_stop.resp_code, 200)
        self.assertTrue(cancel.is_set())
        self.assertEqual(emitted, ["cancelled"])

    def test_tts_and_infer_and_auth_routes(self):
        deps = SimpleNamespace(
            tts_cfg=lambda: {"local_url": "http://127.0.0.1:9", "voice": {"id": "hutao", "name": "胡桃"}},
            tts_say=lambda text, speed: b"RIFFWAVE",
            _authorized=lambda h: h.get("x-api-key") == "ok",
            infer_store=SimpleNamespace(
                raw=lambda i: {"id": i} if i == "1" else None,
                query=lambda **kw: {"items": [], "total": 0},
                hot=lambda: [{"id": "live1"}],
                stats=lambda d: {"days": d},
                detail=lambda i: {"id": i} if i == "1" else None,
                rag_meta=lambda i: {"id": i, "chunks": []} if i == "1" else None,
            ),
        )
        h_v = _MockHandler(path="/tts/voices")
        handle_tts_route(h_v, "GET", deps)
        self.assertEqual(h_v.resp_json["voices"][0]["id"], "hutao")

        h_say = _MockHandler(path="/tts/say", body=json.dumps({"text": "你好"}).encode())
        handle_tts_route(h_say, "POST", deps)
        self.assertEqual(h_say.resp_code, 200)
        self.assertEqual(h_say.wfile.getvalue(), b"RIFFWAVE")

        # /infer/raw requires login session (not just api key)
        h_raw_no = _MockHandler(headers={"x-api-key": "ok"}, session=None)
        handle_infer_get(h_raw_no, "/infer/raw", {"id": "1"}, deps)
        self.assertEqual(h_raw_no.resp_code, 401)

        # /infer/list works with api key
        h_list = _MockHandler(headers={"x-api-key": "ok"}, session=None)
        handle_infer_get(h_list, "/infer/list", {}, deps)
        self.assertEqual(h_list.resp_code, 200)
        self.assertEqual(h_list.resp_json["live"], [{"id": "live1"}])

        # /auth/me when oauth is None -> 503
        h_auth = _MockHandler()
        handle_auth_get(h_auth, "/auth/me", {}, None, lambda *a: None)
        self.assertEqual(h_auth.resp_code, 503)

    def test_rag_http_server_open_fds(self):
        self.assertGreater(RagHTTPServer._open_fds(), 0)

    def test_upstream_origin_and_referer_stripped(self):
        """Same-origin browser posts (Origin/Referer) must not reach the engine's origin guard."""
        runtime_dir = "/home/cloud/platform/gateway/runtime"
        if runtime_dir not in sys.path:
            sys.path.insert(0, runtime_dir)
        import rag_proxy

        headers = {
            "Host": "ai.ssemarket.cn",
            "Connection": "keep-alive",
            "Cookie": "ssecho_session=abc",
            "Origin": "https://ai.ssemarket.cn",
            "Referer": "https://ai.ssemarket.cn/omni",
            "Content-Type": "application/json",
            "Authorization": "Bearer caller-key",
            "X-Strata-Session": "sess-1",
            "X-Custom": "keep-me",
        }
        # Logged-in session: gateway injects engine key -> caller key dropped, origin/referer dropped
        injected = {k.lower(): v for k, v in rag_proxy.filter_upstream_headers(headers, inject_key="engine-key")}
        self.assertNotIn("origin", injected)
        self.assertNotIn("referer", injected)
        self.assertNotIn("host", injected)
        self.assertNotIn("cookie", injected)
        self.assertNotIn("x-strata-session", injected)
        self.assertNotIn("authorization", injected)
        self.assertEqual(injected.get("content-type"), "application/json")
        self.assertEqual(injected.get("x-custom"), "keep-me")

        # API-token path (no injected key): caller Authorization preserved, origin/referer still dropped
        passthrough = {k.lower(): v for k, v in rag_proxy.filter_upstream_headers(headers)}
        self.assertEqual(passthrough.get("authorization"), "Bearer caller-key")
        self.assertNotIn("origin", passthrough)
        self.assertNotIn("referer", passthrough)

        # Backend-specific api_key behaves like session injection
        backend = {k.lower(): v for k, v in rag_proxy.filter_upstream_headers(headers, backend_has_key=True)}
        self.assertNotIn("authorization", backend)
        self.assertNotIn("origin", backend)

    def test_ws_upgrade_proxy_helpers_and_auth_gate(self):
        runtime_dir = "/home/cloud/platform/gateway/runtime"
        if runtime_dir not in sys.path:
            sys.path.insert(0, runtime_dir)
        import rag_proxy

        ws_headers = {
            "Host": "ai.ssemarket.cn",
            "Connection": "Upgrade",
            "Upgrade": "websocket",
            "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ==",
            "Sec-WebSocket-Version": "13",
            "Sec-WebSocket-Protocol": "chat",
            "Origin": "https://ai.ssemarket.cn",
            "Referer": "https://ai.ssemarket.cn/omni",
            "Cookie": "ssecho_session=abc",
            "Authorization": "Bearer caller-key",
            "X-Strata-Session": "sess-1",
        }
        self.assertTrue(rag_proxy.is_ws_upgrade_request("GET", "/backend", ws_headers))
        self.assertTrue(rag_proxy.is_ws_upgrade_request("GET", "/v1/realtime?x=1", ws_headers))
        self.assertFalse(rag_proxy.is_ws_upgrade_request("GET", "/v1/chat/completions", ws_headers))
        self.assertFalse(rag_proxy.is_ws_upgrade_request("POST", "/backend", ws_headers))
        self.assertFalse(rag_proxy.is_ws_upgrade_request("GET", "/backend", {**ws_headers, "Connection": "keep-alive"}))

        # Build raw upstream Upgrade request (session path: gateway injects engine key)
        req = rag_proxy.build_ws_upstream_request(
            "/backend?x=1", ws_headers, "http://127.0.0.1:8093",
            inject_key="engine-key",
        ).decode("latin-1")
        self.assertTrue(req.startswith("GET /backend?x=1 HTTP/1.1\r\n"))
        self.assertIn("Host: 127.0.0.1:8093\r\n", req)
        self.assertIn("Connection: Upgrade\r\n", req)
        self.assertIn("Upgrade: websocket\r\n", req)
        self.assertIn("Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n", req)
        self.assertIn("Sec-WebSocket-Version: 13\r\n", req)
        self.assertIn("Sec-WebSocket-Protocol: chat\r\n", req)
        self.assertIn("X-Api-Key: engine-key\r\n", req)
        for forbidden in ("Origin:", "Referer:", "Cookie:", "Authorization:", "ai.ssemarket.cn"):
            self.assertNotIn(forbidden, req)

        # API-token path: client's own credential is preserved, browser origins still stripped
        req_tok = rag_proxy.build_ws_upstream_request(
            "/v1/realtime", ws_headers, "http://127.0.0.1:8093",
        ).decode("latin-1")
        self.assertIn("Authorization: Bearer caller-key\r\n", req_tok)
        self.assertNotIn("Origin:", req_tok)
        self.assertNotIn("Referer:", req_tok)

        # Auth gate: session or valid API key only; unauthenticated always rejected
        class _FakeWS:
            def __init__(self, headers, sess=None):
                self.headers = headers
                self._sess = sess

            def _session(self):
                return self._sess

        old_key = rag_proxy.API_KEY
        try:
            rag_proxy.API_KEY = "unit-key"
            self.assertFalse(rag_proxy.Handler._ws_allowed(_FakeWS({})))
            self.assertFalse(rag_proxy.Handler._ws_allowed(_FakeWS({"Authorization": "Bearer wrong"})))
            self.assertTrue(rag_proxy.Handler._ws_allowed(_FakeWS({"x-api-key": "unit-key"})))
            self.assertTrue(rag_proxy.Handler._ws_allowed(_FakeWS({}, sess={"sub": "u1"})))
            rag_proxy.API_KEY = ""
            self.assertFalse(rag_proxy.Handler._ws_allowed(_FakeWS({})))
            self.assertTrue(rag_proxy.Handler._ws_allowed(_FakeWS({}, sess={"sub": "u1"})))
        finally:
            rag_proxy.API_KEY = old_key

        # Validate 101 handshake helpers: exact accept passes, missing Upgrade/accept fails
        key = "dGhlIHNhbXBsZSBub25jZQ=="
        accept = rag_proxy.ws_accept_value(key)
        good = (f"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                f"Connection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n").encode()
        ok, code, why, _ = rag_proxy.validate_ws_upstream_response(good, key)
        self.assertTrue(ok, why)
        self.assertEqual(code, 101)
        bad = b"HTTP/1.1 101 Switching Protocols\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n"
        ok2, code2, why2, _ = rag_proxy.validate_ws_upstream_response(bad, key)
        self.assertFalse(ok2)
        self.assertEqual(code2, 101)
        self.assertTrue(why2)


    def test_ws_client_deframer_reassembles_chrome_fragments(self):
        """Chrome fragments messages > ~131KB into continuation frames; gateway must reassemble them."""
        runtime_dir = "/home/cloud/platform/gateway/runtime"
        if runtime_dir not in sys.path:
            sys.path.insert(0, runtime_dir)
        import rag_proxy

        def mframe(opcode, payload, fin=True, mask=b"\x01\x02\x03\x04"):
            b1 = (0x80 if fin else 0) | (opcode & 0x0f)
            n = len(payload)
            if n < 126:
                hdr = bytes([b1, 0x80 | n])
            elif n < 65536:
                hdr = bytes([b1, 0x80 | 126]) + n.to_bytes(2, "big")
            else:
                hdr = bytes([b1, 0x80 | 127]) + n.to_bytes(8, "big")
            return hdr + mask + bytes(c ^ mask[i & 3] for i, c in enumerate(payload))

        d = rag_proxy.WsClientDeframer()
        full = b'{"type":"input.append","input":{"x":"' + b"A" * 300000 + b'"}}'
        f1 = mframe(1, full[:131000], fin=False)
        f2 = mframe(0, full[131000:262000], fin=False)
        f3 = mframe(0, full[262000:], fin=True)
        # split feeds arbitrarily (partial frames)
        out = []
        for chunk in (f1[:777], f1[777:], f2[:5], f2[5:], f3):
            out += d.feed(chunk)
        self.assertEqual(len(out), 1, "fragmented message must become exactly one frame")
        self.assertEqual(d.reassembled, 1)
        frame = out[0]
        self.assertEqual(frame[0], 0x81, "single FIN text frame")
        n = frame[1] & 0x7F
        pos = 2
        if n == 126:
            n = int.from_bytes(frame[2:4], "big"); pos = 4
        elif n == 127:
            n = int.from_bytes(frame[2:10], "big"); pos = 10
        self.assertEqual(n, len(full))
        self.assertEqual(frame[pos:], full)

        # Unfragmented frame passes through byte-identical; ping passes through during fragmentation
        d2 = rag_proxy.WsClientDeframer()
        one = mframe(1, b'{"type":"session.init"}', fin=True)
        self.assertEqual(d2.feed(one), [one])
        ping = mframe(9, b"hi", fin=True)
        out2 = d2.feed(mframe(1, b"ab", fin=False)) + d2.feed(ping) + d2.feed(mframe(0, b"cd", fin=True))
        self.assertEqual(len(out2), 2)
        self.assertEqual(out2[0], ping)
        self.assertEqual(out2[1], rag_proxy._encode_ws_frame(1, b"abcd"))


if __name__ == "__main__":
    unittest.main()
