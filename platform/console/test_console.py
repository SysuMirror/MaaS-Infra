"""Unit tests for platform.console (auth, log safety, routes, and ops)."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

if "/home/cloud" not in sys.path:
    sys.path.insert(0, "/home/cloud")
if "/home/cloud/platform" not in sys.path:
    sys.path.insert(1, "/home/cloud/platform")

from console.auth import ConsoleAuth, COOKIE_NAME
from console.ops import ConsoleOps
from console.routes import handle_infra_request, is_infra_path


class _MockHandler:
    def __init__(self, method: str = "GET", headers: dict | None = None, body: bytes = b""):
        self.command = method
        self.headers = dict(headers or {})
        if body and "Content-Length" not in self.headers:
            self.headers["Content-Length"] = str(len(body))
        self.rfile = io.BytesIO(body)
        self.wfile = io.BytesIO()
        self.client_address = ("127.0.0.1", 12345)
        self.status = 0
        self.resp_headers: dict[str, str] = {}

    def send_response(self, code: int):
        self.status = code

    def send_header(self, k: str, v: str):
        self.resp_headers[k] = v

    def end_headers(self):
        pass

    def json(self):
        return json.loads(self.wfile.getvalue().decode("utf-8"))


class TestConsoleAuth(unittest.TestCase):
    def test_token_and_cookie_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            tf = Path(td) / "token.txt"
            auth = ConsoleAuth(token_file=tf, env_token="")
            self.assertTrue(tf.exists())
            tok = tf.read_text().strip()
            self.assertTrue(auth.verify_token(tok))
            self.assertFalse(auth.verify_token("wrong-token"))

            cv = auth.issue_cookie_value(now=1000.0)
            self.assertTrue(auth.verify_cookie_value(cv, now=1500.0))
            self.assertFalse(auth.verify_cookie_value(cv, now=1000.0 + 13 * 3600))
            self.assertFalse(auth.verify_cookie_value(cv + "x", now=1500.0))

            ok, actor = auth.check_request({"Cookie": f"{COOKIE_NAME}={auth.issue_cookie_value()}"})
            self.assertTrue(ok)
            self.assertEqual(actor, "admin-session")
            ok2, actor2 = auth.check_request({"Authorization": f"Bearer {tok}"})
            self.assertTrue(ok2)
            self.assertEqual(actor2, "bearer-token")

    def test_login_rate_limit(self):
        with tempfile.TemporaryDirectory() as td:
            auth = ConsoleAuth(token_file=Path(td) / "t.txt", env_token="secret123")
            for _ in range(8):
                self.assertTrue(auth.check_rate_limit("1.2.3.4"))
                auth.record_fail("1.2.3.4")
            self.assertFalse(auth.check_rate_limit("1.2.3.4"))
            self.assertTrue(auth.check_rate_limit("5.6.7.8"))


class TestConsoleRoutesAndSafety(unittest.TestCase):
    def test_path_matching(self):
        self.assertTrue(is_infra_path("/infra"))
        self.assertTrue(is_infra_path("/infra/"))
        self.assertTrue(is_infra_path("/api/infra/overview"))
        self.assertFalse(is_infra_path("/v1/chat/completions"))
        self.assertFalse(is_infra_path("/"))

    def test_auth_gate_and_login_flow(self):
        with tempfile.TemporaryDirectory() as td:
            auth = ConsoleAuth(token_file=Path(td) / "t.txt", env_token="tok-xyz")
            ops = ConsoleOps()

            # Unauthenticated overview -> 401
            h = _MockHandler("GET")
            self.assertTrue(handle_infra_request(h, "GET", "/api/infra/overview", auth=auth, ops=ops))
            self.assertEqual(h.status, 401)

            # HTML shell -> 200
            h_ui = _MockHandler("GET")
            self.assertTrue(handle_infra_request(h_ui, "GET", "/infra", auth=auth, ops=ops))
            self.assertEqual(h_ui.status, 200)
            self.assertIn(b"SysuMirror AI Infra Console", h_ui.wfile.getvalue())

            # Login bad token -> 401
            h_bad = _MockHandler("POST", body=json.dumps({"token": "nope"}).encode())
            handle_infra_request(h_bad, "POST", "/api/infra/login", auth=auth, ops=ops)
            self.assertEqual(h_bad.status, 401)

            # Login good token -> 200 + Set-Cookie
            h_ok = _MockHandler("POST", body=json.dumps({"token": "tok-xyz"}).encode())
            handle_infra_request(h_ok, "POST", "/api/infra/login", auth=auth, ops=ops)
            self.assertEqual(h_ok.status, 200)
            self.assertIn(COOKIE_NAME + "=", h_ok.resp_headers.get("Set-Cookie", ""))

            # Traversal rejected on benchmark & unknown log rejected
            h_trav = _MockHandler("GET", headers={"Authorization": "Bearer tok-xyz"})
            handle_infra_request(h_trav, "GET", "/api/infra/benchmarks/../../etc/passwd", auth=auth, ops=ops)
            self.assertEqual(h_trav.status, 400)

            h_log = _MockHandler("GET", headers={"Authorization": "Bearer tok-xyz"})
            handle_infra_request(h_log, "GET", "/api/infra/logs?source=../../etc/passwd", auth=auth, ops=ops)
            self.assertEqual(h_log.status, 400)

            # Disallowed env key rejected
            h_env = _MockHandler("POST", headers={"Authorization": "Bearer tok-xyz"},
                                 body=json.dumps({"updates": {"LD_PRELOAD": "/tmp/evil.so"}, "dry_run": True}).encode())
            handle_infra_request(h_env, "POST", "/api/infra/config/env", auth=auth, ops=ops)
            self.assertEqual(h_env.status, 400)


if __name__ == "__main__":
    unittest.main()
