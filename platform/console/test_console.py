"""Unit tests for platform.console (auth, SSO allowlist, log safety, routes, and ops)."""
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
            af = Path(td) / "admins.json"
            auth = ConsoleAuth(token_file=tf, admins_file=af, env_token="")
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

    def test_sso_allowlist_and_non_admin_denied(self):
        with tempfile.TemporaryDirectory() as td:
            auth = ConsoleAuth(token_file=Path(td) / "t.txt", admins_file=Path(td) / "a.json", env_token="tok-1")
            student = {"sub": "999", "name": "普通同学"}
            admin = {"sub": "799", "name": "管理员"}

            # Initially neither is whitelisted
            self.assertFalse(auth.check_request({}, oauth_claims=student)[0])
            self.assertFalse(auth.check_request({}, oauth_claims=admin)[0])

            # Add admin -> SSO passes automatically, student still denied!
            auth.add_admin("799", name="管理员", added_by="test")
            ok_adm, actor = auth.check_request({}, oauth_claims=admin)
            self.assertTrue(ok_adm)
            self.assertIn("799", actor)
            self.assertFalse(auth.check_request({}, oauth_claims=student)[0])

            # Remove admin -> denied again
            auth.remove_admin("799")
            self.assertFalse(auth.check_request({}, oauth_claims=admin)[0])

    def test_login_rate_limit(self):
        with tempfile.TemporaryDirectory() as td:
            auth = ConsoleAuth(token_file=Path(td) / "t.txt", admins_file=Path(td) / "a.json", env_token="secret123")
            for _ in range(8):
                self.assertTrue(auth.check_rate_limit("1.2.3.4"))
                auth.record_fail("1.2.3.4")
            self.assertFalse(auth.check_rate_limit("1.2.3.4"))
            self.assertTrue(auth.check_rate_limit("5.6.7.8"))


class TestConsoleRoutesAndSafety(unittest.TestCase):
    def test_path_matching(self):
        self.assertTrue(is_infra_path("/infra"))
        self.assertTrue(is_infra_path("/infra/"))
        self.assertTrue(is_infra_path("/infra/assets/index.js"))
        self.assertTrue(is_infra_path("/api/infra/overview"))
        self.assertFalse(is_infra_path("/v1/chat/completions"))
        self.assertFalse(is_infra_path("/"))

    def test_auth_gate_and_sso_self_bind(self):
        with tempfile.TemporaryDirectory() as td:
            auth = ConsoleAuth(token_file=Path(td) / "t.txt", admins_file=Path(td) / "a.json", env_token="tok-xyz")
            ops = ConsoleOps(audit_log=Path(td) / "audit.jsonl")
            sso_claims = {"sub": "561", "name": "测试管理员"}

            # Guest (unauthenticated) -> /me reports role=guest, public_readonly=True
            h_guest = _MockHandler("GET")
            handle_infra_request(h_guest, "GET", "/api/infra/me", auth=auth, ops=ops)
            self.assertEqual(h_guest.status, 200)
            self.assertEqual(h_guest.json()["role"], "guest")
            self.assertFalse(h_guest.json()["is_admin"])
            self.assertTrue(h_guest.json()["public_readonly"])

            # Logged into main site but not yet whitelisted -> role=user, public overview allowed (sanitized),
            # but sensitive GETs & ALL mutations return 403!
            h_me = _MockHandler("GET")
            handle_infra_request(h_me, "GET", "/api/infra/me", oauth_session_fn=lambda: sso_claims, auth=auth, ops=ops)
            self.assertEqual(h_me.status, 200)
            self.assertFalse(h_me.json()["authenticated"])
            self.assertEqual(h_me.json()["role"], "user")
            self.assertEqual(h_me.json()["sso_user"]["id"], "561")

            h_pub = _MockHandler("GET")
            handle_infra_request(h_pub, "GET", "/api/infra/overview", oauth_session_fn=lambda: sso_claims, auth=auth, ops=ops)
            self.assertEqual(h_pub.status, 200)
            self.assertEqual(h_pub.json()["data"]["active_jobs"], [])

            for admin_only_get in (
                "/api/infra/logs?source=strata-llm",
                "/api/infra/config",
                "/api/infra/admins",
                "/api/infra/audit",
                "/api/infra/jobs",
                "/api/infra/infer/requests/req-123",
            ):
                h_blk = _MockHandler("GET")
                handle_infra_request(h_blk, "GET", admin_only_get, oauth_session_fn=lambda: sso_claims, auth=auth, ops=ops)
                self.assertEqual(h_blk.status, 403, f"expected 403 on {admin_only_get}")

            for admin_only_post in (
                "/api/infra/service",
                "/api/infra/gpu/llm",
                "/api/infra/governance/cleanup",
                "/api/infra/diag",
                "/api/infra/agent/sessions/ops-1/confirm",
            ):
                h_mut = _MockHandler("POST", body=b"{}")
                handle_infra_request(h_mut, "POST", admin_only_post, oauth_session_fn=lambda: sso_claims, auth=auth, ops=ops)
                self.assertEqual(h_mut.status, 403, f"expected 403 on POST {admin_only_post}")

            # One-time token login with bind_sso=True -> automatically whitelists sub=561!
            h_bind = _MockHandler("POST", body=json.dumps({"token": "tok-xyz", "bind_sso": True}).encode())
            handle_infra_request(h_bind, "POST", "/api/infra/login", oauth_session_fn=lambda: sso_claims, auth=auth, ops=ops)
            self.assertEqual(h_bind.status, 200)
            self.assertTrue(h_bind.json()["bound_sso"])

            # Now even WITHOUT token or infra cookie, pure main-site SSO works!
            h_me2 = _MockHandler("GET")
            handle_infra_request(h_me2, "GET", "/api/infra/me", oauth_session_fn=lambda: sso_claims, auth=auth, ops=ops)
            self.assertTrue(h_me2.json()["authenticated"])
            self.assertTrue(h_me2.json()["sso_is_admin"])

            # HTML shell (Vite dist/index.html) -> 200 + immutable JS/CSS assets + traversal guard
            h_ui = _MockHandler("GET")
            self.assertTrue(handle_infra_request(h_ui, "GET", "/infra", auth=auth, ops=ops))
            self.assertEqual(h_ui.status, 200)
            body_html = h_ui.wfile.getvalue()
            self.assertIn(b"SysuMirror", body_html)
            self.assertIn(b"/infra/assets/", body_html)

            assets_dir = Path("/home/cloud/platform/console/dist/assets")
            js_files = list(assets_dir.glob("*.js"))
            self.assertTrue(js_files, "expected built Vite JS asset in dist/assets")
            h_js = _MockHandler("GET")
            self.assertTrue(handle_infra_request(h_js, "GET", f"/infra/assets/{js_files[0].name}", auth=auth, ops=ops))
            self.assertEqual(h_js.status, 200)
            self.assertIn("javascript", h_js.resp_headers.get("Content-Type", ""))
            self.assertIn("immutable", h_js.resp_headers.get("Cache-Control", ""))

            h_atrav = _MockHandler("GET")
            handle_infra_request(h_atrav, "GET", "/infra/assets/../../etc/passwd", auth=auth, ops=ops)
            self.assertEqual(h_atrav.status, 400)

            # Traversal rejected on benchmark & unknown log rejected
            h_trav = _MockHandler("GET", headers={"Authorization": "Bearer tok-xyz"})
            handle_infra_request(h_trav, "GET", "/api/infra/benchmarks/../../etc/passwd", auth=auth, ops=ops)
            self.assertEqual(h_trav.status, 400)

            h_log = _MockHandler("GET", headers={"Authorization": "Bearer tok-xyz"})
            handle_infra_request(h_log, "GET", "/api/infra/logs?source=../../etc/passwd", auth=auth, ops=ops)
            self.assertEqual(h_log.status, 400)

            # New v2 observability endpoints -> 200
            h_an = _MockHandler("GET", headers={"Authorization": "Bearer tok-xyz"})
            handle_infra_request(h_an, "GET", "/api/infra/infer/analytics?range=1h", auth=auth, ops=ops)
            self.assertEqual(h_an.status, 200)
            self.assertIn("summary", h_an.json()["data"])

            h_rq = _MockHandler("GET", headers={"Authorization": "Bearer tok-xyz"})
            handle_infra_request(h_rq, "GET", "/api/infra/infer/requests?limit=2", auth=auth, ops=ops)
            self.assertEqual(h_rq.status, 200)
            self.assertIn("items", h_rq.json()["data"])

            # Disallowed env key rejected
            h_env = _MockHandler("POST", headers={"Authorization": "Bearer tok-xyz"},
                                 body=json.dumps({"updates": {"LD_PRELOAD": "/tmp/evil.so"}, "dry_run": True}).encode())
            handle_infra_request(h_env, "POST", "/api/infra/config/env", auth=auth, ops=ops)
            self.assertEqual(h_env.status, 400)


    def test_infra_html_csp_headers(self):
        with tempfile.TemporaryDirectory() as td:
            auth = ConsoleAuth(token_file=Path(td) / "tok.txt", admins_file=Path(td) / "admins.json", env_token="tok-xyz")
            ops = ConsoleOps()
            h = _MockHandler("GET")
            handle_infra_request(h, "GET", "/infra", oauth_session_fn=lambda: None, auth=auth, ops=ops)
            if h.status == 200:
                csp = h.resp_headers.get("Content-Security-Policy", "")
                self.assertIn("script-src 'self'", csp)
                self.assertIn("object-src 'none'", csp)
                self.assertIn("frame-src 'none'", csp)
                self.assertEqual(h.resp_headers.get("Referrer-Policy"), "no-referrer")

    def test_search_302_anti_open_redirect(self):
        from unittest import mock
        from search.engine import SearchEngine
        from search.store import make_doc_id
        with tempfile.TemporaryDirectory() as td:
            auth = ConsoleAuth(token_file=Path(td) / "tok.txt", admins_file=Path(td) / "admins.json", env_token="tok-xyz")
            ops = ConsoleOps()
            eng = SearchEngine(db_path=Path(td) / "s.db", providers={})
            canon = eng.store.upsert_page(
                "https://github.com/sgl-project/sglang",
                title="SGLang",
                snippet="fast serving",
                source="github_repo",
            )
            did = make_doc_id(canon)
            with mock.patch("search.engine.get_search_engine", return_value=eng):
                # Valid registered doc_id -> 302 Found + exact Location + no-store + no-referrer + click count=1
                h_ok = _MockHandler("GET")
                handle_infra_request(h_ok, "GET", f"/api/infra/search/go/{did}", oauth_session_fn=lambda: None, auth=auth, ops=ops)
                self.assertEqual(h_ok.status, 302)
                self.assertEqual(h_ok.resp_headers.get("Location"), canon)
                self.assertEqual(h_ok.resp_headers.get("Cache-Control"), "no-store")
                self.assertEqual(h_ok.resp_headers.get("Referrer-Policy"), "no-referrer")
                self.assertEqual(eng.get_stats()["index"]["total_outbound_clicks"], 1)

                # Unregistered / forged / arbitrary URL -> 404 (prevents Open Redirect abuse!)
                for bad_path in (
                    "/api/infra/search/go/00000000000000",
                    "/api/infra/search/go/https://evil.example/?url=https://evil.example",
                    "/api/infra/search/go/abc?url=https://evil.example",
                ):
                    h_bad = _MockHandler("GET")
                    handle_infra_request(h_bad, "GET", bad_path, oauth_session_fn=lambda: None, auth=auth, ops=ops)
                    self.assertEqual(h_bad.status, 404, f"expected 404 for {bad_path}")
            eng.store.close()

    def test_guest_agent_proxy_scope(self):
        from unittest import mock
        import console.routes as rmod
        with tempfile.TemporaryDirectory() as td:
            auth = ConsoleAuth(token_file=Path(td) / "tok.txt", admins_file=Path(td) / "admins.json", env_token="tok-xyz")
            ops = ConsoleOps()
            captured = {}
            def fake_proxy(handler, method, sub, query="", *, role="guest", owner="guest:anon", extra_set_cookie=None):
                captured.update(role=role, owner=owner, sub=sub, cookie=extra_set_cookie)
                rmod._send_json(handler, 200, {"ok": True, "role": role, "owner": owner})

            with mock.patch.object(rmod, "_proxy_agent", side_effect=fake_proxy):
                h1 = _MockHandler("GET")
                handle_infra_request(h1, "GET", "/api/infra/agent/sessions", oauth_session_fn=lambda: None, auth=auth, ops=ops)
                self.assertEqual(h1.status, 200)
                self.assertEqual(captured["role"], "guest")
                self.assertTrue(captured["owner"].startswith("guest:"))
                self.assertIn("infra_guest_sid=", captured["cookie"] or "")

                h2 = _MockHandler("GET")
                handle_infra_request(h2, "GET", "/api/infra/agent/sessions", oauth_session_fn=lambda: {"sub": "561", "name": "visitor"}, auth=auth, ops=ops)
                self.assertEqual(h2.status, 200)
                self.assertEqual(captured["role"], "guest")
                self.assertEqual(captured["owner"], "sso:561")
                self.assertIsNone(captured["cookie"])

                h3 = _MockHandler("GET", headers={"Authorization": "Bearer tok-xyz"})
                handle_infra_request(h3, "GET", "/api/infra/agent/sessions", oauth_session_fn=lambda: None, auth=auth, ops=ops)
                self.assertEqual(h3.status, 200)
                self.assertEqual(captured["role"], "admin")
                self.assertEqual(captured["owner"], "admin")


if __name__ == "__main__":
    unittest.main()
