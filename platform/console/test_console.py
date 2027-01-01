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
            self.assertIn(b"Mirror", body_html)
            self.assertIn(b"/infra/assets/", body_html)

            # Omni Lab page: /omni HTML (own CSP allows blob/media), assets, traversal guard, 404
            h_omni = _MockHandler("GET")
            self.assertTrue(handle_infra_request(h_omni, "GET", "/omni", auth=auth, ops=ops))
            self.assertEqual(h_omni.status, 200)
            omni_html = h_omni.wfile.getvalue()
            self.assertIn(b"/omni/assets/", omni_html)
            omni_csp = h_omni.resp_headers.get("Content-Security-Policy", "")
            self.assertIn("media-src 'self' blob: data:", omni_csp)
            omni_assets = list(Path("/home/cloud/platform/console/dist/omni/assets").glob("*.js"))
            self.assertTrue(omni_assets, "expected built Omni JS asset in dist/omni/assets")
            h_oa = _MockHandler("GET")
            self.assertTrue(handle_infra_request(h_oa, "GET", f"/omni/assets/{omni_assets[0].name}", auth=auth, ops=ops))
            self.assertEqual(h_oa.status, 200)
            h_ot = _MockHandler("GET")
            self.assertTrue(handle_infra_request(h_ot, "GET", "/omni/assets/../index.html", auth=auth, ops=ops))
            self.assertEqual(h_ot.status, 400)
            h_o404 = _MockHandler("GET")
            self.assertTrue(handle_infra_request(h_o404, "GET", "/omni/nope", auth=auth, ops=ops))
            self.assertEqual(h_o404.status, 404)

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

            # Token ledger query endpoint (public read-only GET; filter passthrough)
            from unittest import mock as _mock
            with _mock.patch.object(ops, "get_token_ledger", return_value={"available": True, "summary": {}, "grand_total": {}}) as _m_tl:
                h_tok = _MockHandler("GET")
                handle_infra_request(
                    h_tok, "GET",
                    "/api/infra/tokens?period=qwen4_unc_q8&from=2026-12-25&to=2026-12-27&model=qwen4-35ba3b",
                    oauth_session_fn=lambda: sso_claims, auth=auth, ops=ops,
                )
                self.assertEqual(h_tok.status, 200)
                self.assertEqual(h_tok.json()["data"]["available"], True)
                _m_tl.assert_called_once_with(
                    period="qwen4_unc_q8", date_from="2026-12-25", date_to="2026-12-27", model="qwen4-35ba3b"
                )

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


class TestActionPresetsAndRunner(unittest.TestCase):
    def test_validate_config_and_summary(self):
        from console.test_runner import TestRunner, validate_config, summarize_items
        with tempfile.TemporaryDirectory() as td:
            r = TestRunner(runs_dir=Path(td) / "runs")
            ids = [p["id"] for p in r.presets()["presets"]]
            self.assertEqual(ids, ["concurrent_prompt", "concurrent_tool", "concurrent_mixed", "concurrent_long", "claude_procs"])
            self.assertEqual(validate_config("concurrent_prompt", {"concurrency": 3, "max_tokens": 64})["concurrency"], 3)
            self.assertEqual(validate_config("concurrent_tool", {"concurrency": 2})["prompt_size"], "short")
            self.assertEqual(validate_config("claude_procs", {"processes": 2, "tools": "none"})["processes"], 2)
            for preset, bad in (
                ("concurrent_prompt", {"concurrency": 0}),
                ("concurrent_prompt", {"concurrency": 99}),
                ("concurrent_long", {"concurrency": 9}),
                ("claude_procs", {"processes": 9}),
                ("claude_procs", {"prompt_preset": "custom", "custom_prompt": ""}),
                ("unknown", {}),
            ):
                with self.assertRaises(ValueError, msg=f"{preset} {bad}"):
                    validate_config(preset, bad)
        summary = summarize_items(
            [
                {"ok": True, "kind": "prompt", "ttft_s": 0.2, "speed_tok_s": 100.0, "completion_tokens": 100, "prompt_tokens": 50, "wall_s": 1.2},
                {"ok": True, "kind": "tool", "ttft_s": 0.4, "speed_tok_s": 80.0, "completion_tokens": 80, "prompt_tokens": 60, "wall_s": 1.5},
                {"ok": False, "kind": "prompt", "error": "boom", "ttft_s": 0.0, "speed_tok_s": 0.0, "completion_tokens": 0, "prompt_tokens": 0, "wall_s": 0.1},
            ],
            wall_s=2.0,
        )
        self.assertEqual(summary["total"], 3)
        self.assertEqual(summary["ok"], 2)
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(summary["aggregate_tok_s"], 90.0)
        self.assertEqual(summary["ttft_s"]["p50"], 0.3)

    def test_test_routes_admin_only_and_validation(self):
        from unittest import mock
        from console.test_runner import TestRunner
        with tempfile.TemporaryDirectory() as td:
            auth = ConsoleAuth(token_file=Path(td) / "t.txt", admins_file=Path(td) / "a.json", env_token="tok-xyz")
            ops = ConsoleOps(audit_log=Path(td) / "audit.jsonl")
            ops.test_runner = TestRunner(runs_dir=Path(td) / "runs")
            h_guest = _MockHandler("GET")
            handle_infra_request(h_guest, "GET", "/api/infra/test/presets", auth=auth, ops=ops)
            self.assertEqual(h_guest.status, 403)
            h_gpost = _MockHandler("POST", body=b'{"preset_id":"concurrent_prompt"}')
            handle_infra_request(h_gpost, "POST", "/api/infra/test/runs", auth=auth, ops=ops)
            self.assertEqual(h_gpost.status, 403)

            h_ok = _MockHandler("GET", headers={"Authorization": "Bearer tok-xyz"})
            handle_infra_request(h_ok, "GET", "/api/infra/test/presets", auth=auth, ops=ops)
            self.assertEqual(h_ok.status, 200)
            self.assertTrue(h_ok.json()["ok"])
            self.assertTrue(h_ok.json()["data"]["presets"])

            h_bad = _MockHandler("POST", headers={"Authorization": "Bearer tok-xyz"},
                                 body=json.dumps({"preset_id": "nope", "config": {}}).encode())
            handle_infra_request(h_bad, "POST", "/api/infra/test/runs", auth=auth, ops=ops)
            self.assertEqual(h_bad.status, 400)

            h_bad2 = _MockHandler("POST", headers={"Authorization": "Bearer tok-xyz"},
                                  body=json.dumps({"preset_id": "concurrent_prompt", "config": {"concurrency": 99}}).encode())
            handle_infra_request(h_bad2, "POST", "/api/infra/test/runs", auth=auth, ops=ops)
            self.assertEqual(h_bad2.status, 400)

            fake_rec = {"id": "test-fake", "preset_id": "concurrent_prompt", "preset_name": "并发 Prompt", "config": {}, "state": "queued", "summary": None}
            with mock.patch.object(ops.test_runner, "start", return_value=fake_rec) as fake_start:
                h_start = _MockHandler("POST", headers={"Authorization": "Bearer tok-xyz"},
                                       body=json.dumps({"preset_id": "concurrent_prompt", "config": {"concurrency": 2}}).encode())
                handle_infra_request(h_start, "POST", "/api/infra/test/runs", auth=auth, ops=ops)
                self.assertEqual(h_start.status, 200)
                self.assertEqual(h_start.json()["data"]["id"], "test-fake")
                self.assertTrue(fake_start.called)

            h_miss = _MockHandler("GET", headers={"Authorization": "Bearer tok-xyz"})
            handle_infra_request(h_miss, "GET", "/api/infra/test/runs/nope", auth=auth, ops=ops)
            self.assertEqual(h_miss.status, 404)

            h_cancel = _MockHandler("POST", headers={"Authorization": "Bearer tok-xyz"}, body=b"{}")
            handle_infra_request(h_cancel, "POST", "/api/infra/test/runs/nope/cancel", auth=auth, ops=ops)
            self.assertEqual(h_cancel.status, 404)


class TestTokenLedger(unittest.TestCase):
    def _make_db(self, td: Path) -> Path:
        import sqlite3
        from console import token_ledger as tl

        db = td / "infer.db"
        con = sqlite3.connect(str(db))
        con.execute(
            """CREATE TABLE infer(
                 id TEXT, ts REAL, iso TEXT, model TEXT, lane_label TEXT, state TEXT, http_status INTEGER,
                 prompt_tokens INTEGER, cached_tokens INTEGER, completion_tokens INTEGER,
                 ttft_ms REAL, decode_tok_s REAL, total_ms REAL)"""
        )
        rows = [
            # ts, lane_label, model, state, http_status, p, c, o, ttft, dec, id
            (tl.B1 - 100, "普道", "strata-b", "completed", 200, 100, 20, 10, 200.0, 90.0, "r-q38-1"),
            (tl.B1 - 50, "快道", "strata-a", "completed", 200, 50, 0, 5, 100.0, 80.0, "r-q38-2"),
            (tl.B1 - 1000, "xiaoqiu", "xiaoqiu", "completed", 200, 40, 0, 4, 50.0, 60.0, "r-xq"),
            (tl.B1 - 500, "strata", "strata", "completed", 200, 70, 0, 0, None, None, "r-other"),
            (tl.HY4_START + 10, "快道", "strata-a", "completed", 200, 30, 0, 7, 70.0, 50.0, "r-hy4"),
            (tl.B1 + 10, "Qwen4 池", "qwen4-35ba3b", "completed", 200, 1000, 500, 100, 300.0, 150.0, "r-q4iq3"),
            (tl.B1 + 20, "Qwen4 池", "qwen4-35ba3b", "error", None, None, None, None, None, None, "r-err"),
            (tl.B2 + 10, "Qwen4 池", "qwen4-35ba3b", "completed", 200, 2000, 1500, 200, 400.0, 170.0, "r-q4"),
            (tl.B3 + 10, "Qwen4 池", "qwen4-35ba3b", "completed", 200, 3000, 2000, 300, 500.0, 180.0, "r-q8"),
        ]
        for i, (ts, ll, model, state, http, p, c, o, ttft, dec, rid) in enumerate(rows):
            con.execute(
                "INSERT INTO infer(id, ts, iso, model, lane_label, state, http_status, prompt_tokens, "
                "cached_tokens, completion_tokens, ttft_ms, decode_tok_s, total_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (rid, ts, "2026-12-27 00:00:00", model, ll, state, http, p, c, o, ttft, dec, 1000.0),
            )
        con.commit()
        con.close()
        return db

    def test_periods_totals_and_filters(self):
        from console.token_ledger import get_token_ledger
        with tempfile.TemporaryDirectory() as td:
            db = self._make_db(Path(td))
            d = get_token_ledger(db_path=db)
            self.assertTrue(d["available"])
            g = d["grand_total"]
            self.assertEqual(g["requests"], 9)
            self.assertEqual(g["completion_tokens"], 10 + 5 + 4 + 0 + 7 + 100 + 200 + 300)
            self.assertEqual(g["prompt_tokens"], 100 + 50 + 40 + 70 + 30 + 1000 + 2000 + 3000)
            self.assertEqual(g["cached_tokens"], 20 + 500 + 1500 + 2000)
            self.assertEqual(g["total_tokens"], g["prompt_tokens"] + g["completion_tokens"])
            self.assertEqual(g["errors"], 1)
            self.assertEqual(g["missing_token_rows"], 1)
            pm = {p["id"]: p["stats"] for p in d["periods"]}
            self.assertEqual(pm["qwen38"]["requests"], 2)
            self.assertEqual(pm["qwen38"]["completion_tokens"], 15)
            self.assertEqual(pm["xiaoqiu"]["completion_tokens"], 4)
            self.assertEqual(pm["hy4"]["completion_tokens"], 7)
            self.assertEqual(pm["other"]["prompt_tokens"], 70)
            self.assertEqual(pm["qwen4_iq3"]["requests"], 2)
            self.assertEqual(pm["qwen4_iq3"]["completion_tokens"], 100)
            self.assertEqual(pm["qwen4_unc_q4"]["completion_tokens"], 200)
            self.assertEqual(pm["qwen4_unc_q8"]["completion_tokens"], 300)
            self.assertTrue(d["coverage"]["note"])
            self.assertEqual(d["filters"]["models"][:1], ["qwen4-35ba3b"])

            # Filter by period
            f = get_token_ledger(period="qwen4_unc_q8", db_path=db)
            self.assertTrue(f["filters"]["active"])
            self.assertEqual(f["summary"]["requests"], 1)
            self.assertEqual(f["summary"]["completion_tokens"], 300)
            self.assertEqual(len(f["daily"]), 1)

            # Filter by requested model alias
            f2 = get_token_ledger(model="qwen4-35ba3b", db_path=db)
            self.assertEqual(f2["summary"]["requests"], 4)
            self.assertEqual(f2["summary"]["completion_tokens"], 600)
            self.assertEqual(len(f2["by_model"]), 1)

            # Date range filter (Beijing day 2026-12-12 contains B2 row)
            d2 = "2026-12-12"
            f3 = get_token_ledger(date_from=d2, date_to=d2, db_path=db)
            self.assertEqual(f3["summary"]["requests"], 1)
            self.assertEqual(f3["summary"]["completion_tokens"], 200)
            self.assertEqual(f3["daily"][0]["date"], d2)

            with self.assertRaises(ValueError):
                get_token_ledger(period="nope", db_path=db)
            with self.assertRaises(ValueError):
                get_token_ledger(date_from="bad-date", db_path=db)

    def test_cached_tokens_clamped_to_prompt(self):
        """cached_tokens is a strict subset of prompt_tokens; engine over-reports must not exceed 100%."""
        import sqlite3
        from console.token_ledger import get_token_ledger

        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "infer.db"
            con = sqlite3.connect(str(db))
            con.execute(
                """CREATE TABLE infer(
                     id TEXT, ts REAL, iso TEXT, model TEXT, lane_label TEXT, state TEXT, http_status INTEGER,
                     prompt_tokens INTEGER, cached_tokens INTEGER, completion_tokens INTEGER,
                     ttft_ms REAL, decode_tok_s REAL, total_ms REAL)"""
            )
            con.execute(
                "INSERT INTO infer(id, ts, iso, model, lane_label, state, http_status, prompt_tokens, "
                "cached_tokens, completion_tokens, ttft_ms, decode_tok_s, total_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("r-over", 1798728000.0, "2026-12-31 00:00:00", "qwen4-35ba3b", "Qwen4 池", "completed", 200,
                 100, 180, 25, 100.0, 80.0, 500.0),
            )
            con.commit()
            con.close()
            d = get_token_ledger(db_path=db)
            g = d["grand_total"]
            self.assertEqual(g["prompt_tokens"], 100)
            self.assertEqual(g["cached_tokens"], 100)
            self.assertLessEqual(g["prefix_hit_pct"], 100.0)
            self.assertEqual(g["total_tokens"], 125)
            self.assertTrue(any("累计消耗" in n for n in d["notes"]))


if __name__ == "__main__":
    unittest.main()
