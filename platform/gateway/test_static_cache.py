"""Unit tests for StaticAssetCache and pooled RagHTTPServer."""
from __future__ import annotations

import http.client
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import sys
sys.path.insert(0, "/home/cloud")
if "/home/cloud/platform" not in sys.path: sys.path.insert(1, "/home/cloud/platform")

from gateway.static_cache import StaticAssetCache
from gateway.http_server import RagHTTPServer


class TestStaticAssetCache(unittest.TestCase):
    def test_serve_and_etag_and_security(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "fonts").mkdir()
            (root / "index.html").write_text("<html>ok</html>", encoding="utf-8")
            (root / "tokens.css").write_text(":root{--a:1;}", encoding="utf-8")
            (root / "logo.svg").write_text("<svg/>", encoding="utf-8")
            (root / "app-123.js").write_text("console.log(1);", encoding="utf-8")
            (root / "fonts" / "outfit.woff2").write_bytes(b"WOF2DATA")
            (root / "secret.py").write_text("SECRET=1", encoding="utf-8")

            c = StaticAssetCache(web_root=root, stat_interval_s=0.05)
            self.assertTrue(c.enabled)
            self.assertGreaterEqual(c.prewarm(), 5)

            code, hdrs, body = c.get("/")
            self.assertEqual(code, 200)
            self.assertEqual(hdrs["Content-Type"], "text/html; charset=utf-8")
            self.assertEqual(body, b"<html>ok</html>")

            # ETag -> 304
            code304, _, body304 = c.get("/", if_none_match=hdrs["ETag"])
            self.assertEqual(code304, 304)
            self.assertEqual(body304, b"")

            # CSS / SVG / JS / WOFF2
            code, hdrs, body = c.get("/web/tokens.css")
            self.assertEqual(code, 200)
            self.assertEqual(hdrs["Content-Type"], "text/css; charset=utf-8")
            self.assertEqual(hdrs["Cache-Control"], "no-cache")

            code, hdrs, body = c.get("/fonts/outfit.woff2")
            self.assertEqual(code, 200)
            self.assertEqual(hdrs["Content-Type"], "font/woff2")
            self.assertEqual(hdrs["Cache-Control"], "max-age=86400")
            self.assertEqual(body, b"WOF2DATA")

            # Path traversal & disallowed extension -> 404
            for bad in ("/web/../secret.py", "/web/secret.py", "/web/a/b.css", "/fonts/../../etc/passwd", "/fonts/x.ttf"):
                code, _, _ = c.get(bad)
                self.assertEqual(code, 404, f"expected 404 for {bad}")

            # Refresh after stat_interval_s
            time.sleep(0.06)
            (root / "tokens.css").write_text(":root{--a:2;}", encoding="utf-8")
            code, _, body = c.get("/web/tokens.css")
            self.assertEqual(code, 200)
            self.assertEqual(body, b":root{--a:2;}")

    def test_pooled_http_server(self):
        class _H(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")
            def log_message(self, *a):
                pass

        srv = RagHTTPServer(("127.0.0.1", 0), _H, max_connections=16, pool_workers=16)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            for _ in range(32):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                conn.request("GET", "/ping")
                r = conn.getresponse()
                self.assertEqual(r.status, 200)
                self.assertEqual(r.read(), b"ok")
                conn.close()
            st = srv.stats()
            self.assertEqual(st["rejected"], 0)
            self.assertEqual(st["pool_workers"], 16)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
