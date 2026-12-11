"""Unit tests for maas.vision.client."""
from __future__ import annotations

import sys
import unittest

if "/home/cloud" not in sys.path:
    sys.path.insert(0, "/home/cloud")

from maas.vision.client import (
    build_forward_headers,
    is_face_path,
    resolve_face_max_body,
    resolve_face_upstream,
)


class TestVisionClient(unittest.TestCase):
    def test_is_face_path(self):
        self.assertTrue(is_face_path("/face"))
        self.assertTrue(is_face_path("/face/health"))
        self.assertTrue(is_face_path("/face/verify?foo=1"))
        self.assertFalse(is_face_path("/facebook"))
        self.assertFalse(is_face_path("/v1/models"))

    def test_config_resolution(self):
        self.assertEqual(resolve_face_upstream({}), "http://127.0.0.1:8095")
        self.assertEqual(resolve_face_upstream({"face_upstream": "http://127.0.0.1:9999/"}), "http://127.0.0.1:9999")
        self.assertEqual(resolve_face_max_body({"face_max_body_mb": 32}), 32 * 1024 * 1024)

    def test_forward_headers_filtering(self):
        hdrs = {
            "Content-Type": "application/json",
            "Authorization": "Bearer secret",
            "Cookie": "should-not-leak=1",
            "X-Forwarded-For": "10.0.0.1",
            "Host": "ai.ssemarket.cn",
        }
        out = build_forward_headers(hdrs, "127.0.0.1")
        self.assertEqual(out["Content-Type"], "application/json")
        self.assertEqual(out["Authorization"], "Bearer secret")
        self.assertNotIn("Cookie", out)
        self.assertEqual(out["X-Forwarded-For"], "10.0.0.1, 127.0.0.1")
        self.assertEqual(out["X-Forwarded-Proto"], "https")
        self.assertEqual(out["X-Forwarded-Host"], "ai.ssemarket.cn")


if __name__ == "__main__":
    unittest.main()
