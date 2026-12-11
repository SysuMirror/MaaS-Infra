"""Unit tests for maas.llm.backends.registry."""
from __future__ import annotations

import sys
import unittest

if "/home/cloud" not in sys.path:
    sys.path.insert(0, "/home/cloud")

from maas.llm.backends.registry import BackendRegistry, BackendSpec


class TestBackendRegistry(unittest.TestCase):
    def test_legacy_gateway_config(self):
        cfg = {
            "upstreams": ["http://127.0.0.1:8093"],
            "model_routes": {
                "qwen4-35ba3b": "http://127.0.0.1:8093",
                "qwen3.8-flash": "http://127.0.0.1:8093",
            },
            "lane_labels": {"http://127.0.0.1:8093": "Qwen4 池"},
        }
        reg = BackendRegistry.from_gateway_config(cfg)
        b = reg.resolve_model("qwen4-35ba3b")
        self.assertIsNotNone(b)
        self.assertEqual(b.name, "Qwen4 池")
        self.assertEqual(b.kind, "strata")
        self.assertTrue(b.supports_strata_status)
        self.assertTrue(reg.is_strata("http://127.0.0.1:8093"))
        models = reg.list_models(1000)
        self.assertEqual({m["id"] for m in models}, {"qwen4-35ba3b", "qwen3.8-flash"})
        self.assertTrue(all(m["owned_by"] == "strata" for m in models))

    def test_declarative_vllm_and_openai_compat_backends(self):
        cfg = {
            "upstreams": ["http://127.0.0.1:8093"],
            "model_routes": {"qwen4-35ba3b": "http://127.0.0.1:8093"},
            "lane_labels": {"http://127.0.0.1:8093": "Qwen4 池"},
            "backends": [
                {
                    "name": "vllm-coder",
                    "kind": "vllm",
                    "base_url": "http://127.0.0.1:8096/",
                    "models": ["qwen-coder-vllm", "coder-alias"],
                    "upstream_model": "Qwen/Qwen2.5-Coder-7B-Instruct",
                    "health_path": "/health",
                    "capabilities": {"vision": False, "tools": True},
                }
            ],
        }
        reg = BackendRegistry.from_gateway_config(cfg)
        v = reg.resolve_model("qwen-coder-vllm")
        self.assertIsNotNone(v)
        self.assertEqual(v.kind, "vllm")
        self.assertEqual(v.base_url, "http://127.0.0.1:8096")
        self.assertEqual(v.upstream_model, "Qwen/Qwen2.5-Coder-7B-Instruct")
        self.assertFalse(v.supports_strata_status)
        self.assertFalse(reg.is_strata("http://127.0.0.1:8096"))
        self.assertEqual(reg.resolve_model("coder-alias").name, "vllm-coder")

        listed = {m["id"]: m for m in reg.list_models(1234)}
        self.assertEqual(listed["qwen4-35ba3b"]["owned_by"], "strata")
        self.assertEqual(listed["qwen-coder-vllm"]["owned_by"], "vllm")
        self.assertEqual(listed["qwen-coder-vllm"]["backend"], "vllm-coder")
        self.assertEqual(len(reg.summary()), 2)


if __name__ == "__main__":
    unittest.main()
