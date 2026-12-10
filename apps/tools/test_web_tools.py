"""Unit tests for apps.tools.web_tools."""
from __future__ import annotations

import sys
import unittest

if "/home/cloud" not in sys.path:
    sys.path.insert(0, "/home/cloud")

from apps.tools.web_tools import safe_url, tool_mcp_call, tool_mcp_list


class FakeMCP:
    def list_tools(self, url, headers=None):
        return [{"name": "echo", "description": "Echo tool", "inputSchema": {"type": "object"}}]

    def call_tool(self, url, name, args, headers=None, timeout=30.0):
        return {"called": name, "args": args}


class TestWebTools(unittest.TestCase):
    def test_ssrf_blocks_loopback_and_bad_schemes(self):
        for bad in ("file:///etc/passwd", "ftp://example.com", "http://127.0.0.1:8080/health", "http://localhost/"):
            with self.assertRaises(ValueError):
                safe_url(bad)

    def test_mcp_helpers(self):
        servers = lambda uid: [{"name": "m1", "url": "http://mcp.local"}]
        res = tool_mcp_list(servers, FakeMCP(), "u1")
        self.assertEqual(len(res["tools"]), 1)
        self.assertEqual(res["tools"][0]["name"], "echo")
        out = tool_mcp_call(servers, FakeMCP(), "u1", "m1", "echo", {"x": 1})
        self.assertEqual(out["called"], "echo")
        with self.assertRaises(ValueError):
            tool_mcp_call(servers, FakeMCP(), "u1", "missing", "echo", {})


if __name__ == "__main__":
    unittest.main()
