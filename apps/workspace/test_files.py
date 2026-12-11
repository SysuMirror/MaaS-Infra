"""Unit tests for apps.workspace.files."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

if "/home/cloud" not in sys.path:
    sys.path.insert(0, "/home/cloud")

from apps.workspace.files import WorkspaceFiles, ws_safe


class TestWorkspaceFiles(unittest.TestCase):
    def test_ws_safe_and_path_traversal(self):
        self.assertEqual(ws_safe("hello.txt"), "hello.txt")
        for bad in ("", "..", "../x", ".hidden", "a/b", "a\\b"):
            with self.assertRaises(ValueError):
                ws_safe(bad)
        with tempfile.TemporaryDirectory() as td:
            wf = WorkspaceFiles(lambda: {"workspace_root": td, "lab": {"enabled": False}}, lambda: "k", lambda *a: None)
            p = wf.ws_path("u1", "notes/a.md")
            self.assertTrue(str(p).startswith(str(Path(td) / "u1")))
            with self.assertRaises(ValueError):
                wf.ws_path("u1", "../escape.txt")
            with self.assertRaises(ValueError):
                wf.ws_path("u1", ".git/config")

    def test_tree_search_skills_mcp_and_image_sig(self):
        with tempfile.TemporaryDirectory() as td:
            wf = WorkspaceFiles(lambda: {"workspace_root": td, "lab": {"enabled": False}}, lambda: "secret-k", lambda *a: None)
            d = wf.ws_dir("u1")
            (d / "skills" / "demo.md").write_text("# Demo Skill\nBody\n", encoding="utf-8")
            (d / "hello.py").write_text("print('findme_token')\n", encoding="utf-8")
            (d / "__pycache__").mkdir()
            (d / "__pycache__" / "x.pyc").write_bytes(b"123")
            (d / "images" / "a.png").write_bytes(b"PNG")
            wf.ws_write_mcp("u1", [{"name": "srv1", "url": "http://example.com"}])

            self.assertEqual(wf.ws_skills("u1")[0]["title"], "Demo Skill")
            self.assertEqual(wf.ws_mcp("u1")[0]["name"], "srv1")
            tree_paths = {e["path"] for e in wf.ws_tree("u1")}
            self.assertIn("hello.py", tree_paths)
            self.assertNotIn("__pycache__/x.pyc", tree_paths)
            hits = wf.ws_search("u1", "FINDME_TOKEN")
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["path"], "hello.py")
            imgs = wf.ws_images("u1")
            self.assertEqual(len(imgs), 1)
            self.assertIn("sig=", imgs[0]["url"])


if __name__ == "__main__":
    unittest.main()
