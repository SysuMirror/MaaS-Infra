"""Unit tests for apps.kb.store."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

if "/home/cloud" not in sys.path:
    sys.path.insert(0, "/home/cloud")

from apps.kb.store import KnowledgeBaseStore, chunk_text


class TestKnowledgeBaseStore(unittest.TestCase):
    def test_chunk_add_search_delete(self):
        chunks = chunk_text("Para 1.\n\n" + ("A" * 800))
        self.assertGreaterEqual(len(chunks), 2)

        def fake_embed(texts):
            out = []
            for t in texts:
                if "strata" in t.lower():
                    out.append([1.0, 0.0])
                else:
                    out.append([0.0, 1.0])
            return out

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            kb = KnowledgeBaseStore(
                get_cfg=lambda: {},
                ws_dir_fn=lambda uid: root / uid,
                ws_path_fn=lambda uid, rel: root / uid / rel,
                fetch_fn=lambda url, mc: {"title": "web", "text": "web content"},
                doc_extract_mod=None,
                dbg_fn=lambda *a: None,
                embed_fn=fake_embed,
                rerank_fn=lambda q, docs: [1.0 if "strata" in d.lower() else 0.1 for d in docs],
            )
            r1 = kb.add("u1", name="DocA", text="Strata engine supports 1M context.")
            r2 = kb.add("u1", name="DocB", text="Cooking recipe for soup.")
            self.assertEqual(kb.list("u1")["count"], 2)

            s = kb.search("u1", "strata engine", k=2)
            self.assertTrue(s["reranked"])
            self.assertEqual(s["results"][0]["name"], "DocA")

            kb.delete("u1", r2["id"])
            self.assertEqual(kb.list("u1")["count"], 1)


if __name__ == "__main__":
    unittest.main()
