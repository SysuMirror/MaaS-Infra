"""Comprehensive unit & safety tests for standalone platform/search hybrid search mid-platform."""
from __future__ import annotations

import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

PLATFORM_ROOT = Path(__file__).resolve().parents[1]
if str(PLATFORM_ROOT) not in sys.path:
    sys.path.insert(0, str(PLATFORM_ROOT))

from search.engine import SearchEngine, classify_intent, rrf_fuse
from search.providers import SearchProvider
from search.safety import assert_safe_public_url, assert_safe_query, canonicalize_url, extract_safe_plain_text, is_private_ip
from search.store import SearchStore, tokenize_for_fts


class _MockProvider(SearchProvider):
    def __init__(self, name: str, items: list[dict], *, fail: bool = False, delay_s: float = 0.0, weight: float = 1.0):
        self.name = name
        self.label = name
        self.weight = weight
        self.rate_per_sec = 50.0
        self.burst = 50.0
        self.fail_threshold = 2
        self.cooldown_s = 30.0
        super().__init__()
        self._items = items
        self._fail = fail
        self._delay_s = delay_s
        self.calls = 0

    def _search_impl(self, query: str, count: int) -> list[dict]:
        self.calls += 1
        if self._delay_s:
            time.sleep(self._delay_s)
        if self._fail:
            raise RuntimeError("simulated 429")
        return list(self._items[:count])


class TestHybridSearchPlatform(unittest.TestCase):
    def test_ssrf_and_compliance_guards(self):
        for bad_ip in ("127.0.0.1", "10.0.0.1", "172.16.0.1", "192.168.1.5", "169.254.169.254", "100.64.0.1", "::1", "::ffff:127.0.0.1"):
            self.assertTrue(is_private_ip(bad_ip), f"should be private: {bad_ip}")
        self.assertFalse(is_private_ip("1.1.1.1"))

        for bad_url in (
            "http://127.0.0.1:8080/api/infra/config",
            "http://localhost/admin",
            "http://169.254.169.254/latest/meta-data/",
            "http://svc.cluster.local/",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "https://www.pornhub.com/test",
            "http://user:pass@1.1.1.1/",
            "http://1.1.1.1:18096/",
        ):
            with self.assertRaises(ValueError, msg=f"failed to block {bad_url}"):
                assert_safe_public_url(bad_url)

        for bad_q in ("涩情小故事", "成人影视", "erotic story", "在线博彩"):
            with self.assertRaises(ValueError):
                assert_safe_query(bad_q)
        self.assertEqual(assert_safe_query("SGLang PagedExperts 原理"), "SGLang PagedExperts 原理")

    def test_xss_html_stripping_and_canonical_url(self):
        dirty = '<html><head><title>Safe &amp; Clean</title><script>alert(1)</script></head><body><svg onload="evil()"></svg><p>PagedExperts MoE</p></body></html>'
        out = extract_safe_plain_text(dirty)
        self.assertEqual(out["title"], "Safe & Clean")
        self.assertIn("PagedExperts MoE", out["text"])
        self.assertNotIn("alert(1)", out["text"])
        self.assertNotIn("onload", out["text"])

        c1 = canonicalize_url("https://GitHub.com/sgl-project/sglang/?utm_source=x&b=2&a=1#readme")
        c2 = canonicalize_url("https://github.com/sgl-project/sglang?a=1&b=2")
        self.assertEqual(c1, c2)

    def test_cjk_english_fts5_bm25_and_local_docs(self):
        with tempfile.TemporaryDirectory() as td:
            st = SearchStore(Path(td) / "search.db")
            st.upsert_page(
                "https://github.com/sgl-project/sglang",
                title="SGLang PagedExperts 显存专家分页机制",
                snippet="在单张显卡上运行超大 MoE 模型的显存换页机制",
                body="SGLang PagedExperts 将路由专家放在 pinned Host RAM，按需换入显存槽位并用 GPU 计算。",
                source="web_fetch",
                is_full_page=True,
            )
            st.upsert_page(
                "https://arxiv.org/abs/2501.00001",
                title="Fate: Cross-Layer Gate Expert Prefetching",
                snippet="跨层门控专家预取与浅层缓存",
                body="利用相邻层残差流提前预测下一层路由专家并异步预取。",
                source="arxiv",
                is_full_page=True,
            )
            hits_cn = st.search_local_fts("显存换页 专家")
            self.assertTrue(len(hits_cn) >= 1)
            self.assertIn("sglang", hits_cn[0]["url"])

            hits_en = st.search_local_fts("Cross-Layer Gate Prefetching")
            self.assertTrue(len(hits_en) >= 1)
            self.assertIn("arxiv", hits_en[0]["url"])

            # Local Markdown indexing
            docs = Path(td) / "docs"
            docs.mkdir()
            (docs / "ARCH.md").write_text("# SysuMirror 推理架构\n\n使用 Strata 引擎支持 MTP 投机解码和 KV 前缀缓存。", encoding="utf-8")
            (docs / "secret-token.md").write_text("should be skipped", encoding="utf-8")
            idx_res = st.index_local_markdown_dir(docs)
            self.assertEqual(idx_res["indexed"], 1)
            self.assertEqual(idx_res["skipped"], 1)
            doc_hits = st.search_local_fts("投机解码 前缀缓存")
            self.assertTrue(any(h["url"] == "doc://ARCH.md" for h in doc_hits))
            st.close()

    def test_intent_routing_and_rrf_diversity(self):
        intent_ac, rt_ac, provs_ac = classify_intent("Fate MoE 论文 原理 arxiv")
        self.assertEqual(intent_ac, "academic")
        self.assertFalse(rt_ac)
        self.assertIn("arxiv", provs_ac)
        self.assertIn("openalex", provs_ac)

        intent_cd, rt_cd, provs_cd = classify_intent("最新 vLLM CUDA OOM github issue")
        self.assertEqual(intent_cd, "code_debug")
        self.assertTrue(rt_cd)
        self.assertIn("github_issue", provs_cd)

        fused = rrf_fuse(
            [
                ("bing_rss", 1.1, [
                    {"title": "A", "url": "https://a.com/1?utm_source=1", "source": "a.com", "snippet": "s1"},
                    {"title": "A2", "url": "https://a.com/2", "source": "a.com", "snippet": "s2"},
                    {"title": "A3", "url": "https://a.com/3", "source": "a.com", "snippet": "s3"},
                ]),
                ("so360", 0.9, [
                    {"title": "A dup", "url": "https://a.com/1", "source": "a.com", "snippet": "longer snippet for A"},
                    {"title": "B", "url": "https://b.com/1", "source": "b.com", "snippet": "sb"},
                ]),
            ],
            limit=3,
            max_per_host=2,
        )
        self.assertEqual(len(fused), 3)
        self.assertEqual(fused[0]["url"], "https://a.com/1")
        self.assertEqual(sorted(fused[0]["providers"]), ["bing_rss", "so360"])
        self.assertTrue(any(x["source"] == "b.com" for x in fused))

    def test_circuit_breaker_and_coalescing_and_hybrid_cache(self):
        with tempfile.TemporaryDirectory() as td:
            p_fail = _MockProvider("bing_rss", [], fail=True)
            p_ok = _MockProvider(
                "so360",
                [
                    {"title": "Result 1", "url": "https://example.org/r1", "source": "example.org", "snippet": "alpha beta gamma"},
                    {"title": "Result 2", "url": "https://example.net/r2", "source": "example.net", "snippet": "delta epsilon"},
                ],
                delay_s=0.12,
            )
            eng = SearchEngine(db_path=Path(td) / "s.db", providers={"bing_rss": p_fail, "so360": p_ok})

            # 4 concurrent identical calls -> coalesced into 1 upstream execution!
            results = []
            threads = [threading.Thread(target=lambda: results.append(eng.search("hello world", count=4))) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(len(results), 4)
            self.assertEqual(p_ok.calls, 1)
            self.assertTrue(any(r["cache_hit"] == "coalesced" for r in results))

            # Next call hits L1 query cache without calling provider again
            r_l1 = eng.search("hello world", count=4)
            self.assertEqual(r_l1["cache_hit"], "l1_query_cache")
            self.assertEqual(p_ok.calls, 1)

            # Force a second live failure to trip p_fail circuit breaker (fail_threshold=2)
            eng.search("another query", count=2, mode="live")
            self.assertEqual(p_fail.circuit_state(), "open")
            st = eng.get_stats()
            self.assertGreaterEqual(st["index"]["total_indexed_docs"], 2)

            # Anti-Open-Redirect DB-bound doc_id click tracking
            r_item = r_l1["results"][0]
            self.assertRegex(r_item["doc_id"], r"^[a-f0-9]{14}$")
            self.assertEqual(r_item["redirect_url"], f"/api/infra/search/go/{r_item['doc_id']}")
            hit1 = eng.resolve_click(r_item["doc_id"])
            hit2 = eng.resolve_click(r_item["doc_id"])
            self.assertIsNotNone(hit1)
            self.assertEqual(hit1["url"], r_item["url"])
            self.assertEqual(hit2["clicks"], 2)
            # Unknown / forged / non-hex IDs MUST be rejected (None -> 404)
            self.assertIsNone(eng.resolve_click("00000000000000"))
            self.assertIsNone(eng.resolve_click("https://evil.com"))
            self.assertIsNone(eng.resolve_click("../etc/passwd"))
            # Internal doc:// entries MUST NEVER redirect externally
            eng.store.upsert_page("doc://INTERNAL.md", title="Internal", body="internal doc", source="local_docs", is_full_page=True)
            doc_hits = eng.store.search_local_fts("internal doc")
            self.assertIsNone(eng.resolve_click(doc_hits[0]["doc_id"]))
            st2 = eng.get_stats()
            self.assertEqual(st2["index"]["total_outbound_clicks"], 2)
            self.assertEqual(st2["index"]["top_clicked_docs"][0]["clicks"], 2)
            eng.store.close()


if __name__ == "__main__":
    unittest.main()
