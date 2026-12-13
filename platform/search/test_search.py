"""Comprehensive unit & integration tests for platform/search (public-pool isolation, relevance gate, pagination, MCP & audit)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from search.engine import SearchEngine, classify_intent, rrf_fuse
from search.mcp import handle_mcp_jsonrpc
from search.providers import SearchProvider
from search.query_planner import plan_query, score_result_relevance
from search.safety import assert_safe_public_url, assert_safe_query, canonicalize_url, contains_sensitive_secret, detect_unreadable_page, extract_safe_plain_text
from search.store import SearchStore, make_doc_id


class _FakeProvider(SearchProvider):
    def __init__(self, name: str, items: list[dict], *, weight: float = 1.0, pages: dict[int, list[dict]] | None = None):
        self.name = name
        self.label = name
        self.weight = weight
        self._items = items
        self._pages = pages or {1: items}
        super().__init__()

    def _search_impl(self, query: str, count: int, page: int = 1) -> list[dict]:
        return list(self._pages.get(page, []))[:count]


class SearchPlatformTests(unittest.TestCase):
    def test_safety_and_secret_detection(self):
        with self.assertRaises(ValueError):
            assert_safe_query("色情小说")
        with self.assertRaises(ValueError):
            assert_safe_public_url("http://127.0.0.1:8080/admin")
        with self.assertRaises(ValueError):
            assert_safe_public_url("doc://notes/secret.md")
        self.assertTrue(contains_sensitive_secret("Authorization: Bearer sk-1234567890abcdef"))
        self.assertTrue(contains_sensitive_secret("/home/cloud/logs/strata-api-key.txt"))
        self.assertFalse(contains_sensitive_secret("SGLang PagedExperts memory paging overview"))
        self.assertEqual(
            canonicalize_url("https://Example.COM/a/b/?utm_source=x&k=1#frag"),
            "https://example.com/a/b?k=1",
        )
        ex = extract_safe_plain_text("<html><script>alert(1)</script><p>Hello <b>World</b></p></html>")
        self.assertNotIn("alert", ex["text"])
        self.assertIn("Hello", ex["text"])

    def test_detect_unreadable_interstitial_pages(self):
        # 1. Douban Proof-of-Work redirect + HTML disguised as text/plain
        ex_douban = extract_safe_plain_text("<!DOCTYPE html><html><title>豆瓣</title><body><p>载入中 ...</p><script>sha512()</script></body></html>", "text/plain")
        self.assertNotIn("sha512", ex_douban["text"])
        bad1, _ = detect_unreadable_page(ex_douban["title"], ex_douban["text"], final_url="https://sec.douban.com/c?r=https://movie.douban.com/subject/24753670/")
        self.assertTrue(bad1)
        # 2. Cloudflare challenge
        bad2, _ = detect_unreadable_page("Just a moment...", "Checking your browser before accessing example.com. Verify you are human.")
        self.assertTrue(bad2)
        # 3. Short login wall
        bad3, _ = detect_unreadable_page("知乎 - 有问题就会有答案", "请先登录后查看完整内容，打开知乎 App 扫码登录")
        self.assertTrue(bad3)
        # 4. Empty / JS-only shell
        bad4, _ = detect_unreadable_page("App", "You need to enable JavaScript to run this app.")
        self.assertTrue(bad4)
        # 5. Legitimate real article MUST pass!
        ok, _ = detect_unreadable_page(
            "SGLang PagedExperts 原理与架构",
            "SGLang 团队提出了 PagedExperts 机制，将 MoE 模型的专家权重像操作系统的内存页一样进行按需换入换出，使得 16GB 显存消费级显卡也能流畅运行 167GB 超大规模混合专家模型。" * 2,
        )
        self.assertFalse(ok)

    def test_public_pool_rejects_internal_docs_and_secrets(self):
        with tempfile.TemporaryDirectory() as td:
            st = SearchStore(Path(td) / "idx.db")
            try:
                with self.assertRaises(ValueError):
                    st.upsert_page("doc://notes/外部测试.md", title="外部测试", body="secret", source="local_docs")
                with self.assertRaises(ValueError):
                    st.upsert_page(
                        "https://example.com/leak",
                        title="API Test",
                        snippet="curl -H 'Authorization: Bearer sk-abcdef1234567890'",
                        source="web_search",
                    )
                canon = st.upsert_page(
                    "https://www.sglang.io/blog/paged-experts",
                    title="SGLang PagedExperts Architecture",
                    snippet="PagedExperts manages MoE expert weights like OS memory pages.",
                    body="SGLang PagedExperts manages MoE expert weights like OS memory pages for 16GB GPUs.",
                    source="so360",
                    is_full_page=True,
                )
                self.assertEqual(canon, "https://www.sglang.io/blog/paged-experts")
                # Privacy check: empty prefix MUST NOT leak other users' search history
                st.record_query("somebody private query")
                self.assertEqual(st.suggest("", limit=6), [])
                # Closed-whitelist 302 redirect works for registered public URLs only
                did = make_doc_id(canon)
                hit = st.resolve_and_record_click(did, query="sglang")
                self.assertIsNotNone(hit)
                self.assertEqual(hit["url"], canon)
                self.assertIsNone(st.resolve_and_record_click("00000000000000"))
            finally:
                st.close()

    def test_relevance_garbage_gate_and_pagination(self):
        career_plan = plan_query("字节跳动 后端 实习 面经")
        self.assertEqual(career_plan.intent, "career")
        self.assertIn("nowcoder", career_plan.providers)

        plan = plan_query("怎么把pdf转成word免费")
        mult_bad, drop_bad = score_result_relevance(
            {"title": "怎么（汉语词语）_百度百科", "snippet": "怎么，汉语词语", "url": "https://baike.baidu.com/item/怎么", "provider": "bing_rss"},
            plan,
        )
        self.assertTrue(drop_bad)
        self.assertLessEqual(mult_bad, 0.02)

        mult_ok, drop_ok = score_result_relevance(
            {"title": "PDF转Word 免费在线转换工具", "snippet": "支持在线免费把PDF转成Word文档", "url": "https://www.pdfdo.com/pdf-to-word", "provider": "so360"},
            plan,
        )
        self.assertFalse(drop_ok)
        self.assertGreater(mult_ok, 0.9)

        with tempfile.TemporaryDirectory() as td:
            p_fake = _FakeProvider(
                "so360",
                items=[],
                weight=1.4,
                pages={
                    1: [
                        {"title": "PDF转Word 免费工具1", "url": "https://a.example.com/1", "source": "a.example.com", "provider": "so360", "snippet": "pdf 转 word 免费在线"},
                        {"title": "PDF转Word 免费工具2", "url": "https://b.example.com/2", "source": "b.example.com", "provider": "so360", "snippet": "pdf 转 word 工具"},
                    ],
                    2: [
                        {"title": "PDF转Word 免费工具3", "url": "https://c.example.com/3", "source": "c.example.com", "provider": "so360", "snippet": "pdf 转 word 文档"},
                    ],
                },
            )
            p_bing_junk = _FakeProvider(
                "bing_rss",
                items=[
                    {"title": "怎么（汉语词语）_百度百科", "url": "https://baike.baidu.com/item/zenme", "source": "baike.baidu.com", "provider": "bing_rss", "snippet": "汉语词语"},
                ],
                weight=0.72,
            )
            eng = SearchEngine(
                db_path=Path(td) / "eng.db",
                providers={"so360": p_fake, "bing_rss": p_bing_junk},
                load_plugins=False,
                enable_llm_rewrite=False,
            )
            try:
                r1 = eng.search("怎么把pdf转成word免费", count=5, page=1)
                urls1 = [x["url"] for x in r1["results"]]
                self.assertIn("https://a.example.com/1", urls1)
                self.assertNotIn("https://baike.baidu.com/item/zenme", urls1)

                r2 = eng.search("怎么把pdf转成word免费", count=5, page=2, exclude_urls=urls1)
                urls2 = [x["url"] for x in r2["results"]]
                self.assertEqual(urls2, ["https://c.example.com/3"])
            finally:
                eng.store.close()

    def test_mcp_protocol_and_audit_trail(self):
        with tempfile.TemporaryDirectory() as td:
            p_fake = _FakeProvider(
                "so360",
                items=[
                    {"title": "SGLang PagedExperts 官方解读", "url": "https://www.sglang.io/paged", "source": "www.sglang.io", "provider": "so360", "snippet": "SGLang PagedExperts 原理与实现"},
                ],
            )
            eng = SearchEngine(
                db_path=Path(td) / "mcp.db",
                providers={"so360": p_fake},
                load_plugins=False,
                enable_llm_rewrite=False,
            )
            import search.mcp as mcp_mod
            orig_getter = mcp_mod.get_search_engine
            mcp_mod.get_search_engine = lambda: eng
            try:
                st, r_init, hdrs = handle_mcp_jsonrpc(
                    {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "clientInfo": {"name": "unit-agent", "version": "0.1"}}},
                    caller_ip="203.0.113.10",
                )
                self.assertEqual(st, 200)
                sid = hdrs.get("Mcp-Session-Id", "")
                self.assertTrue(sid.startswith("mcp_"))

                st2, r_list, _ = handle_mcp_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, caller_ip="203.0.113.10", session_id=sid)
                self.assertEqual(st2, 200)
                tool_names = [t["name"] for t in r_list["result"]["tools"]]
                self.assertIn("web_search", tool_names)
                self.assertIn("web_fetch", tool_names)

                st3, r_call, _ = handle_mcp_jsonrpc(
                    {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "web_search", "arguments": {"query": "SGLang PagedExperts", "count": 4}}},
                    caller_ip="203.0.113.10",
                    session_id=sid,
                )
                self.assertEqual(st3, 200)
                self.assertFalse(r_call["result"]["isError"])
                self.assertEqual(r_call["result"]["structuredContent"]["count"], 1)

                audit = eng.store.query_audit(channel="mcp", limit=10)
                self.assertEqual(audit["summary"]["mcp_calls"], 3)
                self.assertEqual(audit["summary"]["unique_clients"], 1)
                self.assertEqual(audit["items"][0]["tool_name"], "web_search")
                self.assertEqual(audit["items"][0]["client_name"], "unit-agent/0.1")
                self.assertEqual(audit["items"][0]["caller_ip"], "203.0.113.10")
            finally:
                mcp_mod.get_search_engine = orig_getter
                eng.store.close()

    def test_hotlist_safety_filter_and_fail_closed(self):
        from search.hotlist import HotlistManager, _HOTLIST_BLOCK_RE
        self.assertTrue(_HOTLIST_BLOCK_RE.search("某地爆炸事故致多人伤亡"))
        self.assertTrue(_HOTLIST_BLOCK_RE.search("某明星出轨离婚爆料"))
        self.assertFalse(_HOTLIST_BLOCK_RE.search("SGLang PagedExperts 架构解析"))
        with tempfile.TemporaryDirectory() as td:
            st = SearchStore(Path(td) / "hot.db")
            try:
                hm = HotlistManager(st, start_scheduler=False)
                pub = hm.get_public(limit=6)
                self.assertGreaterEqual(len(pub["items"]), 4)
                self.assertTrue(all("query" in x and "tag" in x for x in pub["items"]))
            finally:
                st.close()

    def test_academic_module_routing_and_mcp(self):
        from search.academic import (
            ACADEMIC_DOMAIN_PROVIDERS,
            build_bibtex,
            extract_arxiv_id,
            extract_doi,
            merge_academic_meta,
        )
        from search.mcp import MCP_TOOLS
        from search.providers import build_default_providers

        self.assertEqual(extract_arxiv_id("https://arxiv.org/abs/2309.06180v1"), "2309.06180v1")
        self.assertEqual(extract_arxiv_id("https://hf-mirror.com/papers/2309.06180"), "2309.06180")
        self.assertEqual(extract_arxiv_id("2309.06180"), "2309.06180")
        self.assertEqual(extract_doi("https://doi.org/10.1038/s41586-021-03819-2."), "10.1038/s41586-021-03819-2")

        bib = build_bibtex({
            "title": "Efficient Memory Management for LLM Serving with PagedAttention",
            "authors": ["Woosuk Kwon", "Zhuohan Li"],
            "year": "2023",
            "venue": "SOSP 2023",
            "arxiv_id": "2309.06180",
        })
        self.assertIn("@inproceedings{kwon2023efficient", bib)
        self.assertIn("eprint = {2309.06180}", bib)

        merged = merge_academic_meta(
            {"kind": "paper", "venue": "arXiv", "arxiv_id": "2309.06180", "authors": ["W. Kwon"]},
            {"kind": "paper", "venue": "SOSP 2023", "citations": 980, "code_url": "https://github.com/vllm-project/vllm"},
        )
        self.assertEqual(merged["venue"], "SOSP 2023")
        self.assertEqual(merged["citations"], 980)
        self.assertEqual(merged["code_url"], "https://github.com/vllm-project/vllm")

        provs = build_default_providers()
        for expected in (
            "openreview", "hf_papers", "papers_cool", "crossref", "doaj", "hal", "osf",
            "hf_models", "hf_datasets", "modelscope", "zenodo", "datacite", "openml",
            "pubmed", "inspirehep", "rcsb_pdb", "pubchem", "orcid",
        ):
            self.assertIn(expected, provs, f"Missing provider: {expected}")

        self.assertIn("openreview", plan_query("PagedAttention 论文").providers)
        self.assertIn("modelscope", plan_query("Qwen3 模型权重").providers)
        self.assertIn("pubmed", plan_query("AlphaFold 蛋白结构").providers)
        self.assertIn("inspirehep", plan_query("dark matter hep-ph").providers)
        self.assertIn("bio_med", ACADEMIC_DOMAIN_PROVIDERS)

        tool_names = {t["name"] for t in MCP_TOOLS}
        self.assertIn("academic_search", tool_names)
        self.assertIn("paper_enrich", tool_names)


if __name__ == "__main__":
    unittest.main()
