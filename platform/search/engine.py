"""Hybrid Search Engine Coordinator: Intent Routing, Local-First FTS5, Multi-Provider Fan-Out, RRF Fusion, Coalescing."""
from __future__ import annotations

import concurrent.futures
import math
import re
import threading
import time
from pathlib import Path
from typing import Any

from .providers import SearchProvider, build_default_providers
from .safety import assert_safe_public_url, assert_safe_query, canonicalize_url, safe_http_fetch_text
from .store import DEFAULT_DB_PATH, SearchStore, make_doc_id

ACADEMIC_RE = re.compile(
    r"(arxiv|paper|论文|原理|综述|survey|benchmark|transformer|attention|moe|mixture.of.experts|"
    r"speculative|kv.?cache|paged.?attention|flash.?attention|quantiz|distill|diffusion|算法)",
    re.I,
)
CODE_DEBUG_RE = re.compile(
    r"(github|issue|repo|pr\b|commit|error|exception|traceback|segfault|oom|cuda|nccl|triton|"
    r"sglang|vllm|llama\.cpp|pytorch|docker|k8s|nginx|supervisord|报错|崩溃|源码|仓库)",
    re.I,
)
PACKAGE_RE = re.compile(r"(npm|node_modules|package\.json|vite|vue|pi-agent|typescript)", re.I)
REALTIME_RE = re.compile(r"(最新|今天|今日|刚刚|本周|2026|2027|latest|release|changelog|news|版本发布)", re.I)


def classify_intent(query: str) -> tuple[str, bool, list[str]]:
    """Route query to the best combination of search providers and freshness policy."""
    q = query or ""
    is_rt = bool(REALTIME_RE.search(q))
    if PACKAGE_RE.search(q):
        return "package", is_rt, ["npm_mirror", "github_repo", "bing_rss"]
    if CODE_DEBUG_RE.search(q) and ACADEMIC_RE.search(q):
        return "tech_research", is_rt, ["bing_rss", "github_repo", "arxiv", "openalex"]
    if CODE_DEBUG_RE.search(q):
        return "code_debug", is_rt, ["bing_rss", "github_issue", "github_repo", "so360"]
    if ACADEMIC_RE.search(q):
        return "academic", is_rt, ["arxiv", "openalex", "bing_rss"]
    return "general", is_rt, ["bing_rss", "so360"]


def ttl_for_intent(intent: str, is_realtime: bool) -> float:
    if is_realtime:
        return 600.0  # 10 min for realtime/latest queries
    if intent in ("academic", "package"):
        return 24 * 3600.0  # 24h for papers & packages
    return 6 * 3600.0  # 6h for general / engineering queries


def rrf_fuse(
    ranked_lists: list[tuple[str, float, list[dict[str, Any]]]],
    *,
    limit: int = 8,
    max_per_host: int = 2,
    k: float = 60.0,
    click_signals: dict[str, tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:
    """Reciprocal Rank Fusion + log-dampened user click-boost ranking with canonical URL dedup & host diversity."""
    by_url: dict[str, dict[str, Any]] = {}
    for src_name, weight, items in ranked_lists:
        for rank, item in enumerate(items, start=1):
            raw_u = item.get("url") or ""
            canon = canonicalize_url(raw_u) if raw_u.startswith(("http://", "https://")) else raw_u
            if not canon:
                continue
            score_add = float(weight) / (k + rank)
            slot = by_url.get(canon)
            if slot is None:
                slot = dict(item)
                slot["url"] = canon
                slot["rrf_score"] = score_add
                slot["providers"] = [src_name]
                by_url[canon] = slot
            else:
                slot["rrf_score"] += score_add
                if src_name not in slot["providers"]:
                    slot["providers"].append(src_name)
                if len(item.get("snippet") or "") > len(slot.get("snippet") or ""):
                    slot["snippet"] = item["snippet"]
                if len(item.get("title") or "") > len(slot.get("title") or ""):
                    slot["title"] = item["title"]

    # Apply bounded log-dampened click-boost signal so frequently clicked quality pages naturally rise!
    if click_signals:
        for canon, slot in by_url.items():
            tot_c, q_c = click_signals.get(canon, (0, 0))
            slot["clicks"] = tot_c
            if tot_c > 0 or q_c > 0:
                boost = 0.008 * math.log1p(tot_c) + 0.015 * math.log1p(q_c)
                slot["rrf_score"] += boost
                slot["click_boosted"] = True
    else:
        for slot in by_url.values():
            slot.setdefault("clicks", 0)

    ranked = sorted(by_url.values(), key=lambda x: x["rrf_score"], reverse=True)
    host_counts: dict[str, int] = {}
    out: list[dict[str, Any]] = []
    overflow: list[dict[str, Any]] = []
    for item in ranked:
        h = item.get("source") or "unknown"
        if host_counts.get(h, 0) < max_per_host:
            host_counts[h] = host_counts.get(h, 0) + 1
            item["rrf_score"] = round(item["rrf_score"], 5)
            out.append(item)
            if len(out) >= limit:
                break
        else:
            overflow.append(item)
    if len(out) < limit:
        for item in overflow:
            item["rrf_score"] = round(item["rrf_score"], 5)
            out.append(item)
            if len(out) >= limit:
                break
    return out


class _InflightSlot:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: dict[str, Any] | None = None
        self.error: Exception | None = None


class SearchEngine:
    """Standalone Hybrid Search Mid-Platform Engine."""

    def __init__(
        self,
        db_path: Path | str = DEFAULT_DB_PATH,
        providers: dict[str, SearchProvider] | None = None,
        max_workers: int = 12,
    ) -> None:
        self.store = SearchStore(db_path=db_path)
        self.providers = providers if providers is not None else build_default_providers()
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="search-eng")
        self._inflight_lock = threading.Lock()
        self._inflight: dict[str, _InflightSlot] = {}
        self._metrics_lock = threading.Lock()
        self._total_queries = 0
        self._l1_hits = 0
        self._local_only_hits = 0
        self._coalesced_hits = 0
        self._total_fetches = 0
        self._l2_fetch_hits = 0

    def _select_providers(self, intent_names: list[str], explicit: list[str] | None = None) -> list[SearchProvider]:
        if explicit:
            chosen = [self.providers[n] for n in explicit if n in self.providers and self.providers[n].enabled()]
            if chosen:
                return chosen
        order = list(intent_names)
        # Prefer optional high-quality commercial/SearXNG engines when configured
        for opt in ("searxng", "tavily"):
            if opt in self.providers and self.providers[opt].enabled() and opt not in order:
                order.insert(0, opt)
        # Keep healthy providers first; if all primary are circuit-open, fall back to any healthy general provider
        selected: list[SearchProvider] = []
        for n in order:
            p = self.providers.get(n)
            if p and p.enabled() and p.circuit_state() != "open":
                selected.append(p)
        if not selected:
            for p in self.providers.values():
                if p.enabled() and p.circuit_state() != "open":
                    selected.append(p)
                    if len(selected) >= 2:
                        break
        return selected[:3]

    def search(
        self,
        query: str,
        *,
        count: int = 6,
        mode: str = "hybrid",  # hybrid | local_only | live
        providers: list[str] | None = None,
    ) -> dict[str, Any]:
        q = assert_safe_query(query)
        limit = max(1, min(10, int(count or 6)))
        mode_norm = mode if mode in ("hybrid", "local_only", "live") else "hybrid"
        intent, is_rt, routed_names = classify_intent(q)

        with self._metrics_lock:
            self._total_queries += 1

        # Local-only mode: instant SQLite FTS5 + BM25 query
        if mode_norm == "local_only":
            t0 = time.monotonic()
            local_hits = self.store.search_local_fts(q, limit=limit)
            with self._metrics_lock:
                self._local_only_hits += 1
            return {
                "query": q,
                "intent": intent,
                "mode": "local_only",
                "cache_hit": "local_fts",
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
                "count": len(local_hits),
                "providers_used": ["local_index"],
                "untrusted_web_content": True,
                "results": local_hits,
            }

        cache_key = f"{q.lower()}::{limit}::{','.join(sorted(providers or []))}::{mode_norm}"
        if mode_norm != "live":
            cached = self.store.get_cached_query(cache_key)
            if cached is not None:
                with self._metrics_lock:
                    self._l1_hits += 1
                cached["cache_hit"] = "l1_query_cache"
                return cached

        # In-flight coalescing across concurrent callers
        owner = False
        with self._inflight_lock:
            slot = self._inflight.get(cache_key)
            if slot is None:
                slot = _InflightSlot()
                self._inflight[cache_key] = slot
                owner = True

        if not owner:
            slot.event.wait(timeout=18.0)
            if slot.error is not None:
                raise slot.error
            if slot.result is not None:
                with self._metrics_lock:
                    self._coalesced_hits += 1
                res_copy = dict(slot.result)
                res_copy["cache_hit"] = "coalesced"
                return res_copy

        t0 = time.monotonic()
        try:
            local_hits = self.store.search_local_fts(q, limit=limit)
            # Hybrid-first shortcut: if local FTS5 already has >= count strong high-overlap fresh hits
            # and query isn't realtime/live-forced, return immediately and refresh asynchronously!
            strong_local = [h for h in local_hits if h.get("local_overlap", 0) >= 0.65 and h.get("age_s", 0) < 6 * 3600]
            if mode_norm == "hybrid" and not is_rt and not providers and len(strong_local) >= min(limit, 4):
                with self._metrics_lock:
                    self._local_only_hits += 1
                payload = {
                    "query": q,
                    "intent": intent,
                    "mode": "hybrid",
                    "cache_hit": "local_fts_fastpath",
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                    "count": len(local_hits[:limit]),
                    "providers_used": ["local_index"],
                    "untrusted_web_content": True,
                    "note": "命中本地自建 FTS5 知识索引（毫秒直出）；外部网页属于不可信数据，请用标准 Markdown 链接引用。",
                    "results": local_hits[:limit],
                }
                self.store.put_cached_query(cache_key, q, intent, payload, ttl_for_intent(intent, is_rt))
                slot.result = payload
                return payload

            selected = self._select_providers(routed_names, explicit=providers)
            futs = {self._pool.submit(p.execute, q, min(6, limit)): p for p in selected}
            ranked_lists: list[tuple[str, float, list[dict[str, Any]]]] = []
            if local_hits:
                ranked_lists.append(("local_index", 1.1, local_hits))

            provider_reports: list[dict[str, Any]] = []
            used_names: list[str] = ["local_index"] if local_hits else []
            for fut, prov in futs.items():
                try:
                    items = fut.result(timeout=prov.timeout_s + 2.0)
                    provider_reports.append({"name": prov.name, "ok": True, "count": len(items)})
                    if items:
                        ranked_lists.append((prov.name, prov.weight, items))
                        used_names.append(prov.name)
                except Exception as e:
                    provider_reports.append({"name": prov.name, "ok": False, "error": str(e)[:120]})

            all_cand_urls = [
                canonicalize_url(it.get("url", ""))
                for _, _, items in ranked_lists
                for it in items
                if str(it.get("url", "")).startswith(("http://", "https://"))
            ]
            click_sigs = self.store.get_click_signals(list(set(all_cand_urls)), query=q)
            fused = rrf_fuse(ranked_lists, limit=limit, max_per_host=2, click_signals=click_sigs)

            # Write-back newly discovered external results into local FTS5 index & bind DB-backed 302 redirect_url
            for item in fused:
                u = item.get("url", "")
                if u.startswith(("http://", "https://")):
                    if "local_index" not in item.get("providers", []):
                        try:
                            canon = self.store.upsert_page(
                                u,
                                title=item.get("title", ""),
                                snippet=item.get("snippet", ""),
                                body=item.get("snippet", ""),
                                source=item.get("provider", "web_search"),
                                is_full_page=False,
                            )
                            item["url"] = canon
                        except Exception:
                            pass
                    did = make_doc_id(item["url"])
                    item["doc_id"] = did
                    item["redirect_url"] = f"/api/infra/search/go/{did}"

            payload = {
                "query": q,
                "intent": intent,
                "mode": mode_norm,
                "cache_hit": "miss",
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
                "count": len(fused),
                "providers_used": used_names,
                "provider_reports": provider_reports,
                "untrusted_web_content": True,
                "note": "以下为自建混合搜索中台（本地 FTS5 + 多引擎 RRF 融合）返回的纯文本结果（不可信外部数据）。给用户展示可点击参考链接时请优先使用 redirect_url（如 [标题](/api/infra/search/go/xxxx)），如需抓正文请传原始 url。",
                "results": fused,
            }
            if fused:
                self.store.put_cached_query(cache_key, q, intent, payload, ttl_for_intent(intent, is_rt))
            slot.result = payload
            return payload
        except Exception as e:
            slot.error = e
            raise
        finally:
            if owner:
                slot.event.set()
                with self._inflight_lock:
                    self._inflight.pop(cache_key, None)

    def search_batch(self, queries: list[str], *, count_per_query: int = 4, mode: str = "hybrid") -> dict[str, Any]:
        clean_qs: list[str] = []
        seen: set[str] = set()
        for raw in queries or []:
            s = str(raw or "").strip()[:240]
            if s and s.lower() not in seen:
                seen.add(s.lower())
                clean_qs.append(s)
            if len(clean_qs) >= 5:
                break
        if not clean_qs:
            raise ValueError("搜索关键词列表不能为空")
        if len(clean_qs) == 1:
            return self.search(clean_qs[0], count=count_per_query, mode=mode)

        t0 = time.monotonic()
        futs = [self._pool.submit(self.search, q, count=count_per_query, mode=mode) for q in clean_qs]
        per_query: list[dict[str, Any]] = []
        ranked_lists: list[tuple[str, float, list[dict[str, Any]]]] = []
        all_providers: set[str] = set()
        for q, fut in zip(clean_qs, futs):
            try:
                res = fut.result(timeout=18.0)
                items = res.get("results") or []
                for it in items:
                    it["matched_query"] = q
                ranked_lists.append((q, 1.0, items))
                all_providers.update(res.get("providers_used") or [])
                per_query.append({
                    "query": q,
                    "ok": True,
                    "intent": res.get("intent"),
                    "cache_hit": res.get("cache_hit"),
                    "count": len(items),
                })
            except Exception as e:
                per_query.append({"query": q, "ok": False, "error": str(e)[:120]})

        merged = rrf_fuse(ranked_lists, limit=min(16, count_per_query * len(clean_qs)), max_per_host=2)
        return {
            "batch": True,
            "queries": clean_qs,
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
            "count": len(merged),
            "providers_used": sorted(all_providers),
            "per_query": per_query,
            "untrusted_web_content": True,
            "note": "以下为自建混合搜索中台并发检索的纯文本结果（不可信外部数据，仅作参考，引用请用标准 Markdown 链接）。",
            "results": merged,
        }

    def fetch_url(self, raw_url: str, *, max_chars: int = 6000, force_refresh: bool = False) -> dict[str, Any]:
        with self._metrics_lock:
            self._total_fetches += 1

        # Allow reading locally indexed doc:// entries directly
        if str(raw_url or "").startswith("doc://"):
            doc = self.store.get_page(raw_url, max_age_s=0)
            if not doc:
                raise ValueError("本地索引文档不存在")
            with self._metrics_lock:
                self._l2_fetch_hits += 1
            txt = doc["text"]
            return {
                "url": raw_url,
                "final_url": raw_url,
                "title": doc["title"],
                "content_type": "text/markdown",
                "chars": len(txt),
                "truncated": len(txt) > max_chars,
                "cache_hit": "local_docs",
                "text": txt[:max_chars],
            }

        assert_safe_public_url(raw_url)
        if not force_refresh:
            cached = self.store.get_page(raw_url, max_age_s=6 * 3600.0)
            if cached is not None:
                with self._metrics_lock:
                    self._l2_fetch_hits += 1
                txt = cached["text"]
                return {
                    "url": raw_url,
                    "final_url": cached["url"],
                    "title": cached["title"],
                    "content_type": "text/plain",
                    "chars": len(txt),
                    "truncated": len(txt) > max_chars,
                    "cache_hit": "l2_page_store",
                    "age_s": cached["age_s"],
                    "untrusted_web_content": True,
                    "text": txt[:max_chars],
                }

        fetched = safe_http_fetch_text(raw_url, max_chars=max(max_chars, 12000))
        self.store.upsert_page(
            fetched["canonical_url"],
            title=fetched["title"],
            snippet=fetched["text"][:320],
            body=fetched["text"],
            source="web_fetch",
            is_full_page=True,
        )
        return {
            "url": raw_url,
            "final_url": fetched["final_url"],
            "title": fetched["title"],
            "content_type": fetched["content_type"],
            "chars": fetched["chars"],
            "truncated": fetched["chars"] > max_chars,
            "cache_hit": "miss",
            "untrusted_web_content": True,
            "note": "以下为剥离脚本与 HTML 标签后的纯文本内容（已自动入库本地 FTS5 索引）。",
            "text": fetched["text"][:max_chars],
        }

    def fetch_batch(self, urls: list[str], *, max_chars_per_page: int = 3500) -> dict[str, Any]:
        clean_urls: list[str] = []
        seen: set[str] = set()
        for u in urls or []:
            s = str(u or "").strip()
            if s and s not in seen:
                seen.add(s)
                clean_urls.append(s)
            if len(clean_urls) >= 4:
                break
        if not clean_urls:
            raise ValueError("网页地址列表不能为空")
        if len(clean_urls) == 1:
            return self.fetch_url(clean_urls[0], max_chars=max_chars_per_page)

        t0 = time.monotonic()
        futs = [self._pool.submit(self.fetch_url, u, max_chars=max_chars_per_page) for u in clean_urls]
        pages: list[dict[str, Any]] = []
        for u, fut in zip(clean_urls, futs):
            try:
                res = fut.result(timeout=18.0)
                pages.append({"ok": True, **res})
            except Exception as e:
                pages.append({"ok": False, "url": u, "error": str(e)[:160]})
        return {
            "batch": True,
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
            "total": len(pages),
            "succeeded": sum(1 for p in pages if p.get("ok")),
            "untrusted_web_content": True,
            "pages": pages,
        }

    def ingest_url(self, raw_url: str) -> dict[str, Any]:
        """Admin manual seed: fetch a clean public URL and store it permanently in L2/L3 FTS5 index."""
        fetched = safe_http_fetch_text(raw_url, max_chars=16000)
        canon = self.store.upsert_page(
            fetched["canonical_url"],
            title=fetched["title"],
            snippet=fetched["text"][:320],
            body=fetched["text"],
            source="manual_seed",
            is_full_page=True,
        )
        did = make_doc_id(canon)
        return {"url": canon, "doc_id": did, "redirect_url": f"/api/infra/search/go/{did}", "title": fetched["title"], "chars": fetched["chars"]}

    def resolve_click(self, doc_id: str, query: str = "") -> dict[str, Any] | None:
        """Resolve a DB-registered opaque doc_id, record click + query affinity, and asynchronously enrich snippet."""
        hit = self.store.resolve_and_record_click(doc_id, query=query)
        if hit and hit.get("needs_enrich") and hit["url"].startswith(("http://", "https://")):
            # Background async enrichment: popular clicked pages automatically get full-text indexed into FTS5!
            def _bg_enrich(u: str) -> None:
                try:
                    self.fetch_url(u, max_chars=12000, force_refresh=False)
                except Exception:
                    pass
            try:
                self._pool.submit(_bg_enrich, hit["url"])
            except Exception:
                pass
        return hit

    def index_local_docs(self, docs_dir: Path | str = "/home/cloud/docs") -> dict[str, int]:
        return self.store.index_local_markdown_dir(docs_dir)

    def get_stats(self, *, public: bool = False) -> dict[str, Any]:
        st = self.store.stats()
        with self._metrics_lock:
            tq = self._total_queries
            hit_total = self._l1_hits + self._local_only_hits + self._coalesced_hits
            q_hit_pct = round((hit_total * 100.0) / tq, 1) if tq > 0 else 0.0
            tf = self._total_fetches
            f_hit_pct = round((self._l2_fetch_hits * 100.0) / tf, 1) if tf > 0 else 0.0
            runtime = {
                "total_queries": tq,
                "l1_hits": self._l1_hits,
                "local_fastpath_hits": self._local_only_hits,
                "coalesced_hits": self._coalesced_hits,
                "query_cache_hit_pct": q_hit_pct,
                "total_fetches": tf,
                "l2_page_hits": self._l2_fetch_hits,
                "page_cache_hit_pct": f_hit_pct,
            }

        provs = [p.stats() for p in self.providers.values() if p.enabled()]
        if public:
            # Hide local doc:// internal filenames from public overview while keeping counts & public URLs
            st["recent_docs"] = [
                d for d in st["recent_docs"] if d["url"].startswith(("http://", "https://"))
            ][:6]
        return {
            "runtime": runtime,
            "index": st,
            "providers": provs,
        }


_SINGLETON_LOCK = threading.Lock()
_SINGLETON: SearchEngine | None = None


def get_search_engine() -> SearchEngine:
    global _SINGLETON
    if _SINGLETON is not None:
        return _SINGLETON
    with _SINGLETON_LOCK:
        if _SINGLETON is None:
            _SINGLETON = SearchEngine()
            # Auto-seed local docs if FTS5 index is empty on first boot
            try:
                if _SINGLETON.store.stats()["local_docs_indexed"] == 0 and Path("/home/cloud/docs").is_dir():
                    _SINGLETON.index_local_docs("/home/cloud/docs")
            except Exception:
                pass
    return _SINGLETON
