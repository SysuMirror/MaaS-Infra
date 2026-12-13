"""Hybrid Search Engine Coordinator: Fuzzy Query Rewriting, Relevance Verification, Multi-Provider RRF & Public-Pool Isolation."""
from __future__ import annotations

import concurrent.futures
import http.client
import json
import math
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from .academic import merge_academic_meta
from .hotlist import HotlistManager
from .plugins import PluginRegistry
from .providers import SearchProvider, build_default_providers, fetch_live_suggestions
from .query_planner import (
    ACADEMIC_RE,
    CODE_DEBUG_RE,
    PACKAGE_RE,
    REALTIME_RE,
    QueryPlan,
    domain_quality_prior,
    matches_plan_filters,
    plan_query,
    score_result_relevance,
)
from .safety import (
    assert_safe_public_url,
    assert_safe_query,
    canonicalize_url,
    contains_sensitive_secret,
    detect_unreadable_page,
    is_public_web_url,
    safe_http_fetch_text,
)
from .store import DEFAULT_DB_PATH, SearchStore, make_doc_id

_REWRITE_LOCK = threading.Lock()
_REWRITE_CACHE: dict[str, tuple[float, str]] = {}
_API_KEY_FILE = Path(os.environ.get("INFRA_AGENT_KEY_FILE", "/home/cloud/logs/strata-api-key.txt"))
_REWRITE_MODEL = os.environ.get("INFRA_AGENT_MODEL", "qwen4-35ba3b")


def _fast_rewrite_fuzzy_query(raw_query: str) -> str:
    """Use local fast Qwen4-35B (non-thinking, ~180ms, strict 1.0s cap) to rewrite vague NL queries into sharp search keywords."""
    if os.environ.get("SYSUMIRROR_DISABLE_LLM_REWRITE", "").strip() in ("1", "true", "yes"):
        return ""
    q = (raw_query or "").strip()
    if len(q) < 6 or len(q) > 120:
        return ""
    key = q.lower()
    now = time.monotonic()
    with _REWRITE_LOCK:
        cached = _REWRITE_CACHE.get(key)
        if cached and (now - cached[0]) < 1800.0:
            return cached[1]

    rewritten = ""
    conn = None
    try:
        api_key = _API_KEY_FILE.read_text(encoding="utf-8").strip() if _API_KEY_FILE.is_file() else ""
        payload = json.dumps({
            "model": _REWRITE_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是搜索引擎查询改写器。将用户口语化、模糊或带缩写的问题改写为 1 条最精准的网页搜索关键词短语（用空格分隔核心词，保留关键地名/机构/专业术语，展开明显缩写如中珠->中山大学珠海校区、显卡爆了->显存不足 OOM，不超过 24 字）。"
                        "只输出改写后的关键词本身，不要解释、不要引号、不要标点。"
                    ),
                },
                {"role": "user", "content": q},
            ],
            "stream": False,
            "temperature": 0.1,
            "max_tokens": 36,
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode("utf-8")
        hdrs = {"Content-Type": "application/json", "Content-Length": str(len(payload))}
        if api_key:
            hdrs["Authorization"] = f"Bearer {api_key}"
        conn = http.client.HTTPConnection("127.0.0.1", 8080, timeout=1.65)
        conn.request("POST", "/v1/chat/completions", body=payload, headers=hdrs)
        resp = conn.getresponse()
        if resp.status == 200:
            data = json.loads(resp.read(16000).decode("utf-8", "replace"))
            txt = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
            txt = re.sub(r"[\r\n\"'“”‘’《》【】]+", " ", txt)
            txt = re.sub(r"\s+", " ", txt).strip()[:64]
            if txt and txt.lower() != key and not contains_sensitive_secret(txt):
                rewritten = txt
    except Exception:
        rewritten = ""
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    with _REWRITE_LOCK:
        if len(_REWRITE_CACHE) > 256:
            oldest = sorted(_REWRITE_CACHE.items(), key=lambda kv: kv[1][0])[:64]
            for k, _ in oldest:
                _REWRITE_CACHE.pop(k, None)
        _REWRITE_CACHE[key] = (now, rewritten)
    return rewritten


def classify_intent(query: str) -> tuple[str, bool, list[str]]:
    """Backward-compatible wrapper returning (intent, is_realtime, provider_names)."""
    p = plan_query(query)
    return p.intent, p.is_realtime, p.providers


def ttl_for_intent(intent: str, is_realtime: bool) -> float:
    if is_realtime:
        return 600.0
    if intent in ("academic", "package"):
        return 24 * 3600.0
    return 6 * 3600.0


def rrf_fuse(
    ranked_lists: list[tuple[str, float, list[dict[str, Any]]]],
    *,
    limit: int = 8,
    max_per_host: int = 2,
    k: float = 60.0,
    click_signals: dict[str, tuple[int, int]] | None = None,
    plan: QueryPlan | None = None,
) -> list[dict[str, Any]]:
    """Relevance-Verified Reciprocal Rank Fusion + domain priors + click boost + host diversity."""
    by_url: dict[str, dict[str, Any]] = {}
    for src_name, weight, items in ranked_lists:
        for rank, item in enumerate(items, start=1):
            raw_u = item.get("url") or ""
            if not is_public_web_url(raw_u):
                continue
            canon = canonicalize_url(raw_u)
            if not canon:
                continue
            if contains_sensitive_secret(item.get("title") or "") or contains_sensitive_secret(item.get("snippet") or ""):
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
                if item.get("academic") or slot.get("academic"):
                    slot["academic"] = merge_academic_meta(slot.get("academic"), item.get("academic"))

    # Apply relevance verification gate, domain quality priors, and log-dampened click boosts
    survivors: list[dict[str, Any]] = []
    fallback_pool: list[dict[str, Any]] = []
    for canon, slot in by_url.items():
        rel_mult = 1.0
        drop = False
        if plan is not None:
            rel_mult, drop = score_result_relevance(slot, plan)
        slot["rrf_score"] = slot["rrf_score"] * rel_mult + domain_quality_prior(slot.get("source") or "")
        slot["relevance"] = rel_mult
        if click_signals:
            tot_c, q_c = click_signals.get(canon, (0, 0))
            slot["clicks"] = tot_c
            if tot_c > 0 or q_c > 0:
                boost = 0.008 * math.log1p(tot_c) + 0.015 * math.log1p(q_c)
                slot["rrf_score"] += boost
                slot["click_boosted"] = True
        else:
            slot.setdefault("clicks", 0)
        if drop:
            # Never resurrect hard dictionary/shopping traps (rel_mult <= 0.02) even as fallback!
            if rel_mult > 0.02:
                fallback_pool.append(slot)
        else:
            survivors.append(slot)

    # Never drop everything if upstream only had weak candidates; otherwise strictly discard garbage!
    pool = survivors if survivors else fallback_pool[:3]
    ranked = sorted(pool, key=lambda x: x["rrf_score"], reverse=True)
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
    """Standalone Hybrid Search Mid-Platform Engine (Public Web Only)."""

    def __init__(
        self,
        db_path: Path | str = DEFAULT_DB_PATH,
        providers: dict[str, SearchProvider] | None = None,
        max_workers: int = 12,
        plugins_dir: Path | str | None = None,
        load_plugins: bool = True,
        enable_llm_rewrite: bool | None = None,
    ) -> None:
        self.store = SearchStore(db_path=db_path)
        self.plugins = PluginRegistry()
        self._custom_providers = providers is not None
        self.hotlist = HotlistManager(self.store, start_scheduler=(not self._custom_providers))
        self.providers = providers if providers is not None else build_default_providers()
        self._enable_llm_rewrite = (not self._custom_providers) if enable_llm_rewrite is None else bool(enable_llm_rewrite)
        if load_plugins:
            self.plugins.load_directory(plugins_dir)
            for pname, prov in self.plugins.providers.items():
                self.providers[pname] = prov
        for prov in self.providers.values():
            prov.transport_resolver = self.plugins.resolve_opener
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="search-eng")
        self._inflight_lock = threading.Lock()
        self._inflight: dict[str, _InflightSlot] = {}
        self._swr_inflight: set[str] = set()
        self._metrics_lock = threading.Lock()
        self._total_queries = 0
        self._l1_hits = 0
        self._local_only_hits = 0
        self._coalesced_hits = 0
        self._swr_refreshes = 0
        self._total_fetches = 0
        self._l2_fetch_hits = 0

    def _select_providers(self, intent_names: list[str], explicit: list[str] | None = None) -> list[SearchProvider]:
        if explicit:
            chosen = [self.providers[n] for n in explicit if n in self.providers and self.providers[n].enabled()]
            if chosen:
                return chosen
        order = list(intent_names)
        for opt in ("searxng", "tavily"):
            if opt in self.providers and self.providers[opt].enabled() and opt not in order:
                order.insert(0, opt)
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
        return selected[:5]

    def suggest(self, prefix: str, *, limit: int = 8) -> list[dict[str, Any]]:
        """Blend local popular/indexed suggestions with live 360 autocomplete suggestions."""
        lim = max(1, min(10, int(limit or 8)))
        # Prefer live neutral autocomplete first, then supplement with public indexed page titles
        p = (prefix or "").strip()
        if len(p) < 2:
            return []
        merged: list[dict[str, Any]] = []
        seen: set[str] = set()
        if not self._custom_providers:
            for w in fetch_live_suggestions(p, limit=lim):
                if w.lower() not in seen:
                    seen.add(w.lower())
                    merged.append({"text": w, "kind": "suggest", "score": 0})
                if len(merged) >= lim:
                    return merged
        for row in self.store.suggest(p, limit=lim):
            t = str(row.get("text") or "")
            if t and t.lower() not in seen:
                seen.add(t.lower())
                merged.append(row)
            if len(merged) >= lim:
                break
        return merged[:lim]

    def _schedule_swr_refresh(self, cache_key: str, query: str, count: int, providers: list[str] | None) -> None:
        with self._inflight_lock:
            if cache_key in self._swr_inflight:
                return
            self._swr_inflight.add(cache_key)

        def _refresh() -> None:
            try:
                res = self.search(query, count=count, mode="live", providers=providers)
                p = plan_query(query)
                self.store.put_cached_query(cache_key, query, p.intent, res, ttl_for_intent(p.intent, p.is_realtime))
                with self._metrics_lock:
                    self._swr_refreshes += 1
            except Exception:
                pass
            finally:
                with self._inflight_lock:
                    self._swr_inflight.discard(cache_key)

        try:
            self._pool.submit(_refresh)
        except Exception:
            with self._inflight_lock:
                self._swr_inflight.discard(cache_key)

    def search(
        self,
        query: str,
        *,
        count: int = 6,
        page: int = 1,
        mode: str = "hybrid",
        providers: list[str] | None = None,
        exclude_urls: list[str] | None = None,
    ) -> dict[str, Any]:
        q = assert_safe_query(query)
        limit = max(1, min(15, int(count or 6)))
        pg = max(1, min(5, int(page or 1)))
        mode_norm = mode if mode in ("hybrid", "local_only", "live") else "hybrid"
        plan = self.plugins.rewrite_plan(plan_query(q))
        intent, is_rt, routed_names = plan.intent, plan.is_realtime, plan.providers
        excl_set = {canonicalize_url(u) for u in (exclude_urls or []) if u}

        with self._metrics_lock:
            self._total_queries += 1

        if mode_norm == "local_only":
            t0 = time.monotonic()
            local_hits = [
                h for h in self.store.search_local_fts(plan.clean_query, limit=limit * 2, offset=(pg - 1) * limit)
                if matches_plan_filters(h, plan) and h.get("url") not in excl_set
            ][:limit]
            with self._metrics_lock:
                self._local_only_hits += 1
            return {
                "query": q,
                "intent": intent,
                "mode": "local_only",
                "page": pg,
                "has_more": len(local_hits) >= limit and pg < 5,
                "cache_hit": "local_fts",
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
                "count": len(local_hits),
                "providers_used": ["local_index"],
                "highlight_terms": plan.highlight_terms,
                "untrusted_web_content": True,
                "results": local_hits,
            }

        cache_key = f"v3::{q.lower()}::{limit}::p{pg}::{','.join(sorted(providers or []))}::{mode_norm}"
        if mode_norm != "live":
            cached, is_stale = self.store.get_cached_query_with_swr(cache_key)
            if cached is not None:
                with self._metrics_lock:
                    self._l1_hits += 1
                res_list = [r for r in (cached.get("results") or []) if r.get("url") not in excl_set and is_public_web_url(r.get("url") or "")]
                cached_out = dict(cached)
                cached_out["results"] = res_list
                cached_out["count"] = len(res_list)
                cached_out["page"] = pg
                cached_out["has_more"] = pg < 5 and len(cached.get("results") or []) > 0
                cached_out["cache_hit"] = "l1_swr" if is_stale else "l1_query_cache"
                cached_out["elapsed_ms"] = 1
                if is_stale and pg == 1:
                    self._schedule_swr_refresh(cache_key, q, limit, providers)
                return cached_out

        owner = False
        with self._inflight_lock:
            slot = self._inflight.get(cache_key)
            if slot is None:
                slot = _InflightSlot()
                self._inflight[cache_key] = slot
                owner = True

        if not owner:
            slot.event.wait(timeout=14.0)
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
            local_hits = [
                h for h in self.store.search_local_fts(plan.clean_query, limit=limit * 2, offset=(pg - 1) * limit)
                if matches_plan_filters(h, plan) and h.get("url") not in excl_set
            ][:limit]

            # Local fastpath ONLY when local index has high-precision fresh hits (>= 0.72 overlap)
            strong_local = [h for h in local_hits if h.get("local_overlap", 0) >= 0.72 and h.get("age_s", 0) < 6 * 3600]
            if pg == 1 and mode_norm == "hybrid" and not is_rt and not providers and not plan.site_filter and len(strong_local) >= min(limit, 5):
                with self._metrics_lock:
                    self._local_only_hits += 1
                payload = {
                    "query": q,
                    "intent": intent,
                    "mode": "hybrid",
                    "page": pg,
                    "has_more": pg < 5,
                    "cache_hit": "local_fts_fastpath",
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                    "count": len(strong_local[:limit]),
                    "providers_used": ["local_index"],
                    "highlight_terms": plan.highlight_terms,
                    "untrusted_web_content": True,
                    "results": strong_local[:limit],
                }
                self.store.put_cached_query(cache_key, q, intent, payload, ttl_for_intent(intent, is_rt))
                self.store.record_query(plan.clean_query)
                slot.result = payload
                return payload

            selected = self._select_providers(routed_names, explicit=providers)

            # Fast parallel LLM query rewriting for fuzzy / conversational / abbreviated user queries!
            rw_fut = None
            if self._enable_llm_rewrite and plan.is_fuzzy_nl and pg == 1 and not providers:
                rw_fut = self._pool.submit(_fast_rewrite_fuzzy_query, plan.clean_query)

            futs: dict[concurrent.futures.Future, tuple[SearchProvider, str, float]] = {}
            for p in selected:
                pq = plan.api_query if p.uses_api_query else (f"site:{plan.site_filter} {plan.clean_query}" if plan.site_filter else plan.clean_query)
                # Dynamically calibrate Bing weight: strong for pure English, secondary for Chinese
                eff_w = p.weight
                if p.name == "bing_rss" and not plan.has_cjk:
                    eff_w = 1.20
                futs[self._pool.submit(p.execute, pq, min(10, limit + 2), pg)] = (p, p.name, eff_w)

            # If fast rewrite finished quickly and changed the query meaningfully, fire a parallel expanded search on so360!
            if rw_fut is not None:
                try:
                    rw_q = rw_fut.result(timeout=1.7)
                    if rw_q and rw_q.lower() != plan.clean_query.lower():
                        plan.rewrite_query = rw_q
                        so_p = self.providers.get("so360")
                        if so_p and so_p.enabled() and so_p.circuit_state() != "open":
                            futs[self._pool.submit(so_p.execute, rw_q, min(8, limit), 1)] = (so_p, "so360_rewrite", 1.35)
                except Exception:
                    pass

            ranked_lists: list[tuple[str, float, list[dict[str, Any]]]] = []
            all_explicit_scholarly = bool(
                providers and selected and all(p.category in ("academic", "model_hub") for p in selected)
            )
            if local_hits and not all_explicit_scholarly:
                ranked_lists.append(("local_index", 0.95, local_hits))

            provider_reports: list[dict[str, Any]] = []
            used_names: list[str] = ["local_index"] if local_hits else []
            for fut, (prov, label_name, eff_w) in futs.items():
                try:
                    raw_items = fut.result(timeout=prov.timeout_s + 1.5)
                    items = [
                        it for it in raw_items
                        if matches_plan_filters(it, plan) and canonicalize_url(it.get("url", "")) not in excl_set
                    ]
                    provider_reports.append({"name": label_name, "ok": True, "count": len(items)})
                    if items:
                        ranked_lists.append((label_name, eff_w, items))
                        if label_name not in used_names:
                            used_names.append(label_name)
                except Exception as e:
                    provider_reports.append({"name": label_name, "ok": False, "error": str(e)[:120]})

            all_cand_urls = [
                canonicalize_url(it.get("url", ""))
                for _, _, items in ranked_lists
                for it in items
                if is_public_web_url(it.get("url", ""))
            ]
            click_sigs = self.store.get_click_signals(list(set(all_cand_urls)), query=plan.clean_query)
            fused = rrf_fuse(ranked_lists, limit=limit, max_per_host=2, click_signals=click_sigs, plan=plan)
            fused = self.plugins.rerank_results(plan, fused)[:limit]

            for item in fused:
                u = item.get("url", "")
                if is_public_web_url(u):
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
                "rewrite_query": plan.rewrite_query,
                "intent": intent,
                "mode": mode_norm,
                "page": pg,
                "has_more": pg < 5 and len(fused) > 0,
                "cache_hit": "miss",
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
                "count": len(fused),
                "providers_used": used_names,
                "provider_reports": provider_reports,
                "highlight_terms": plan.highlight_terms,
                "untrusted_web_content": True,
                "results": fused,
            }
            if fused:
                self.store.put_cached_query(cache_key, q, intent, payload, ttl_for_intent(intent, is_rt))
                if pg == 1:
                    self.store.record_query(plan.clean_query)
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
                res = fut.result(timeout=14.0)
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
            "results": merged,
        }

    def fetch_url(self, raw_url: str, *, max_chars: int = 6000, force_refresh: bool = False) -> dict[str, Any]:
        with self._metrics_lock:
            self._total_fetches += 1

        # Strictly public http(s) URLs only — never allow reading internal doc:// or private hosts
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
        unreadable, reason = detect_unreadable_page(fetched["title"], fetched["text"], final_url=fetched["final_url"])
        if not unreadable:
            try:
                self.store.upsert_page(
                    fetched["canonical_url"],
                    title=fetched["title"],
                    snippet=fetched["text"][:320],
                    body=fetched["text"],
                    source="web_fetch",
                    is_full_page=True,
                )
            except ValueError:
                pass
        return {
            "url": raw_url,
            "final_url": fetched["final_url"],
            "title": fetched["title"],
            "content_type": fetched["content_type"],
            "chars": fetched["chars"],
            "truncated": fetched["chars"] > max_chars,
            "cache_hit": "miss",
            "unreadable": unreadable,
            "unreadable_reason": reason,
            "untrusted_web_content": True,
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
                res = fut.result(timeout=16.0)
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
        hit = self.store.resolve_and_record_click(doc_id, query=query)
        if hit and hit.get("needs_enrich") and is_public_web_url(hit["url"]):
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
                "swr_refreshes": self._swr_refreshes,
                "query_cache_hit_pct": q_hit_pct,
                "total_fetches": tf,
                "l2_page_hits": self._l2_fetch_hits,
                "page_cache_hit_pct": f_hit_pct,
            }

        provs = [p.stats() for p in self.providers.values() if p.enabled()]
        if public:
            st["recent_docs"] = [d for d in st["recent_docs"] if is_public_web_url(d["url"])][:6]
        return {
            "runtime": runtime,
            "index": st,
            "providers": provs,
            "plugins": self.plugins.stats(),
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
    return _SINGLETON
