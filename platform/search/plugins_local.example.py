"""Example Local Search Plugin (copy into `platform/search/plugins_local/local_sources.py`).

`platform/search/plugins_local/` is gitignored and excluded from GitHub publishing, so local proxy
routes, domestic commercial search APIs (for WeChat Official Accounts / Xiaohongshu / Zhihu),
or API keys stay strictly on your server.
"""
from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

from search.providers import SearchProvider, _safe_result

PLUGIN_NAME = "local-proxy-and-commercial-api-example"
PLUGIN_VERSION = "1.1"


class BochaWebSearchProvider(SearchProvider):
    """Example domestic compliant commercial Search API (Bocha AI) covering WeChat MP, Xiaohongshu, Zhihu & full CN web.

    Enable by setting `BOCHA_API_KEY` in gitignored `deploy/search-local.env` and copying this file into `plugins_local/`.
    """

    name = "bocha"
    label = "博查全网(含公众号/小红书)"
    category = "general"
    weight = 1.50
    rate_per_sec = 4.0
    burst = 8.0
    timeout_s = 6.0

    def enabled(self) -> bool:
        return bool(os.environ.get("BOCHA_API_KEY", "").strip())

    def _search_impl(self, query: str, count: int, page: int = 1) -> list[dict[str, Any]]:
        if page > 1:
            return []
        key = os.environ.get("BOCHA_API_KEY", "").strip()
        payload = json.dumps({
            "query": query,
            "freshness": "noLimit",
            "summary": True,
            "count": min(10, count),
        }).encode("utf-8")
        raw = self._http_req(
            "https://api.bochaai.com/v1/web-search",
            data=payload,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            max_bytes=220_000,
        )
        data = json.loads(raw)
        pages = (((data.get("data") or {}).get("webPages")) or {}).get("value") or []
        out: list[dict[str, Any]] = []
        for p in pages:
            snip = p.get("summary") or p.get("snippet") or ""
            item = _safe_result(
                p.get("name") or "",
                p.get("url") or "",
                snip,
                self.name,
                published=str(p.get("datePublished") or "")[:10],
            )
            if item:
                out.append(item)
            if len(out) >= count:
                break
        return out


def register(api) -> None:
    # 1. Optional outbound proxy transport for global providers (Wikipedia, StackOverflow, HN, HF, arXiv, GitHub)
    proxy_url = os.environ.get("SYSUMIRROR_SEARCH_GLOBAL_PROXY", "").strip()
    if proxy_url:
        proxied_opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url})
        )

        def resolve_transport(provider_name: str, url: str, requires_global_net: bool):
            return proxied_opener if requires_global_net else None

        api.register_transport(resolve_transport)

    # 2. Optional domestic compliant commercial search API (Bocha: WeChat Official Accounts + Xiaohongshu + Zhihu)
    if os.environ.get("BOCHA_API_KEY", "").strip():
        api.register_provider(BochaWebSearchProvider())

        def include_bocha(plan):
            if "bocha" not in plan.providers:
                plan.providers.insert(0, "bocha")
            return plan

        api.register_query_rewriter(include_bocha)
