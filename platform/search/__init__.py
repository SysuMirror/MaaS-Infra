"""SysuMirror Standalone Hybrid Search Engine Mid-Platform (`platform/search/`).

Combines:
- L1 normalized query cache + in-flight request coalescing
- L2 persistent plain-text web page cache (SSRF-hardened, zero-JS)
- L3 SQLite FTS5 + BM25 local full-text search index (CJK bigram + ASCII)
- Multi-provider intent-routed concurrent search (Bing RSS, 360, GitHub Repos/Issues,
  arXiv, OpenAlex, npmmirror + optional SearXNG/Tavily/Bocha) with per-provider
  token-bucket rate limits, circuit breakers, and RRF result fusion.
"""
from __future__ import annotations

from .engine import SearchEngine, get_search_engine
from .safety import (
    assert_safe_public_url,
    assert_safe_query,
    canonicalize_url,
    extract_safe_plain_text,
    is_private_ip,
)

__all__ = [
    "SearchEngine",
    "get_search_engine",
    "assert_safe_public_url",
    "assert_safe_query",
    "canonicalize_url",
    "extract_safe_plain_text",
    "is_private_ip",
]
