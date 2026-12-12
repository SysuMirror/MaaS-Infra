"""Pluggable Multi-Engine Search Providers with per-provider Token Bucket & Circuit Breaker."""
from __future__ import annotations

import html
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from .safety import UNSAFE_HOST_RE, UNSAFE_QUERY_RE, USER_AGENT


def _clean_text(s: str, max_len: int = 360) -> str:
    s = html.unescape(re.sub(r"<[^>]+>", " ", str(s or "")))
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()[:max_len]


def _host_of(url: str) -> str:
    try:
        u = urllib.parse.urlsplit(url)
        if u.scheme not in ("http", "https") or not u.hostname:
            return ""
        return u.hostname.lower()
    except Exception:
        return ""


def _safe_result(title: str, url: str, snippet: str, provider: str, *, published: str = "", extra: dict | None = None) -> dict[str, Any] | None:
    host = _host_of(url)
    if not host:
        return None
    if UNSAFE_HOST_RE.search(host) or UNSAFE_QUERY_RE.search(title):
        return None
    out: dict[str, Any] = {
        "title": _clean_text(title, 180) or url,
        "url": url.strip(),
        "source": host,
        "provider": provider,
        "snippet": _clean_text(snippet, 360),
    }
    if published:
        out["published"] = published[:48]
    if extra:
        out.update(extra)
    return out


class SearchProvider:
    """Base provider with independent token-bucket rate limiter, circuit breaker, and EWMA telemetry."""

    name: str = "base"
    label: str = "Base"
    category: str = "general"  # general | code | academic | package
    weight: float = 1.0
    rate_per_sec: float = 2.0
    burst: float = 4.0
    fail_threshold: int = 3
    cooldown_s: float = 60.0
    timeout_s: float = 8.0

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tokens = float(self.burst)
        self._last_refill = time.monotonic()
        self._consecutive_fails = 0
        self._open_until = 0.0
        self.requests = 0
        self.successes = 0
        self.failures = 0
        self.rate_limited = 0
        self.ewma_ms = 0.0
        self.last_error = ""
        self.last_ok_at = 0.0

    def enabled(self) -> bool:
        return True

    def circuit_state(self) -> str:
        now = time.monotonic()
        with self._lock:
            if self._open_until <= 0.0:
                return "closed"
            if now < self._open_until:
                return "open"
            return "half_open"

    def can_call(self) -> tuple[bool, str]:
        if not self.enabled():
            return False, "disabled"
        now = time.monotonic()
        with self._lock:
            if self._open_until > now:
                return False, f"circuit_open({int(self._open_until - now)}s)"
            elapsed = max(0.0, now - self._last_refill)
            self._tokens = min(self.burst, self._tokens + elapsed * self.rate_per_sec)
            self._last_refill = now
            if self._tokens < 1.0:
                self.rate_limited += 1
                return False, "rate_limited"
            self._tokens -= 1.0
            self.requests += 1
            return True, "ok"

    def record_success(self, latency_ms: float) -> None:
        with self._lock:
            self.successes += 1
            self._consecutive_fails = 0
            self._open_until = 0.0
            self.last_error = ""
            self.last_ok_at = time.time()
            self.ewma_ms = latency_ms if self.ewma_ms == 0.0 else (0.7 * self.ewma_ms + 0.3 * latency_ms)

    def record_failure(self, err: str, *, trip_immediately: bool = False) -> None:
        with self._lock:
            self.failures += 1
            self._consecutive_fails += 1
            self.last_error = str(err)[:160]
            if trip_immediately or self._consecutive_fails >= self.fail_threshold:
                # Exponential backoff capped at 300s
                mult = min(5, max(1, self._consecutive_fails - self.fail_threshold + 1))
                self._open_until = time.monotonic() + min(300.0, self.cooldown_s * mult)

    def execute(self, query: str, count: int = 5) -> list[dict[str, Any]]:
        ok, reason = self.can_call()
        if not ok:
            raise RuntimeError(f"{self.name}: {reason}")
        t0 = time.monotonic()
        try:
            items = self._search_impl(query, count)
            self.record_success((time.monotonic() - t0) * 1000.0)
            return items
        except urllib.error.HTTPError as he:
            trip = he.code in (403, 429, 503)
            self.record_failure(f"HTTP {he.code}", trip_immediately=trip)
            raise
        except Exception as e:
            self.record_failure(str(e))
            raise

    def _search_impl(self, query: str, count: int) -> list[dict[str, Any]]:
        raise NotImplementedError

    def _http_get(self, url: str, headers: dict[str, str] | None = None, max_bytes: int = 400_000) -> str:
        hdrs = {
            "User-Agent": USER_AGENT,
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        }
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(url, headers=hdrs)
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            raw = r.read(max_bytes)
            return raw.decode("utf-8", "replace")

    def stats(self) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            state = "closed" if self._open_until <= 0 else ("open" if now < self._open_until else "half_open")
            rem = int(max(0, self._open_until - now)) if state == "open" else 0
            return {
                "name": self.name,
                "label": self.label,
                "category": self.category,
                "enabled": self.enabled(),
                "circuit": state,
                "cooldown_rem_s": rem,
                "requests": self.requests,
                "successes": self.successes,
                "failures": self.failures,
                "rate_limited": self.rate_limited,
                "ewma_ms": round(self.ewma_ms, 1),
                "last_error": self.last_error,
            }


class BingRssProvider(SearchProvider):
    name = "bing_rss"
    label = "Bing 综合检索"
    category = "general"
    weight = 1.15
    rate_per_sec = 3.0
    burst = 6.0
    timeout_s = 9.0

    def _search_impl(self, query: str, count: int) -> list[dict[str, Any]]:
        url = "https://cn.bing.com/search?" + urllib.parse.urlencode({"q": query, "format": "rss", "adlt": "strict"})
        xml = self._http_get(url, headers={"Accept": "application/rss+xml, application/xml, text/xml"})
        out: list[dict[str, Any]] = []
        for m in re.finditer(r"(?is)<item>(.*?)</item>", xml):
            blk = m.group(1)

            def grab(tag: str) -> str:
                mm = re.search(rf"(?is)<{tag}[^>]*>(.*?)</{tag}>", blk)
                if not mm:
                    return ""
                val = re.sub(r"(?is)^<!\[CDATA\[(.*?)\]\]>$", r"\1", mm.group(1).strip())
                return _clean_text(val, 400)

            item = _safe_result(grab("title"), grab("link"), grab("description"), self.name, published=grab("pubDate"))
            if item:
                out.append(item)
            if len(out) >= count:
                break
        return out


class So360Provider(SearchProvider):
    """360 搜索 (so.com) general CN/EN web fallback — verified zero-CAPTCHA on campus network."""

    name = "so360"
    label = "360 网页检索"
    category = "general"
    weight = 0.92
    rate_per_sec = 1.5
    burst = 3.0
    timeout_s = 8.0

    def _search_impl(self, query: str, count: int) -> list[dict[str, Any]]:
        url = "https://www.so.com/s?" + urllib.parse.urlencode({"q": query, "src": "srp"})
        body = self._http_get(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
                "Accept": "text/html,application/xhtml+xml",
            },
            max_bytes=500_000,
        )
        if any(k in body.lower() for k in ("captcha", "antispider", "安全验证")):
            raise RuntimeError("360 triggered verification gate")
        out: list[dict[str, Any]] = []
        for m in re.finditer(r'(?is)<li[^>]*class="[^"]*res-list[^"]*"[^>]*>(.*?)</li>', body):
            blk = m.group(1)
            link_m = re.search(r'(?is)<h3[^>]*>.*?<a[^>]+href="(https?://[^"]+)"[^>]*>(.*?)</a>', blk)
            if not link_m:
                continue
            href = html.unescape(link_m.group(1))
            # Prefer real direct URL from data-mdurl when so.com wraps link
            md_m = re.search(r'data-mdurl="(https?://[^"]+)"', blk)
            if md_m:
                href = html.unescape(md_m.group(1))
            if "so.com/link" in href:
                continue
            title = _clean_text(link_m.group(2), 180)
            desc_m = re.search(r'(?is)<p[^>]*class="[^"]*res-desc[^"]*"[^>]*>(.*?)</p>', blk)
            snip = _clean_text(desc_m.group(1), 360) if desc_m else ""
            item = _safe_result(title, href, snip, self.name)
            if item:
                out.append(item)
            if len(out) >= count:
                break
        return out


class GithubRepoProvider(SearchProvider):
    name = "github_repo"
    label = "GitHub 开源仓库"
    category = "code"
    weight = 1.2
    rate_per_sec = 0.4  # GitHub unauth search limit ~10 req/min
    burst = 3.0
    timeout_s = 8.0

    def _search_impl(self, query: str, count: int) -> list[dict[str, Any]]:
        hdrs = {"Accept": "application/vnd.github+json"}
        gh_tok = os.environ.get("GITHUB_TOKEN", "").strip()
        if gh_tok:
            hdrs["Authorization"] = f"Bearer {gh_tok}"
        url = "https://api.github.com/search/repositories?" + urllib.parse.urlencode(
            {"q": query, "per_page": min(8, count), "sort": "stars"}
        )
        data = json.loads(self._http_get(url, headers=hdrs))
        out: list[dict[str, Any]] = []
        for r in data.get("items") or []:
            stars = r.get("stargazers_count", 0)
            lang = r.get("language") or ""
            desc = r.get("description") or ""
            snip = f"★ {stars}" + (f" · {lang}" if lang else "") + (f" — {desc}" if desc else "")
            item = _safe_result(r.get("full_name", ""), r.get("html_url", ""), snip, self.name, published=r.get("updated_at", ""))
            if item:
                out.append(item)
        return out


class GithubIssueProvider(SearchProvider):
    name = "github_issue"
    label = "GitHub Issues / 排障"
    category = "code"
    weight = 1.15
    rate_per_sec = 0.4
    burst = 3.0
    timeout_s = 8.0

    def _search_impl(self, query: str, count: int) -> list[dict[str, Any]]:
        hdrs = {"Accept": "application/vnd.github+json"}
        gh_tok = os.environ.get("GITHUB_TOKEN", "").strip()
        if gh_tok:
            hdrs["Authorization"] = f"Bearer {gh_tok}"
        url = "https://api.github.com/search/issues?" + urllib.parse.urlencode({"q": query, "per_page": min(8, count)})
        data = json.loads(self._http_get(url, headers=hdrs))
        out: list[dict[str, Any]] = []
        for r in data.get("items") or []:
            state = r.get("state", "")
            comments = r.get("comments", 0)
            body_preview = _clean_text(r.get("body") or "", 220)
            snip = f"[{state} · {comments} 条讨论] {body_preview}"
            item = _safe_result(r.get("title", ""), r.get("html_url", ""), snip, self.name, published=r.get("updated_at", ""))
            if item:
                out.append(item)
        return out


class ArxivProvider(SearchProvider):
    name = "arxiv"
    label = "arXiv 论文库"
    category = "academic"
    weight = 1.25
    rate_per_sec = 0.5
    burst = 2.0
    timeout_s = 10.0

    def _search_impl(self, query: str, count: int) -> list[dict[str, Any]]:
        # Strip CJK filler words if mixed with English paper title for sharper arXiv matching
        q_clean = re.sub(r"[，。？！、；：]+", " ", query).strip()
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
            {"search_query": f"all:{q_clean}", "start": 0, "max_results": min(8, count)}
        )
        xml = self._http_get(url, headers={"Accept": "application/atom+xml"})
        out: list[dict[str, Any]] = []
        for m in re.finditer(r"(?is)<entry>(.*?)</entry>", xml):
            blk = m.group(1)
            tm = re.search(r"(?is)<title>(.*?)</title>", blk)
            im = re.search(r"(?is)<id>(https?://[^<]+)</id>", blk)
            sm = re.search(r"(?is)<summary>(.*?)</summary>", blk)
            pm = re.search(r"(?is)<published>([^<]+)</published>", blk)
            if not (tm and im):
                continue
            authors = [_clean_text(a, 40) for a in re.findall(r"(?is)<author>\s*<name>(.*?)</name>", blk)[:3]]
            pub = (pm.group(1)[:10] if pm else "")
            prefix = f"[arXiv {pub}" + (f" · {', '.join(authors)}" if authors else "") + "] "
            item = _safe_result(tm.group(1), im.group(1).strip(), prefix + (sm.group(1) if sm else ""), self.name, published=pub)
            if item:
                out.append(item)
        return out


class OpenAlexProvider(SearchProvider):
    name = "openalex"
    label = "OpenAlex 学术引擎"
    category = "academic"
    weight = 1.1
    rate_per_sec = 2.0
    burst = 4.0
    timeout_s = 9.0

    @staticmethod
    def _reconstruct_abstract(inv: dict | None) -> str:
        if not isinstance(inv, dict) or not inv:
            return ""
        pos_words: list[tuple[int, str]] = []
        for word, positions in inv.items():
            for p in positions or []:
                if isinstance(p, int) and p < 80:
                    pos_words.append((p, word))
        pos_words.sort(key=lambda x: x[0])
        return " ".join(w for _, w in pos_words)

    def _search_impl(self, query: str, count: int) -> list[dict[str, Any]]:
        url = "https://api.openalex.org/works?" + urllib.parse.urlencode({"search": query, "per-page": min(6, count)})
        data = json.loads(self._http_get(url, headers={"Accept": "application/json"}))
        out: list[dict[str, Any]] = []
        for w in data.get("results") or []:
            title = w.get("display_name") or w.get("title") or ""
            link = (w.get("primary_location") or {}).get("landing_page_url") or w.get("doi") or w.get("id") or ""
            if link.startswith("10."):
                link = "https://doi.org/" + link
            year = w.get("publication_year") or ""
            cites = w.get("cited_by_count") or 0
            abst = self._reconstruct_abstract(w.get("abstract_inverted_index"))
            snip = f"[{year} · 被引 {cites}] {abst}"
            item = _safe_result(title, link, snip, self.name, published=str(year))
            if item:
                out.append(item)
        return out


class NpmMirrorProvider(SearchProvider):
    name = "npm_mirror"
    label = "npmmirror 包检索"
    category = "package"
    weight = 1.0
    rate_per_sec = 2.0
    burst = 4.0
    timeout_s = 7.0

    def _search_impl(self, query: str, count: int) -> list[dict[str, Any]]:
        url = "https://registry.npmmirror.com/-/v1/search?" + urllib.parse.urlencode({"text": query, "size": min(6, count)})
        data = json.loads(self._http_get(url, headers={"Accept": "application/json"}))
        out: list[dict[str, Any]] = []
        for obj in data.get("objects") or []:
            pkg = obj.get("package") or {}
            name = pkg.get("name") or ""
            ver = pkg.get("version") or ""
            links = pkg.get("links") or {}
            link = links.get("homepage") or links.get("repository") or links.get("npm") or f"https://www.npmjs.com/package/{name}"
            snip = f"v{ver} — {pkg.get('description') or ''}"
            item = _safe_result(name, link, snip, self.name)
            if item:
                out.append(item)
        return out


class SearxngProvider(SearchProvider):
    """Optional self-hosted SearXNG metasearch instance (auto-enabled when SEARCH_SEARXNG_URL is set)."""

    name = "searxng"
    label = "SearXNG 聚合"
    category = "general"
    weight = 1.3
    rate_per_sec = 5.0
    burst = 10.0
    timeout_s = 8.0

    def enabled(self) -> bool:
        return bool(os.environ.get("SEARCH_SEARXNG_URL", "").strip())

    def _search_impl(self, query: str, count: int) -> list[dict[str, Any]]:
        base = os.environ.get("SEARCH_SEARXNG_URL", "").strip().rstrip("/")
        url = f"{base}/search?" + urllib.parse.urlencode({"q": query, "format": "json", "safesearch": "2"})
        data = json.loads(self._http_get(url, headers={"Accept": "application/json"}))
        out: list[dict[str, Any]] = []
        for r in (data.get("results") or [])[:count]:
            item = _safe_result(r.get("title", ""), r.get("url", ""), r.get("content", ""), self.name)
            if item:
                out.append(item)
        return out


class TavilyProvider(SearchProvider):
    """Optional Tavily AI Search API (auto-enabled when TAVILY_API_KEY is set)."""

    name = "tavily"
    label = "Tavily AI 搜索"
    category = "general"
    weight = 1.35
    rate_per_sec = 2.0
    burst = 5.0
    timeout_s = 10.0

    def enabled(self) -> bool:
        return bool(os.environ.get("TAVILY_API_KEY", "").strip())

    def _search_impl(self, query: str, count: int) -> list[dict[str, Any]]:
        key = os.environ.get("TAVILY_API_KEY", "").strip()
        payload = json.dumps({"api_key": key, "query": query, "max_results": min(8, count), "search_depth": "basic"}).encode()
        req = urllib.request.Request(
            "https://api.tavily.com/search",
            data=payload,
            headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            data = json.loads(r.read(400_000).decode("utf-8", "replace"))
        out: list[dict[str, Any]] = []
        for r in data.get("results") or []:
            item = _safe_result(r.get("title", ""), r.get("url", ""), r.get("content", ""), self.name)
            if item:
                out.append(item)
        return out


def build_default_providers() -> dict[str, SearchProvider]:
    provs: list[SearchProvider] = [
        BingRssProvider(),
        So360Provider(),
        GithubRepoProvider(),
        GithubIssueProvider(),
        ArxivProvider(),
        OpenAlexProvider(),
        NpmMirrorProvider(),
        SearxngProvider(),
        TavilyProvider(),
    ]
    return {p.name: p for p in provs}
