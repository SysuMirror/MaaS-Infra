"""Pluggable Multi-Engine Search Providers with Token Bucket, Circuit Breaker & Live Autocomplete."""
from __future__ import annotations

import gzip
import html
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

from .safety import UNSAFE_HOST_RE, UNSAFE_QUERY_RE, USER_AGENT, contains_sensitive_secret, is_public_web_url

MOBILE_UA = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) "
    "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Mobile/15E148 Safari/604.1"
)
DESKTOP_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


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
    u_clean = str(url or "").strip()
    if not is_public_web_url(u_clean):
        return None
    host = _host_of(u_clean)
    if not host or UNSAFE_HOST_RE.search(host):
        return None
    clean_title = _clean_text(title, 180) or u_clean
    clean_snip = _clean_text(snippet, 360)
    if UNSAFE_QUERY_RE.search(clean_title) or contains_sensitive_secret(clean_title) or contains_sensitive_secret(clean_snip) or contains_sensitive_secret(u_clean):
        return None
    out: dict[str, Any] = {
        "title": clean_title,
        "url": u_clean,
        "source": host,
        "provider": provider,
        "snippet": clean_snip,
    }
    if published:
        out["published"] = published[:48]
    if extra:
        out.update(extra)
    return out


# Lightweight TTL cache for live query autocomplete suggestions
_SUG_LOCK = threading.Lock()
_SUG_CACHE: dict[str, tuple[float, list[str]]] = {}


def fetch_live_suggestions(prefix: str, limit: int = 6) -> list[str]:
    """Fetch real-time Chinese/English autocomplete suggestions via 360 Suggest (fast 700ms timeout, 10m cache)."""
    p = re.sub(r"\s+", " ", (prefix or "").strip())
    if len(p) < 2 or len(p) > 60 or UNSAFE_QUERY_RE.search(p):
        return []
    key = p.lower()
    now = time.monotonic()
    with _SUG_LOCK:
        cached = _SUG_CACHE.get(key)
        if cached and (now - cached[0]) < 600.0:
            return cached[1][:limit]
    words: list[str] = []
    try:
        url = "https://sug.so.360.cn/suggest?" + urllib.parse.urlencode(
            {"encodein": "utf-8", "encodeout": "utf-8", "format": "json", "word": p}
        )
        req = urllib.request.Request(url, headers={"User-Agent": DESKTOP_UA, "Accept-Language": "zh-CN,zh;q=0.9"})
        with urllib.request.urlopen(req, timeout=0.75) as r:
            data = json.loads(r.read(16000).decode("utf-8", "replace"))
        for row in data.get("result") or []:
            w = str(row.get("word") or "").strip()
            if w and w.lower() != key and not UNSAFE_QUERY_RE.search(w):
                words.append(w[:80])
            if len(words) >= 8:
                break
    except Exception:
        words = []
    with _SUG_LOCK:
        if len(_SUG_CACHE) > 256:
            oldest = sorted(_SUG_CACHE.items(), key=lambda kv: kv[1][0])[:64]
            for k, _ in oldest:
                _SUG_CACHE.pop(k, None)
        _SUG_CACHE[key] = (now, words)
    return words[:limit]


class SearchProvider:
    """Base provider with independent token-bucket rate limiter, circuit breaker, and EWMA telemetry."""

    name: str = "base"
    label: str = "Base"
    category: str = "general"  # general | code | academic | package | encyclopedia | model_hub
    weight: float = 1.0
    rate_per_sec: float = 2.0
    burst: float = 4.0
    fail_threshold: int = 3
    cooldown_s: float = 60.0
    timeout_s: float = 6.0
    requires_global_net: bool = False
    global_optional: bool = False
    uses_api_query: bool = False

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tokens = float(self.burst)
        self._last_refill = time.monotonic()
        self._consecutive_fails = 0
        self._open_until = 0.0
        self.transport_resolver: Callable[[str, str, bool], urllib.request.OpenerDirector | None] | None = None
        self.requests = 0
        self.successes = 0
        self.failures = 0
        self.rate_limited = 0
        self.ewma_ms = 0.0
        self.last_error = ""
        self.last_ok_at = 0.0

    def enabled(self) -> bool:
        if self.global_optional:
            if os.environ.get("SYSUMIRROR_SEARCH_ENABLE_GLOBAL", "").strip() in ("1", "true", "yes"):
                return True
            if self.transport_resolver is not None:
                try:
                    return self.transport_resolver(self.name, "https://example.com", True) is not None
                except Exception:
                    return False
            return False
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
                mult = min(5, max(1, self._consecutive_fails - self.fail_threshold + 1))
                self._open_until = time.monotonic() + min(300.0, self.cooldown_s * mult)

    def execute(self, query: str, count: int = 5, page: int = 1) -> list[dict[str, Any]]:
        ok, reason = self.can_call()
        if not ok:
            raise RuntimeError(f"{self.name}: {reason}")
        t0 = time.monotonic()
        try:
            try:
                items = self._search_impl(query, count, page=max(1, int(page or 1)))
            except TypeError:
                items = self._search_impl(query, count) if page <= 1 else []
            self.record_success((time.monotonic() - t0) * 1000.0)
            return items
        except urllib.error.HTTPError as he:
            trip = he.code in (403, 429, 503)
            self.record_failure(f"HTTP {he.code}", trip_immediately=trip)
            raise
        except Exception as e:
            self.record_failure(str(e))
            raise

    def _search_impl(self, query: str, count: int, page: int = 1) -> list[dict[str, Any]]:
        raise NotImplementedError

    def _http_req(
        self,
        url: str,
        *,
        data: bytes | None = None,
        method: str | None = None,
        headers: dict[str, str] | None = None,
        max_bytes: int = 480_000,
    ) -> str:
        hdrs = {
            "User-Agent": USER_AGENT,
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        }
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
        opener = None
        if self.transport_resolver is not None:
            try:
                opener = self.transport_resolver(self.name, url, self.requires_global_net)
            except Exception:
                opener = None
        ctx = opener.open(req, timeout=self.timeout_s) if opener is not None else urllib.request.urlopen(req, timeout=self.timeout_s)
        with ctx as r:
            raw = r.read(max_bytes)
            if (r.headers.get("Content-Encoding") or "").lower() == "gzip" or raw[:2] == b"\x1f\x8b":
                try:
                    raw = gzip.decompress(raw)
                except Exception:
                    pass
            return raw.decode("utf-8", "replace")

    def _http_get(self, url: str, headers: dict[str, str] | None = None, max_bytes: int = 480_000) -> str:
        return self._http_req(url, data=None, headers=headers, max_bytes=max_bytes)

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


class So360Provider(SearchProvider):
    """360 Mobile & Web Search (m.so.com/s + ajax pagination): high-relevance Chinese/bilingual primary web engine."""

    name = "so360"
    label = "360 综合检索"
    category = "general"
    weight = 1.45
    rate_per_sec = 8.0
    burst = 16.0
    timeout_s = 6.0

    _INTERNAL_SKIP = ("so.com", "360.cn", "360kan.com", "360.com")
    _SKIP_TITLES = frozenset({"相关搜索", "其他人还在搜", "大家还在搜", "为您推荐", "其他人还搜了", "猜您关注"})

    def _parse_mobile_html(self, body: str, count: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for m in re.finditer(r"(?is)<h3[^>]*>(.*?)</h3>", body):
            title = _clean_text(m.group(1), 180)
            if not title or len(title) < 4 or title in self._SKIP_TITLES:
                continue
            if title.endswith(("_360图片", "- 360文库", "的相关推荐", "_猜您关注", "_相关机构")):
                continue
            ctx = body[max(0, m.start() - 420) : m.end() + 720]
            real_url = ""
            jm = re.search(r'm\.so\.com/jump\?[^"\'<>]*\bu=([^&"\'<>]+)', ctx)
            if jm:
                real_url = urllib.parse.unquote(jm.group(1)).strip()
            else:
                dm = re.search(r'data-(?:pcurl|mdurl|url)="(https?://[^"]+)"', ctx)
                if dm:
                    real_url = html.unescape(dm.group(1)).strip()
            if not real_url.startswith(("http://", "https://")):
                continue
            host = _host_of(real_url)
            if not host or any(host == bad or host.endswith("." + bad) for bad in self._INTERNAL_SKIP):
                continue
            if real_url in seen:
                continue
            seen.add(real_url)

            # Extract crisp organic snippet right after the <h3> heading
            after = body[m.end() : m.end() + 1100]
            pm = re.search(
                r'(?is)<(?:p|div)[^>]*class="[^"]*(?:g-ellipsis|summary|desc|res-desc|p-line|content|abstract)[^"]*"[^>]*>(.*?)</(?:p|div)>',
                after,
            )
            snip = _clean_text(pm.group(1), 360) if pm else ""
            item = _safe_result(title, real_url, snip, self.name)
            if item:
                out.append(item)
            if len(out) >= count:
                break
        return out

    def _parse_desktop_html(self, d_body: str, count: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for blk in re.split(r'(?is)<li\s+class="res-list', d_body)[1:]:
            h3 = re.search(r"(?is)<h3[^>]*>(.*?)</h3>", blk)
            md = re.search(r'data-mdurl="(https?://[^"]+)"', blk)
            if not (h3 and md):
                continue
            href = html.unescape(md.group(1)).strip()
            if href in seen:
                continue
            host = _host_of(href)
            if not host or any(host == bad or host.endswith("." + bad) for bad in self._INTERNAL_SKIP):
                continue
            seen.add(href)
            desc_m = re.search(r'(?is)<p[^>]*class="[^"]*res-desc[^"]*"[^>]*>(.*?)</p>', blk)
            snip = _clean_text(desc_m.group(1), 360) if desc_m else ""
            item = _safe_result(h3.group(1), href, snip, self.name)
            if item:
                out.append(item)
            if len(out) >= count:
                break
        return out

    def _search_impl(self, query: str, count: int, page: int = 1) -> list[dict[str, Any]]:
        pg = max(1, int(page or 1))
        # Page 2+: desktop www.so.com/s?pn={pg} reliably returns fresh organic pages
        if pg > 1:
            d_url = "https://www.so.com/s?" + urllib.parse.urlencode({"q": query, "src": "srp", "pn": pg})
            d_body = self._http_get(d_url, headers={"User-Agent": DESKTOP_UA, "Accept": "text/html"}, max_bytes=520_000)
            items = self._parse_desktop_html(d_body, count)
            if not items and len(d_body) < 30_000 and any(k in d_body.lower() for k in ("captcha", "antispider", "安全验证")):
                raise RuntimeError("360 triggered verification gate")
            return items

        # Page 1: mobile m.so.com/s yields richest Chinese organic results + real snippets
        url = "https://m.so.com/s?" + urllib.parse.urlencode({"q": query})
        body = self._http_get(
            url,
            headers={
                "User-Agent": MOBILE_UA,
                "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
            },
            max_bytes=560_000,
        )
        items = self._parse_mobile_html(body, count)
        if items:
            return items

        # Fallback to desktop www.so.com/s if mobile layout yielded empty
        d_url = "https://www.so.com/s?" + urllib.parse.urlencode({"q": query, "src": "srp", "pn": 1})
        d_body = self._http_get(d_url, headers={"User-Agent": DESKTOP_UA, "Accept": "text/html"}, max_bytes=520_000)
        items = self._parse_desktop_html(d_body, count)
        if not items and len(body) < 30_000 and any(k in body.lower() for k in ("captcha", "antispider", "安全验证")):
            raise RuntimeError("360 triggered verification gate")
        return items


class JuejinProvider(SearchProvider):
    """Official Juejin Chinese Developer Article Search API — fast, clean JSON, high engineering signal."""

    name = "juejin"
    label = "掘金技术专栏"
    category = "code"
    weight = 1.15
    rate_per_sec = 3.0
    burst = 6.0
    timeout_s = 5.0
    uses_api_query = True

    def _search_impl(self, query: str, count: int, page: int = 1) -> list[dict[str, Any]]:
        cursor = str((max(1, page) - 1) * min(8, count))
        payload = json.dumps({
            "key_word": query,
            "id_type": 2,
            "cursor": cursor,
            "limit": min(8, count),
            "search_type": 0,
            "sort_type": 0,
            "version": 1,
        }).encode("utf-8")
        raw = self._http_req(
            "https://api.juejin.cn/search_api/v1/search",
            data=payload,
            headers={
                "User-Agent": DESKTOP_UA,
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            max_bytes=200_000,
        )
        data = json.loads(raw)
        out: list[dict[str, Any]] = []
        for row in data.get("data") or []:
            rm = row.get("result_model") or {}
            info = rm.get("article_info") or {}
            aid = str(info.get("article_id") or "").strip()
            if not aid:
                continue
            title = info.get("title") or ""
            brief = info.get("brief_content") or ""
            digg = int(info.get("digg_count") or 0)
            views = int(info.get("view_count") or 0)
            prefix = f"[👍 {digg} · {views} 阅读] " if (digg or views) else ""
            item = _safe_result(title, f"https://juejin.cn/post/{aid}", prefix + brief, self.name)
            if item:
                out.append(item)
            if len(out) >= count:
                break
        return out


class NowcoderProvider(SearchProvider):
    """Official Nowcoder (牛客网) public PC search JSON API — zero-CAPTCHA, high-signal Chinese interview/career/CS content."""

    name = "nowcoder"
    label = "牛客网"
    category = "career"
    weight = 1.24
    rate_per_sec = 2.0
    burst = 5.0
    timeout_s = 5.5
    uses_api_query = True

    def _search_impl(self, query: str, count: int, page: int = 1) -> list[dict[str, Any]]:
        payload = json.dumps({
            "type": "all",
            "query": query,
            "page": max(1, int(page or 1)),
            "tag": [],
            "order": "",
        }).encode("utf-8")
        raw = self._http_req(
            "https://gw-c.nowcoder.com/api/sparta/pc/search",
            data=payload,
            headers={
                "User-Agent": DESKTOP_UA,
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Origin": "https://www.nowcoder.com",
                "Referer": "https://www.nowcoder.com/",
            },
            max_bytes=220_000,
        )
        data = json.loads(raw)
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for rec in ((data.get("data") or {}).get("records")) or []:
            d = rec.get("data") or {}
            m = d.get("momentData") or d.get("contentData") or {}
            title = _clean_text(m.get("title") or "", 160)
            content = _clean_text(m.get("content") or "", 340)
            if not title and content:
                title = content[:48]
            if not title:
                continue
            uuid = str(m.get("uuid") or "").strip()
            cid = str(d.get("contentId") or m.get("id") or rec.get("entityDataId") or "").strip()
            if uuid:
                link = f"https://www.nowcoder.com/feed/main/detail/{uuid}"
            elif cid:
                link = f"https://www.nowcoder.com/discuss/{cid}"
            else:
                continue
            if link in seen:
                continue
            seen.add(link)
            item = _safe_result(title, link, content or title, self.name)
            if item:
                out.append(item)
            if len(out) >= count:
                break
        return out


class BaiduBaikeProvider(SearchProvider):
    """Baidu Baike Official Lemma Card API — instant authoritative Chinese encyclopedia lookup for clean entities."""

    name = "baike"
    label = "百度百科"
    category = "encyclopedia"
    weight = 0.98
    rate_per_sec = 2.0
    burst = 4.0
    timeout_s = 3.5
    uses_api_query = True

    _QUESTION_RE = re.compile(r"(怎么|如何|为什么|为啥|推荐|好玩|好吃|攻略|教程|解决|报错|连不上|不够|天气|电影|\?|？)", re.I)

    def _search_impl(self, query: str, count: int, page: int = 1) -> list[dict[str, Any]]:
        if page > 1:
            return []
        key = re.sub(r"\s+", "", (query or "").strip())
        # Only look up concise entity/concept queries (skip conversational/troubleshooting questions)
        if not (2 <= len(key) <= 16) or self._QUESTION_RE.search(key):
            return []
        url = "https://baike.baidu.com/api/openapi/BaikeLemmaCardApi?" + urllib.parse.urlencode(
            {"scope": 103, "format": "json", "appid": 379020, "bk_key": key, "bk_length": 400}
        )
        raw = self._http_get(url, headers={"User-Agent": DESKTOP_UA, "Accept": "application/json"}, max_bytes=60_000)
        data = json.loads(raw)
        if not isinstance(data, dict) or not data.get("title") or not data.get("url"):
            return []
        title = str(data.get("title") or "")
        desc = str(data.get("desc") or "")
        full_title = f"{title}（{desc}）_百度百科" if desc else f"{title}_百度百科"
        abst = str(data.get("abstract") or "")
        item = _safe_result(full_title, str(data["url"]), abst, self.name)
        return [item] if item else []


class BingRssProvider(SearchProvider):
    """Bing RSS search — strong for English/global tech queries; relevance-gated for Chinese queries."""

    name = "bing_rss"
    label = "Bing 检索"
    category = "general"
    weight = 0.72
    rate_per_sec = 3.0
    burst = 6.0
    timeout_s = 5.5

    def _search_impl(self, query: str, count: int, page: int = 1) -> list[dict[str, Any]]:
        first = (max(1, page) - 1) * 10 + 1
        url = "https://cn.bing.com/search?" + urllib.parse.urlencode({"q": query, "format": "rss", "adlt": "strict", "first": first})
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


class GithubRepoProvider(SearchProvider):
    name = "github_repo"
    label = "GitHub 开源仓库"
    category = "code"
    weight = 1.2
    rate_per_sec = 0.4
    burst = 3.0
    timeout_s = 5.5
    requires_global_net = True
    uses_api_query = True

    def _search_impl(self, query: str, count: int, page: int = 1) -> list[dict[str, Any]]:
        hdrs = {"Accept": "application/vnd.github+json"}
        gh_tok = os.environ.get("GITHUB_TOKEN", "").strip()
        if gh_tok:
            hdrs["Authorization"] = f"Bearer {gh_tok}"
        url = "https://api.github.com/search/repositories?" + urllib.parse.urlencode(
            {"q": query, "per_page": min(10, count), "page": max(1, page), "sort": "stars"}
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
    label = "GitHub Issues"
    category = "code"
    weight = 1.15
    rate_per_sec = 0.4
    burst = 3.0
    timeout_s = 5.5
    requires_global_net = True
    uses_api_query = True

    def _search_impl(self, query: str, count: int, page: int = 1) -> list[dict[str, Any]]:
        hdrs = {"Accept": "application/vnd.github+json"}
        gh_tok = os.environ.get("GITHUB_TOKEN", "").strip()
        if gh_tok:
            hdrs["Authorization"] = f"Bearer {gh_tok}"
        url = "https://api.github.com/search/issues?" + urllib.parse.urlencode({"q": query, "per_page": min(10, count), "page": max(1, page)})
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
    timeout_s = 6.0
    requires_global_net = True
    uses_api_query = True

    def _search_impl(self, query: str, count: int, page: int = 1) -> list[dict[str, Any]]:
        q_clean = re.sub(r"[，。？！、；：]+", " ", query).strip()
        start = (max(1, page) - 1) * min(8, count)
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
            {"search_query": f"all:{q_clean}", "start": start, "max_results": min(8, count)}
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
            authors = [_clean_text(a, 40) for a in re.findall(r"(?is)<author>\s*<name>(.*?)</name>", blk)[:4]]
            pub = (pm.group(1)[:10] if pm else "")
            link = im.group(1).strip()
            title_c = _clean_text(tm.group(1), 180)
            prefix = f"[arXiv {pub}" + (f" · {', '.join(authors[:3])}" if authors else "") + "] "
            from .academic import _make_academic_meta, extract_arxiv_id
            aid = extract_arxiv_id(link)
            meta = _make_academic_meta(
                title=title_c,
                url=link,
                kind="paper",
                authors=authors,
                year=pub[:4],
                venue="arXiv",
                arxiv_id=aid,
                pdf_url=(f"https://arxiv.org/pdf/{aid}.pdf" if aid else ""),
            )
            item = _safe_result(title_c, link, prefix + (sm.group(1) if sm else ""), self.name, published=pub, extra={"academic": meta})
            if item:
                out.append(item)
        return out


class OpenAlexProvider(SearchProvider):
    name = "openalex"
    label = "OpenAlex 学术"
    category = "academic"
    weight = 1.1
    rate_per_sec = 2.0
    burst = 4.0
    timeout_s = 5.5
    requires_global_net = True
    uses_api_query = True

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

    def _search_impl(self, query: str, count: int, page: int = 1) -> list[dict[str, Any]]:
        url = "https://api.openalex.org/works?" + urllib.parse.urlencode({"search": query, "per-page": min(8, count), "page": max(1, page)})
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
            from .academic import _make_academic_meta
            authors = [
                ((a.get("author") or {}).get("display_name") or "")
                for a in (w.get("authorships") or [])[:4]
                if isinstance(a, dict)
            ]
            venue = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
            pdf_url = ((w.get("best_oa_location") or {}).get("pdf_url") or (w.get("open_access") or {}).get("oa_url") or "")
            meta = _make_academic_meta(
                title=title,
                url=link,
                kind="paper",
                authors=authors,
                year=str(year),
                venue=venue,
                citations=int(cites) if isinstance(cites, int) else None,
                doi=str(w.get("doi") or ""),
                pdf_url=str(pdf_url or ""),
            )
            item = _safe_result(title, link, snip, self.name, published=str(year), extra={"academic": meta})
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
    timeout_s = 5.0
    uses_api_query = True

    def _search_impl(self, query: str, count: int, page: int = 1) -> list[dict[str, Any]]:
        offset = (max(1, page) - 1) * min(8, count)
        url = "https://registry.npmmirror.com/-/v1/search?" + urllib.parse.urlencode({"text": query, "size": min(8, count), "from": offset})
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
    name = "searxng"
    label = "SearXNG 聚合"
    category = "general"
    weight = 1.35
    rate_per_sec = 5.0
    burst = 10.0
    timeout_s = 6.0

    def enabled(self) -> bool:
        return bool(os.environ.get("SEARCH_SEARXNG_URL", "").strip())

    def _search_impl(self, query: str, count: int, page: int = 1) -> list[dict[str, Any]]:
        base = os.environ.get("SEARCH_SEARXNG_URL", "").strip().rstrip("/")
        url = f"{base}/search?" + urllib.parse.urlencode({"q": query, "format": "json", "safesearch": "2", "pageno": max(1, page)})
        data = json.loads(self._http_get(url, headers={"Accept": "application/json"}))
        out: list[dict[str, Any]] = []
        for r in (data.get("results") or [])[:count]:
            item = _safe_result(r.get("title", ""), r.get("url", ""), r.get("content", ""), self.name)
            if item:
                out.append(item)
        return out


class TavilyProvider(SearchProvider):
    name = "tavily"
    label = "Tavily AI 搜索"
    category = "general"
    weight = 1.4
    rate_per_sec = 2.0
    burst = 5.0
    timeout_s = 8.0

    def enabled(self) -> bool:
        return bool(os.environ.get("TAVILY_API_KEY", "").strip())

    def _search_impl(self, query: str, count: int, page: int = 1) -> list[dict[str, Any]]:
        if page > 1:
            return []
        key = os.environ.get("TAVILY_API_KEY", "").strip()
        payload = json.dumps({"api_key": key, "query": query, "max_results": min(8, count), "search_depth": "basic"}).encode()
        raw = self._http_req("https://api.tavily.com/search", data=payload, headers={"Content-Type": "application/json"})
        data = json.loads(raw)
        out: list[dict[str, Any]] = []
        for r in data.get("results") or []:
            item = _safe_result(r.get("title", ""), r.get("url", ""), r.get("content", ""), self.name)
            if item:
                out.append(item)
        return out


class WikipediaProvider(SearchProvider):
    name = "wikipedia"
    label = "Wikipedia 百科"
    category = "encyclopedia"
    weight = 1.05
    rate_per_sec = 3.0
    burst = 6.0
    timeout_s = 5.5
    requires_global_net = True
    global_optional = True
    uses_api_query = True

    def _search_impl(self, query: str, count: int, page: int = 1) -> list[dict[str, Any]]:
        has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in query)
        lang = "zh" if has_cjk else "en"
        offset = (max(1, page) - 1) * min(6, count)
        url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
            {"action": "query", "list": "search", "srsearch": query, "format": "json", "srlimit": min(6, count), "sroffset": offset}
        )
        data = json.loads(self._http_get(url, headers={"Accept": "application/json"}))
        out: list[dict[str, Any]] = []
        for r in (data.get("query") or {}).get("search") or []:
            title = r.get("title") or ""
            link = f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
            item = _safe_result(title, link, r.get("snippet") or "", self.name, published=(r.get("timestamp") or "")[:10])
            if item:
                out.append(item)
        return out


class HackerNewsProvider(SearchProvider):
    name = "hackernews"
    label = "Hacker News 社区"
    category = "code"
    weight = 1.0
    rate_per_sec = 3.0
    burst = 6.0
    timeout_s = 5.5
    requires_global_net = True
    global_optional = True
    uses_api_query = True

    def _search_impl(self, query: str, count: int, page: int = 1) -> list[dict[str, Any]]:
        url = "https://hn.algolia.com/api/v1/search?" + urllib.parse.urlencode({"query": query, "hitsPerPage": min(6, count), "page": max(0, page - 1)})
        data = json.loads(self._http_get(url, headers={"Accept": "application/json"}))
        out: list[dict[str, Any]] = []
        for h in data.get("hits") or []:
            title = h.get("title") or h.get("story_title") or ""
            link = h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID')}"
            pts = h.get("points") or 0
            cmts = h.get("num_comments") or 0
            snip = f"[HN {pts} pts · {cmts} 评论] {_clean_text(h.get('story_text') or h.get('comment_text') or title, 260)}"
            item = _safe_result(title, link, snip, self.name, published=(h.get("created_at") or "")[:10])
            if item:
                out.append(item)
        return out


class StackOverflowProvider(SearchProvider):
    name = "stackoverflow"
    label = "StackOverflow 问答"
    category = "code"
    weight = 1.15
    rate_per_sec = 2.0
    burst = 4.0
    timeout_s = 6.0
    requires_global_net = True
    global_optional = True
    uses_api_query = True

    def _search_impl(self, query: str, count: int, page: int = 1) -> list[dict[str, Any]]:
        url = "https://api.stackexchange.com/2.3/search/advanced?" + urllib.parse.urlencode(
            {"order": "desc", "sort": "relevance", "q": query, "site": "stackoverflow", "pagesize": min(6, count), "page": max(1, page)}
        )
        data = json.loads(self._http_get(url, headers={"Accept": "application/json"}))
        out: list[dict[str, Any]] = []
        for r in data.get("items") or []:
            tags = ", ".join((r.get("tags") or [])[:4])
            ans = r.get("answer_count") or 0
            sc = r.get("score") or 0
            snip = f"[Score {sc} · {ans} 回答" + (" · 已采纳" if r.get("is_answered") else "") + f"] Tags: {tags}"
            item = _safe_result(r.get("title") or "", r.get("link") or "", snip, self.name)
            if item:
                out.append(item)
        return out


class HuggingFaceProvider(SearchProvider):
    name = "huggingface"
    label = "HuggingFace 模型库"
    category = "model_hub"
    weight = 1.15
    rate_per_sec = 2.0
    burst = 4.0
    timeout_s = 6.0
    requires_global_net = True
    global_optional = True
    uses_api_query = True

    def _search_impl(self, query: str, count: int, page: int = 1) -> list[dict[str, Any]]:
        if page > 1:
            return []
        url = "https://huggingface.co/api/models?" + urllib.parse.urlencode({"search": query, "limit": min(6, count), "sort": "downloads", "direction": -1})
        data = json.loads(self._http_get(url, headers={"Accept": "application/json"}))
        out: list[dict[str, Any]] = []
        for m in data if isinstance(data, list) else []:
            mid = m.get("id") or m.get("modelId") or ""
            if not mid:
                continue
            dl = m.get("downloads") or 0
            likes = m.get("likes") or 0
            pipe = m.get("pipeline_tag") or ""
            snip = f"↓ {dl:,} 下载 · ♥ {likes}" + (f" · {pipe}" if pipe else "")
            item = _safe_result(mid, f"https://huggingface.co/{mid}", snip, self.name)
            if item:
                out.append(item)
        return out


def build_default_providers() -> dict[str, SearchProvider]:
    from .academic import build_academic_providers

    provs: list[SearchProvider] = [
        So360Provider(),
        JuejinProvider(),
        NowcoderProvider(),
        BaiduBaikeProvider(),
        BingRssProvider(),
        GithubRepoProvider(),
        GithubIssueProvider(),
        ArxivProvider(),
        OpenAlexProvider(),
        *build_academic_providers(),
        NpmMirrorProvider(),
        WikipediaProvider(),
        HackerNewsProvider(),
        StackOverflowProvider(),
        HuggingFaceProvider(),
        SearxngProvider(),
        TavilyProvider(),
    ]
    return {p.name: p for p in provs}
