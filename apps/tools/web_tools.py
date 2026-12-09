"""Apps 层独立联网搜索工具（从 rag_proxy.py 剥离）。"""
from __future__ import annotations

import html
import re
import urllib.parse
import urllib.request


def bing_rss_search(q: str, n: int = 5) -> dict:
    """联网搜索：Bing RSS 出口（cn.bing.com 可达）。"""
    q = (q or "").strip()
    if not q:
        return {"query": "", "results": [], "error": "empty query"}
    url = "https://cn.bing.com/search?" + urllib.parse.urlencode({"q": q, "format": "rss"})
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; strata-hub)"})
    with urllib.request.urlopen(req, timeout=12) as r:
        xml = r.read().decode("utf-8", "replace")

    def clean(s: str) -> str:
        s = re.sub(r"<!\[CDATA\[(.*?)\]\]>", r"\1", s, flags=re.S)
        s = re.sub(r"<[^>]+>", "", s)
        return html.unescape(s).strip()

    out = []
    for it in re.findall(r"<item>(.*?)</item>", xml, re.S)[:n]:
        def g(tag: str) -> str:
            m = re.search(rf"<{tag}>(.*?)</{tag}>", it, re.S)
            return clean(m.group(1)) if m else ""
        out.append({"title": g("title"), "url": g("link"), "snippet": g("description")[:400]})
    return {"query": q, "results": [x for x in out if x["title"] or x["url"]]}
