"""Apps-Tools 联网工具与远程 MCP 适配（SSRF 守卫、网页正文抽取、搜图、抓图、MCP 代理）。"""
from __future__ import annotations

import base64
import html
import ipaddress
import re
import socket
import urllib.parse
import urllib.request
from typing import Any, Callable


MCP_TOOL_TIMEOUT = 30.0


def safe_url(url: str) -> str:
    """fetch_url 的 SSRF 闸门：只许 http/https，且解析出来的地址不能是内网/回环。"""
    u = urllib.parse.urlparse(url or "")
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError("只支持 http/https URL")
    try:
        infos = socket.getaddrinfo(u.hostname, None)
    except Exception as e:
        raise ValueError(f"域名解析失败: {e}")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise ValueError("拒绝访问内网地址")
    return url


def _try_platform_search():
    try:
        import sys as _sys
        from pathlib import Path as _Path
        _plat = str(_Path(__file__).resolve().parents[2] / "platform")
        if _plat not in _sys.path:
            _sys.path.insert(0, _plat)
        from search.engine import get_search_engine
        return get_search_engine()
    except Exception:
        return None


def bing_rss_search(q: str, n: int = 5, timeout: float = 15.0) -> dict[str, Any]:
    q = (q or "").strip()
    if not q:
        raise ValueError("empty query")
    eng = _try_platform_search()
    if eng is not None:
        try:
            res = eng.search(q, count=n, mode="hybrid")
            return {
                "query": q,
                "intent": res.get("intent"),
                "cache_hit": res.get("cache_hit"),
                "providers_used": res.get("providers_used"),
                "results": [
                    {"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("snippet", "")}
                    for r in (res.get("results") or [])[:n]
                ],
            }
        except ValueError:
            raise
        except Exception:
            pass
    url = "https://cn.bing.com/search?" + urllib.parse.urlencode({"q": q, "format": "rss"})
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; strata-hub)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        xml = r.read().decode("utf-8", "replace")
    items = []
    for m in re.finditer(r"<item>(.*?)</item>", xml, re.S):
        blk = m.group(1)
        def tag(name: str) -> str:
            mm = re.search(rf"<{name}>(.*?)</{name}>", blk, re.S)
            return html.unescape(re.sub(r"<[^>]+>", "", mm.group(1)).strip()) if mm else ""
        items.append({"title": tag("title"), "url": tag("link"), "snippet": tag("description")})
        if len(items) >= n:
            break
    return {"query": q, "results": items}


def tool_fetch(url: str, max_chars: int = 8000) -> dict[str, Any]:
    safe_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; strata-hub)"})
    with urllib.request.urlopen(req, timeout=20) as r:
        raw = r.read(2_000_000)
        ctype = r.headers.get("Content-Type", "")
    enc = "utf-8"
    m = re.search(r"charset=([\w-]+)", ctype, re.I)
    if m:
        enc = m.group(1)
    text = raw.decode(enc, "replace")
    title = ""
    mt = re.search(r"(?is)<title[^>]*>(.*?)</title>", text)
    if mt:
        title = html.unescape(re.sub(r"\s+", " ", mt.group(1))).strip()[:200]
    body = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", text)
    body = re.sub(r"(?s)<[^>]+>", " ", body)
    body = html.unescape(re.sub(r"\s+", " ", body)).strip()
    return {
        "url": url, "title": title, "chars": len(body),
        "truncated": len(body) > max_chars, "text": body[:max_chars],
    }


def tool_image_search(q: str, n: int = 6) -> dict[str, Any]:
    q = (q or "").strip()
    if not q:
        raise ValueError("empty query")
    url = "https://cn.bing.com/images/search?" + urllib.parse.urlencode({"q": q, "form": "HDRSC2", "first": 1})
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    with urllib.request.urlopen(req, timeout=15) as r:
        raw = r.read().decode("utf-8", "replace")
    urls = []
    for m in re.finditer(r'murl(?:&quot;|")\s*:\s*(?:&quot;|")([^"&]+)', raw):
        u = html.unescape(m.group(1))
        if u.startswith("http") and u not in urls:
            urls.append(u)
        if len(urls) >= n:
            break
    return {"query": q, "results": [{"image": u} for u in urls]}


def tool_fetch_image(url: str, max_bytes: int = 8 * 1024 * 1024) -> dict[str, Any]:
    safe_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; strata-hub)"})
    with urllib.request.urlopen(req, timeout=25) as r:
        raw = r.read(max_bytes)
        ctype = (r.headers.get("Content-Type") or "image/png").split(";")[0].strip()
    if not ctype.startswith("image/"):
        raise ValueError(f"不是图片（Content-Type: {ctype}）")
    return {
        "url": url, "mime": ctype, "bytes": len(raw),
        "data": f"data:{ctype};base64," + base64.b64encode(raw).decode(),
    }


def tool_mcp_list(ws_mcp_fn: Callable[[str], list[dict[str, Any]]], mcp_mod: Any, uid: str) -> dict[str, Any]:
    servers, tools = [], []
    for c in ws_mcp_fn(uid):
        try:
            tl = mcp_mod.list_tools(c["url"], c.get("headers"))
            servers.append({
                "name": c.get("name"), "ok": True,
                "tools": [{"name": t.get("name"), "description": (t.get("description") or "")[:160]} for t in tl],
            })
            for t in tl:
                tools.append({
                    "server": c.get("name"), "name": t.get("name"),
                    "description": (t.get("description") or "")[:300],
                    "input_schema": t.get("inputSchema") or {"type": "object", "properties": {}},
                })
        except Exception as e:  # noqa: BLE001
            servers.append({"name": c.get("name"), "ok": False, "error": repr(e)[:200], "tools": []})
    return {"servers": servers, "tools": tools}


def tool_mcp_call(
    ws_mcp_fn: Callable[[str], list[dict[str, Any]]],
    mcp_mod: Any,
    uid: str,
    server: str,
    name: str,
    args: dict[str, Any],
    timeout: float = MCP_TOOL_TIMEOUT,
) -> dict[str, Any]:
    for c in ws_mcp_fn(uid):
        if c.get("name") == server:
            return mcp_mod.call_tool(c["url"], name, args or {}, c.get("headers"), timeout)
    raise ValueError(f"没有这个 MCP server: {server}")
