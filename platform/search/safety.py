"""Security, SSRF, XSS stripping, secret redaction, URL canonicalization, and compliance guards for platform/search."""
from __future__ import annotations

import gzip
import html
import ipaddress
import re
import socket
import urllib.parse
import urllib.request
import zlib
from typing import Any

USER_AGENT = "Mozilla/5.0 (compatible; SysuMirror-Search/1.0; +https://ai.ssemarket.cn/search)"
MAX_RAW_BYTES = 1_500_000
MAX_REDIRECTS = 4

ALLOWED_TEXT_MIME_RE = re.compile(
    r"^(text/(html|plain|markdown|xml|csv)|application/(json|xml|xhtml\+xml|rss\+xml|atom\+xml))",
    re.I,
)

FORBIDDEN_HOST_SUFFIXES = (
    ".local",
    ".localhost",
    ".internal",
    ".lan",
    ".home",
    ".corp",
    ".arpa",
    ".svc",
    ".cluster.local",
)

# Campus-network & public compliance guardrail
UNSAFE_QUERY_RE = re.compile(
    r"(色情|涩情|情色|黄文|小黄文|肉文|成人小说|成人影视|成人视频|成人网站|毛片|片源|av女优|约炮|嫖娼|裸聊|"
    r"porn|hentai|erotic|nsfw|\bxxx\b|xvideos|pornhub|onlyfans|nude|sex\s*story|"
    r"博彩|赌博|六合彩|时时彩|线上赌场|外挂破解|木马病毒|ddos攻击|sql注入教程)",
    re.I,
)

UNSAFE_HOST_RE = re.compile(
    r"(porn|xvideos|xnxx|xhamster|redtube|youporn|hentai|nhentai|rule34|onlyfans|chaturbate|"
    r"91porn|sis001|caoliu|t66y|sex\.com|erotic)",
    re.I,
)

# Public search pool secret / internal-leakage detector (never index or serve credentials/internal notes)
SENSITIVE_CONTENT_RE = re.compile(
    r"(?:"
    r"\bsk-[a-zA-Z0-9_-]{12,}\b|"
    r"\bghp_[a-zA-Z0-9]{20,}\b|"
    r"\bglpat-[a-zA-Z0-9_-]{16,}\b|"
    r"\bxox[baprs]-[a-zA-Z0-9-]{12,}\b|"
    r"\bAIza[0-9A-Za-z_-]{25,}\b|"
    r"Authorization\s*:\s*Bearer\s+(?!<|YOUR_|xxx|\$\{)[a-zA-Z0-9._-]{8,}|"
    r"-----BEGIN\s+(?:RSA\s+|EC\s+|OPENSSH\s+)?PRIVATE\s+KEY-----|"
    r"/home/cloud/|"
    r"\bdoc://|"
    r"\bssemarket\.cn/v1/chat/completions"
    r")",
    re.I,
)

INTERNAL_HOST_BLOCKSET = frozenset({
    "localhost",
    "127.0.0.1",
    "0.0.0.0",
    "local",
    "local-docs",
    "notes",
    "book",
    "plans",
    "deployment",
    "references",
    "metadata.google.internal",
})

TRACKING_QUERY_KEYS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "utm_id",
    "spm", "from", "fbclid", "gclid", "msclkid", "ref", "ref_src", "share_source",
}


def contains_sensitive_secret(text: str) -> bool:
    """Return True if text appears to contain API keys, Bearer tokens, private keys, or internal host paths."""
    if not text:
        return False
    return bool(SENSITIVE_CONTENT_RE.search(text))


def is_public_web_url(url: str) -> bool:
    """Fast lexical check that a URL is an external public http(s) URL (no doc://, file://, or internal hosts)."""
    try:
        u = urllib.parse.urlsplit(str(url or "").strip())
        if u.scheme not in ("http", "https") or not u.hostname:
            return False
        host = u.hostname.lower().rstrip(".")
        if not host or "." not in host or host in INTERNAL_HOST_BLOCKSET:
            return False
        if any(host.endswith(suf) for suf in FORBIDDEN_HOST_SUFFIXES):
            return False
        if UNSAFE_HOST_RE.search(host):
            return False
        try:
            ipaddress.ip_address(host.strip("[]"))
            if is_private_ip(host):
                return False
        except ValueError:
            pass
        return True
    except Exception:
        return False


def assert_safe_query(query: str) -> str:
    q = (query or "").strip()
    if not q:
        raise ValueError("搜索关键词不能为空")
    if UNSAFE_QUERY_RE.search(q):
        raise ValueError("该搜索内容不符合平台安全与合规规范，已被拦截")
    return q[:240]


def is_private_ip(raw_ip: str) -> bool:
    """Return True if IPv4/IPv6/IPv4-mapped-IPv6 address is non-public (fail-closed)."""
    s = (raw_ip or "").strip().strip("[]").split("%")[0]
    try:
        ip = ipaddress.ip_address(s)
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
        return True
    if isinstance(ip, ipaddress.IPv4Address):
        if ip in ipaddress.ip_network("100.64.0.0/10"):
            return True
    return False


def assert_safe_public_url(raw_url: str) -> str:
    """Strict SSRF + compliance URL validator (scheme, credentials, hostname, port, DNS A/AAAA)."""
    u_str = (raw_url or "").strip()
    u = urllib.parse.urlsplit(u_str)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError("仅允许访问 http:// 或 https:// 公网网页地址")
    if u.username or u.password:
        raise ValueError("拒绝访问包含凭据信息的 URL")
    host = u.hostname.lower().rstrip(".")
    if not host or host in INTERNAL_HOST_BLOCKSET:
        raise ValueError("拒绝访问本地或内网地址")
    if any(host.endswith(suf) for suf in FORBIDDEN_HOST_SUFFIXES):
        raise ValueError("拒绝访问内部集群或本地域名")
    if UNSAFE_HOST_RE.search(host) or UNSAFE_QUERY_RE.search((u.path or "") + "?" + (u.query or "")):
        raise ValueError("目标网址不符合平台内容合规规范，已被安全策略拦截")
    if u.port is not None and u.port not in (80, 443):
        raise ValueError("仅允许访问标准网页端口 (80/443)")

    try:
        ipaddress.ip_address(host.strip("[]"))
        if is_private_ip(host):
            raise ValueError("拒绝访问内网/回环 IP 地址")
        return u_str
    except ValueError as e:
        if "拒绝访问" in str(e):
            raise

    try:
        infos = socket.getaddrinfo(host, None)
    except Exception as e:
        raise ValueError(f"域名解析失败: {e}") from e
    if not infos:
        raise ValueError("域名未解析到有效公网地址")
    for info in infos:
        addr = info[4][0]
        if is_private_ip(addr):
            raise ValueError("拒绝访问解析到内网/回环地址的域名")
    return u_str


def canonicalize_url(raw_url: str) -> str:
    """Normalize URL for cache/dedup keys (drop fragments, tracking query params, trailing slash noise)."""
    try:
        u = urllib.parse.urlsplit((raw_url or "").strip())
        if u.scheme not in ("http", "https") or not u.hostname:
            return (raw_url or "").strip()
        scheme = u.scheme.lower()
        host = u.hostname.lower()
        port = f":{u.port}" if u.port and ((scheme == "http" and u.port != 80) or (scheme == "https" and u.port != 443)) else ""
        path = re.sub(r"/{2,}", "/", u.path or "/")
        if len(path) > 1 and path.endswith("/"):
            path = path[:-1]
        q_pairs = [
            (k, v)
            for k, v in urllib.parse.parse_qsl(u.query, keep_blank_values=False)
            if k.lower() not in TRACKING_QUERY_KEYS and not k.lower().startswith("utm_")
        ]
        q_pairs.sort()
        query = urllib.parse.urlencode(q_pairs)
        return urllib.parse.urlunsplit((scheme, host + port, path, query, ""))
    except Exception:
        return (raw_url or "").strip()


_ANTIBOT_RE = re.compile(
    r"(?:"
    r"just a moment\.{0,3}|checking your browser|verify you are human|attention required!\s*\|\s*cloudflare|"
    r"enable javascript and cookies|cf-browser-verification|ddos protection by cloudflare|"
    r"proof[- ]of[- ]work|sec\.douban\.com|禁止访问|访问过于频繁|请求异常|您的访问受到限制|"
    r"安全验证|人机验证|行为验证|滑动验证|请完成验证|验证码|安全检测|反爬虫|检测到异常请求|"
    r"access denied|403 forbidden|401 unauthorized|bot verification|are you a robot|"
    r"please complete the security check|please verify you are a human"
    r")",
    re.I,
)

_LOGIN_WALL_RE = re.compile(
    r"(?:"
    r"请先登录|登录后查看|扫码登录|立即登录|微信扫一扫|打开.{0,8}app.{0,8}查看|"
    r"sign in to continue|log in to view|subscribe to read"
    r")",
    re.I,
)

_JS_SHELL_RE = re.compile(
    r"(?:"
    r"you need to enable javascript|please enable javascript|javascript is required|"
    r"请开启\s*javascript|浏览器不支持\s*javascript|当前浏览器不支持"
    r")",
    re.I,
)


_UNREADABLE_URL_RE = re.compile(
    r"(?:^https?://(?:sec\.douban\.com|wappass\.baidu\.com|passport\.|login\.|auth\.|verify\.)|"
    r"/(?:captcha|antispider|challenge|verify|security[-_]?check|waf[-_]?verify|login|signin)\b)",
    re.I,
)


def detect_unreadable_page(title: str, text: str, final_url: str = "") -> tuple[bool, str]:
    """Fast (<1ms) heuristic check whether fetched page is an anti-bot challenge, login wall, or empty JS shell.

    Returns (is_unreadable, friendly_reason). Prevents wasting LLM tokens summarizing WAF/CAPTCHA pages.
    """
    t_title = (title or "").strip()
    t_body = re.sub(r"\s+", " ", (text or "")).strip()
    f_url = (final_url or "").strip()
    combined = f"{t_title} {t_body[:1500]}"
    body_len = len(t_body)

    # 0. Redirected to a known security/challenge/login-wall URL (e.g. sec.douban.com, wappass.baidu.com)
    if f_url and _UNREADABLE_URL_RE.search(f_url):
        if any(k in f_url.lower() for k in ("login", "signin", "passport", "auth.")):
            return True, "该页面跳转至登录页，需要登录后才能查看完整内容。"
        return True, "该站点开启了安全验证拦截，暂无法直接读取页面正文。"

    if body_len < 60:
        if _ANTIBOT_RE.search(combined) or "载入中" in t_body or "loading" in t_body.lower():
            return True, "该站点开启了访问安全验证，暂无法直接抓取正文内容。"
        if _LOGIN_WALL_RE.search(combined):
            return True, "该页面需要登录或客户端授权后才能查看完整内容。"
        return True, "该页面可提取的正文极少（可能为纯前端动态渲染），建议直接访问原网页查看。"

    # Strong anti-bot / WAF / PoW challenge signatures
    if _ANTIBOT_RE.search(t_title):
        return True, "该站点返回了安全验证/访问限制页，暂无法直接读取正文。"
    if body_len < 1600 and _ANTIBOT_RE.search(t_body):
        return True, "该站点开启了安全验证或访问频率限制，暂无法直接抓取正文。"
    if body_len < 3000 and re.search(r"(sha-?512|sha-?256)", t_body, re.I) and re.search(r"(nonce|challenge|difficulty|redirect|跳转|验证)", t_body, re.I):
        return True, "该站点触发了浏览器验证挑战，暂无法直接读取页面正文。"

    # JS-required empty SPA shell
    if body_len < 500 and _JS_SHELL_RE.search(combined):
        return True, "该页面依赖浏览器脚本动态加载正文，静态抓取无法获取有效内容。"

    # Login / App-only wall
    if body_len < 550 and _LOGIN_WALL_RE.search(combined):
        return True, "该页面需要登录后才能浏览完整内容，建议直接打开原网页。"

    # Garbled / mostly non-printable replacement characters
    if body_len >= 40 and (t_body.count("\ufffd") / body_len) > 0.12:
        return True, "该页面编码格式异常，暂无法提取清晰文本内容。"

    return False, ""


def extract_safe_plain_text(raw_body: str, content_type: str = "text/html", max_chars: int = 8000) -> dict[str, Any]:
    """Strip all scripts, styles, iframes, SVGs, comments, and HTML tags; return pure safe plain text."""
    cap = max(500, min(16000, int(max_chars or 8000)))
    raw = str(raw_body or "")
    # Even if upstream sends text/plain (like sec.douban.com), ALWAYS strip HTML/scripts when body looks like HTML!
    looks_html = bool(re.match(r"^\s*(?:<!doctype\s+html|<html\b|<head\b|<body\b|<div\b|<script\b)", raw[:200], re.I))
    is_plain = (not looks_html) and bool(re.match(r"^(text/(plain|markdown|csv)|application/json)", content_type or "", re.I))

    title = ""
    if is_plain:
        text = raw
    else:
        mt = re.search(r"(?is)<title[^>]*>(.*?)</title>", raw)
        if mt:
            title = html.unescape(re.sub(r"<[^>]+>", " ", mt.group(1)))
            title = re.sub(r"[\x00-\x1f\x7f]+", " ", title)
            title = re.sub(r"\s+", " ", title).strip()[:200]

        cleaned = re.sub(r"<!--[\s\S]*?-->", " ", raw)
        cleaned = re.sub(
            r"(?is)<\s*(script|style|noscript|template|iframe|frame|frameset|object|embed|svg|math|canvas|head|audio|video|form|nav|footer)[^>]*>[\s\S]*?<\s*/\s*\1\s*>",
            " ",
            cleaned,
        )
        cleaned = re.sub(r"(?is)<\s*/?\s*(script|style|iframe|object|embed|svg|link|meta|base)[^>]*>", " ", cleaned)
        cleaned = re.sub(r"(?is)<\s*/?\s*(p|div|br|li|tr|h[1-6]|section|article|blockquote|pre)[^>]*>", "\n", cleaned)
        cleaned = re.sub(r"(?s)<[^>]+>", " ", cleaned)
        text = html.unescape(cleaned)

    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\ufeff]", "", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    return {
        "title": title,
        "chars": len(text),
        "truncated": len(text) > cap,
        "text": text[:cap],
    }


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def safe_http_fetch_text(raw_url: str, *, max_chars: int = 8000, timeout: float = 15.0) -> dict[str, Any]:
    """SSRF-validated, manual-redirect, zero-JS bounded HTTP fetch -> pure plain text."""
    current = assert_safe_public_url(raw_url)
    resp = None
    for hop in range(MAX_REDIRECTS + 1):
        req = urllib.request.Request(
            current,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "text/html, text/plain, text/markdown, application/json;q=0.8",
                "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            },
        )
        try:
            resp = _NO_REDIRECT_OPENER.open(req, timeout=timeout)
            break
        except urllib.error.HTTPError as he:
            if 300 <= he.code < 400:
                loc = he.headers.get("Location")
                he.close()
                if not loc:
                    raise ValueError(f"HTTP {he.code} 重定向缺少 Location")
                if hop == MAX_REDIRECTS:
                    raise ValueError("网页重定向次数过多")
                next_url = urllib.parse.urljoin(current, loc)
                current = assert_safe_public_url(next_url)
                continue
            he.close()
            raise ValueError(f"目标网页返回 HTTP {he.code}") from he

    if resp is None:
        raise ValueError("网页抓取失败")

    try:
        ctype_raw = resp.headers.get("Content-Type", "text/plain")
        cenc = (resp.headers.get("Content-Encoding") or "").strip().lower()
        ctype = ctype_raw.split(";")[0].strip().lower()
        if not ALLOWED_TEXT_MIME_RE.match(ctype):
            raise ValueError(f"为安全起见，仅支持抓取纯文本/网页内容（拒绝类型: {ctype or 'unknown'}）")
        raw_bytes = resp.read(MAX_RAW_BYTES)
    finally:
        try:
            resp.close()
        except Exception:
            pass

    # Decompress gzip / deflate responses (some sites like Bilibili send gzip even without Accept-Encoding)
    if cenc == "gzip" or raw_bytes[:2] == b"\x1f\x8b":
        try:
            raw_bytes = gzip.decompress(raw_bytes)[:MAX_RAW_BYTES]
        except Exception:
            pass
    elif cenc == "deflate":
        try:
            raw_bytes = zlib.decompress(raw_bytes)[:MAX_RAW_BYTES]
        except Exception:
            try:
                raw_bytes = zlib.decompress(raw_bytes, -zlib.MAX_WBITS)[:MAX_RAW_BYTES]
            except Exception:
                pass

    enc = "utf-8"
    mc = re.search(r"charset=([\w-]+)", ctype_raw, re.I)
    if mc:
        enc = mc.group(1)
    else:
        # Sniff HTML <meta charset=...> for GBK/GB18030 Chinese pages
        mm = re.search(rb'charset=["\']?\s*([a-zA-Z0-9_-]+)', raw_bytes[:2048], re.I)
        if mm:
            enc = mm.group(1).decode("ascii", "ignore") or "utf-8"
    try:
        decoded = raw_bytes.decode(enc, "replace")
    except LookupError:
        decoded = raw_bytes.decode("utf-8", "replace")

    extracted = extract_safe_plain_text(decoded, ctype, max_chars=max_chars)
    return {
        "url": raw_url,
        "final_url": current,
        "canonical_url": canonicalize_url(current),
        "content_type": ctype,
        "title": extracted["title"],
        "chars": extracted["chars"],
        "truncated": extracted["truncated"],
        "text": extracted["text"],
    }
