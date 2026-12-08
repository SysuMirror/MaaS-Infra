#!/usr/bin/env python3
"""给 rag_proxy.py 插入：每用户独立工作空间、skill、MCP 配置、fetch_url / 搜图 工具。"""

BLOCK = r'''
# ============================ 每用户工作空间（SSE 2026-11-02） ============================
#
# 每个登录用户（或每把 API token）一个独立目录，互不可见：
#   <root>/<uid>/skills/*.md      用户上传的 skill（会进 agent 的系统提示）
#   <root>/<uid>/mcp.json         用户自己的 MCP server 配置
#   <root>/<uid>/images/*.png     生成过的图片（留在工作空间里，刷新还在）
#
# 隔离口径：目录名来自 OAuth 的 sub 或 API token 的 sha256 前 16 位；所有路径都先过
# _ws_safe()，文件名不允许出现分隔符或 ".."，保证逃不出自己的目录。
WS_LOCK = threading.Lock()
_SKILL_MAX = 64 * 1024
_MCP_TOOL_TIMEOUT = 30.0


def _ws_root() -> Path:
    return Path(CFG.get("workspace_root") or "/home/cloud/workspaces")


def _ws_safe(name: str) -> str:
    name = str(name or "").strip()
    if not name or "/" in name or "\\" in name or name.startswith("."):
        raise ValueError("非法文件名")
    return name


def ws_dir(uid: str) -> Path:
    d = _ws_root() / uid
    (d / "skills").mkdir(parents=True, exist_ok=True)
    (d / "images").mkdir(parents=True, exist_ok=True)
    return d


def ws_skills(uid: str) -> list:
    d = ws_dir(uid) / "skills"
    out = []
    for f in sorted(d.glob("*.md")):
        try:
            head = f.read_text(encoding="utf-8", errors="replace")[:400]
        except Exception:
            head = ""
        title = head.splitlines()[0].lstrip("# ").strip() if head else f.stem
        out.append({"name": f.stem, "file": f.name, "title": title[:80],
                    "size": f.stat().st_size, "updated": f.stat().st_mtime})
    return out


def ws_mcp(uid: str) -> list:
    p = ws_dir(uid) / "mcp.json"
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def ws_write_mcp(uid: str, servers: list) -> None:
    p = ws_dir(uid) / "mcp.json"
    p.write_text(json.dumps(servers, ensure_ascii=False, indent=1), encoding="utf-8")


def ws_images(uid: str) -> list:
    d = ws_dir(uid) / "images"
    out = []
    for f in sorted(d.glob("*.png"), key=lambda x: x.stat().st_mtime, reverse=True)[:60]:
        out.append({"name": f.name, "size": f.stat().st_size, "updated": f.stat().st_mtime})
    return out


def ws_meta(uid: str) -> dict:
    d = ws_dir(uid)
    return {"user": uid, "root": str(d), "skills": ws_skills(uid), "mcp": [
        {"name": s.get("name"), "url": s.get("url")} for s in ws_mcp(uid)],
        "images": ws_images(uid)}


def _safe_url(url: str) -> str:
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


def tool_fetch(url: str, max_chars: int = 8000) -> dict:
    """抓一个网页并抽正文（去脚本/样式/标签）。拿不到就如实报错，不编内容。"""
    _safe_url(url)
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
    return {"url": url, "title": title, "chars": len(body), "truncated": len(body) > max_chars,
            "text": body[:max_chars]}


def tool_image_search(q: str, n: int = 6) -> dict:
    """搜图：Bing 图片搜索的 HTML 里带 murl（原图直链）。返回直链，交给生图当参考图。"""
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


def tool_mcp_list(uid: str) -> dict:
    """把用户配置的 MCP server 逐个列工具。失败的服务标 ok=false，不拖垮其它服务。"""
    servers, tools = [], []
    for c in ws_mcp(uid):
        try:
            tl = mcp_client.list_tools(c["url"], c.get("headers"))
            servers.append({"name": c.get("name"), "ok": True,
                            "tools": [{"name": t.get("name"), "description": (t.get("description") or "")[:160]}
                                      for t in tl]})
            for t in tl:
                tools.append({"server": c.get("name"), "name": t.get("name"),
                              "description": (t.get("description") or "")[:300],
                              "input_schema": t.get("inputSchema") or {"type": "object", "properties": {}}})
        except Exception as e:  # noqa: BLE001
            servers.append({"name": c.get("name"), "ok": False, "error": repr(e)[:200], "tools": []})
    return {"servers": servers, "tools": tools}


def tool_mcp_call(uid: str, server: str, name: str, args: dict) -> dict:
    for c in ws_mcp(uid):
        if c.get("name") == server:
            return mcp_client.call_tool(c["url"], name, args or {}, c.get("headers"), _MCP_TOOL_TIMEOUT)
    raise ValueError(f"没有这个 MCP server: {server}")


# ======================== 工作空间结束 ========================
'''

METHODS = r'''
    # ---- 工作空间 / 工具（都要登录会话或 API token；按用户隔离目录）
    def _ws_uid(self) -> str:
        claims = self._session()
        if claims is not None:
            sub = re.sub(r"[^A-Za-z0-9_.-]", "_", str(claims.get("sub") or "anon"))[:48]
            return "u-" + sub
        raw = (self.headers.get("X-Api-Key") or self.headers.get("Authorization") or "").strip()
        if raw.lower().startswith("bearer "):
            raw = raw[7:].strip()
        return "k-" + hashlib.sha256(raw.encode()).hexdigest()[:16] if raw else "anon"

    def _hub_body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        try:
            d = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}

    def _hub_route(self, method: str):
        if not self._require_user():
            return
        uid = self._ws_uid()
        path = self.path.split("?")[0]
        q = self._query()
        try:
            if method == "GET":
                if path == "/workspace":
                    self._send_json(200, ws_meta(uid))
                    return
                if path == "/tool/status":
                    self._tool_get(path)
                    return
                if path == "/workspace/skill":
                    f = ws_dir(uid) / "skills" / _ws_safe(q.get("name") or "")
                    if not f.exists():
                        self._send_json(404, {"error": {"message": "没有这个 skill"}})
                        return
                    self._send_json(200, {"name": f.stem, "content": f.read_text(encoding="utf-8", errors="replace")})
                    return
                if path == "/workspace/image":
                    f = ws_dir(uid) / "images" / _ws_safe(q.get("name") or "")
                    if not f.exists():
                        self._send_json(404, {"error": {"message": "没有这张图"}})
                        return
                    payload = f.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("Cache-Control", "private, max-age=86400")
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self._send_json(404, {"error": {"message": "未知的工作空间端点"}})
                return

            body = self._hub_body()

            if method == "POST":
                if path == "/tool/status":
                    self._tool_get(path)
                    return
                if path == "/workspace/skill":
                    name = _ws_safe(body.get("name") or "")
                    content = str(body.get("content") or "")
                    if len(content) > _SKILL_MAX:
                        self._send_json(413, {"error": {"message": f"skill 超过 {_SKILL_MAX} 字节"}})
                        return
                    if name.endswith(".md"):
                        name = name[:-3]
                    f = ws_dir(uid) / "skills" / (name + ".md")
                    with WS_LOCK:
                        f.write_text(content, encoding="utf-8")
                    self._send_json(200, {"ok": True, "name": name})
                    return
                if path == "/workspace/mcp":
                    name = _ws_safe(body.get("name") or "")
                    url = str(body.get("url") or "").strip()
                    if not url.startswith(("http://", "https://")):
                        self._send_json(400, {"error": {"message": "MCP 只支持 http/https 的远程地址"}})
                        return
                    with WS_LOCK:
                        servers = [s for s in ws_mcp(uid) if s.get("name") != name]
                        servers.append({"name": name, "url": url,
                                        "headers": body.get("headers") or {}})
                        ws_write_mcp(uid, servers)
                    self._send_json(200, {"ok": True})
                    return
                if path == "/workspace/image":
                    data = str(body.get("data") or "")
                    if "," in data and data.startswith("data:"):
                        data = data.split(",", 1)[1]
                    import base64
                    payload = base64.b64decode(data[:16 * 1024 * 1024])
                    name = f"{int(time.time())}-{uuid.uuid4().hex[:6]}.png"
                    (ws_dir(uid) / "images" / name).write_bytes(payload)
                    self._send_json(200, {"ok": True, "name": name, "url": f"/workspace/image?name={name}"})
                    return
                if path == "/tool/search":
                    self._send_json(200, tool_search(str(body.get("q") or ""), int(body.get("n") or 5)))
                    return
                if path == "/tool/fetch":
                    self._send_json(200, tool_fetch(str(body.get("url") or ""), int(body.get("max_chars") or 8000)))
                    return
                if path == "/tool/image_search":
                    self._send_json(200, tool_image_search(str(body.get("q") or ""), int(body.get("n") or 6)))
                    return
                if path == "/tool/mcp/list":
                    self._send_json(200, tool_mcp_list(uid))
                    return
                if path == "/tool/mcp/call":
                    res = tool_mcp_call(uid, str(body.get("server") or ""), str(body.get("tool") or ""),
                                        body.get("args") or {})
                    self._send_json(200, res)
                    return

            if method == "DELETE":
                if path == "/tool/status":
                    self._tool_get(path)
                    return
                if path == "/workspace/skill":
                    f = ws_dir(uid) / "skills" / (_ws_safe(q.get("name") or "") + ".md")
                    if f.exists():
                        f.unlink()
                    self._send_json(200, {"ok": True})
                    return
                if path == "/workspace/mcp":
                    name = _ws_safe(q.get("name") or "")
                    with WS_LOCK:
                        ws_write_mcp(uid, [s for s in ws_mcp(uid) if s.get("name") != name])
                    self._send_json(200, {"ok": True})
                    return

            self._send_json(404, {"error": {"message": "未知端点"}})
        except ValueError as e:
            self._send_json(400, {"error": {"message": str(e)}})
        except Exception as e:  # noqa: BLE001
            log(f"hub route error {method} {path}: {e!r}")
            self._send_json(502, {"error": {"message": "调用失败", "detail": repr(e)[:200]}})

    # ---- 体验页的通用反向代理（/spark/* → Spark 网关，/tts/* → Voice Studio）'''

IMPORT_LINE = "import mcp_client                       # 远程 MCP 客户端（JSON-RPC over HTTP）\n"


def main():
    p = "/home/cloud/rag-proxy/rag_proxy.py"
    orig = s = open(p, encoding="utf-8").read()
    if "每用户工作空间（SSE 2026-11-02）" in s:
        print("already patched")
        return 0

    def sub(old, new, label):
        nonlocal s
        n = s.count(old)
        if n != 1:
            raise SystemExit(f"anchor {label}: {n}")
        s = s.replace(old, new, 1)

    sub("import doc_extract", IMPORT_LINE + "import doc_extract", "mcp_client import")
    sub("import hashlib\n", "import hashlib\nimport ipaddress\n", "ipaddress import")
    sub("import urllib.request\n", "import urllib.request\nimport uuid\n", "uuid import")
    sub("# ============================ 外部服务监控（SSE 2026-11-02）",
        BLOCK + "\n# ============================ 外部服务监控（SSE 2026-11-02）", "workspace block")

    # 路由：把我之前插的两个 tool 分支换成统一分发
    sub('''        if self.path.split("?")[0] in ("/tool/status", "/tool/search"):
            self._tool_get(self.path.split("?")[0])
            return''',
        '''        if self.path.split("?")[0].startswith(("/tool/", "/workspace")):
            self._hub_route("GET")
            return''', "do_GET dispatch")
    sub('''        if path == "/tool/search":
            self._tool_get(path)
            return''',
        '''        if path.startswith(("/tool/", "/workspace")):
            self._hub_route("POST")
            return''', "do_POST dispatch")
    sub('''    def do_DELETE(self):
        self._rec = None''',
        '''    def do_DELETE(self):
        self._rec = None
        if self.path.split("?")[0].startswith(("/tool/", "/workspace")):
            self._hub_route("DELETE")
            return''', "do_DELETE dispatch")

    sub("    # ---- 体验页的通用反向代理（/spark/* → Spark 网关，/tts/* → Voice Studio）",
        METHODS, "handler methods")

    open(p + ".bak-workspace", "w", encoding="utf-8").write(orig)
    open(p, "w", encoding="utf-8").write(s)
    print("patched workspace")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())