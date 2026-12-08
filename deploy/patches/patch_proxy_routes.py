#!/usr/bin/env python3
"""给 Handler 类插入：/spark/* /tts/* 反向代理、/tool/status /tool/search 工具接口。"""

METHODS = r'''
    # ---- 体验页的通用反向代理（/spark/* → Spark 网关，/tts/* → Voice Studio）
    #
    # 浏览器到不了集群内网（10.42.x）也不能持有 Spark 的 key，所以由网关代持。
    # 和 /face 一样：先鉴权（登录会话或 API token），再原样流式转发。
    def _require_user(self) -> bool:
        if self._session() is not None or _authorized(self.headers):
            return True
        self._send_json(401, {"error": {"code": "NOT_LOGGED_IN",
                                        "message": "这个接口需要登录或 API token"}})
        return False

    def _passthrough(self, method: str):
        if not self._require_user():
            return
        p = self.path.split("?")[0]
        if p == "/spark" or p.startswith("/spark/"):
            kind = "spark"
            rest = self.path[len("/spark"):]
            base = str((CFG.get("spark") or {}).get("base_url") or "https://spark.ssemarket.cn").rstrip("/")
        else:
            kind = "tts"
            rest = self.path[len("/tts"):]
            base = str((CFG.get("tts") or {}).get("base_url") or "http://10.42.0.137:8080").rstrip("/")
        url = base + (rest or "/")
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n and method in ("POST", "PUT", "PATCH") else b""
        req = urllib.request.Request(url, data=body or None, method=method)
        for k, v in self.headers.items():
            if k.lower() in ("host", "content-length", "connection", "cookie",
                             "authorization", "x-api-key", "x-voice-key"):
                continue
            req.add_header(k, v)
        if kind == "spark":
            key = spark_key()
            if key:
                req.add_header("Authorization", "Bearer " + key)
        else:
            # Voice Studio 的 key 属于使用者自己：由前端放 X-Voice-Key，代理不改名、不落盘
            vk = self.headers.get("X-Voice-Key") or ""
            if vk:
                req.add_header("X-API-Key", vk)
        if body:
            req.add_header("Content-Length", str(len(body)))
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                self.send_response(r.status)
                for k, v in r.headers.items():
                    if k.lower() in ("transfer-encoding", "connection", "content-length"):
                        continue
                    self.send_header(k, v)
                self.send_header("Connection", "close")
                self.end_headers()
                while True:
                    chunk = r.read1(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
            COUNTERS["hub_" + kind] = COUNTERS.get("hub_" + kind, 0) + 1
        except urllib.error.HTTPError as e:
            payload = e.read()
            self.send_response(e.code)
            self.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)
        except Exception as exc:  # noqa: BLE001 - 体验页挂了不能带走对话网关
            log(f"passthrough {kind} error {p}: {exc!r}")
            self._send_json(502, {"error": {"message": f"{kind} upstream unavailable", "detail": repr(exc)[:160]}})
        finally:
            dbg(f"hub {kind}: {method} {p} {(time.perf_counter() - t0) * 1000:.0f}ms")

    # ---- agent 工具（前端 agent 模式走这里；模型拿到的结果是纯 JSON）
    def _tool_get(self, path: str):
        if not self._require_user():
            return
        q = self._query()
        if path == "/tool/status":
            lanes = []
            with LANE_LOCK:
                cache = {u: dict(v) for u, v in LANE_CACHE.items()}
            for u in upstreams():
                c = cache.get(u) or {}
                st = c.get("status") or {}
                lanes.append({"url": u, "label": lane_label(u), "up": bool(st) and not c.get("error"),
                              "model": st.get("model"), "loaded": st.get("loaded"),
                              "max_context": st.get("max_context"),
                              "in_flight": (st.get("activity") or {}).get("in_flight")})
            self._send_json(200, {"time": time.time(), "lanes": lanes,
                                  "services": services_snapshot(), "gpus": gpu_snapshot(),
                                  "spark": spark_snapshot()})
            return
        # /tool/search：GET ?q= 或 POST {"q": ...}
        text = q.get("q") or ""
        if not text:
            n = int(self.headers.get("Content-Length") or 0)
            if n:
                try:
                    text = (json.loads(self.rfile.read(n).decode("utf-8")) or {}).get("q") or ""
                except Exception:
                    text = ""
        try:
            self._send_json(200, tool_search(text, int(q.get("n") or 5)))
        except Exception as exc:  # noqa: BLE001
            self._send_json(502, {"error": {"message": "search failed", "detail": repr(exc)[:200]}})

    # ---- routes
    def do_GET(self):'''


def main():
    path = "/home/cloud/rag-proxy/rag_proxy.py"
    src = open(path, encoding="utf-8").read()
    if "def _passthrough(self, method: str):" in src:
        print("already patched")
        return 0
    old = "    # ---- routes\n    def do_GET(self):"
    if src.count(old) != 1:
        raise SystemExit(f"anchor count = {src.count(old)}")
    open(path + ".bak-routes", "w", encoding="utf-8").write(src)
    open(path, "w", encoding="utf-8").write(src.replace(old, METHODS, 1))
    print("patched routes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())