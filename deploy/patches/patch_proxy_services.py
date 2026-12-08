#!/usr/bin/env python3
"""给 rag_proxy.py 插入：外部服务监控、整机 GPU 快照、Spark/TTS 反向代理、agent 工具接口。

纯插入 + 一处 return 追加键；每处锚点都断言唯一，失败就整体不写。
改完用 `python -m py_compile` 校验，再 `supervisorctl restart rag-proxy`。
"""
import sys

BLOCK = r'''
# ============================ 外部服务监控（SSE 2026-11-02） ============================
#
# 监控页要「一页看全部 AI 服务」：本机两条 LLM 通道之外，邻居 pod 上还有
# bge-m3 / bge-reranker / Voice Studio，本机有 face，Spark 上有四条模型路由。
# 上报口径各不相同（JSON 计数 / Prometheus 文本 / 只有健康检查），这里统一归一成
# {up, calls, errors, in_flight, avg_ms, last_ts, ...}。
#
# 只读 poller：健康探测算「探针」，不计入调用数；每 2s 一轮，结果只放内存。
SVC_LOCK = threading.Lock()
SVC_CACHE: dict = {}
_GPU_LOCK = threading.Lock()
_GPU_CACHE = {"ts": 0.0, "cards": []}
_SPARK_GPU = {"ts": 0.0, "cards": [], "error": None}
_SPARK_KEY = {"ts": 0.0, "key": ""}


def spark_key() -> str:
    """Spark 模型网关的 key（600 文件，不进代码/仓库）。读不到就空串，监控页显 401。"""
    now = time.time()
    if _SPARK_KEY["key"] and now - _SPARK_KEY["ts"] < 60:
        return _SPARK_KEY["key"]
    f = (CFG.get("spark") or {}).get("key_file") or ""
    try:
        k = Path(f).read_text().strip()
    except Exception:
        k = ""
    _SPARK_KEY.update({"ts": now, "key": k})
    return k


def service_defs() -> list:
    """监控要看的全部 AI 服务。config.json 的 `services` 可覆盖；默认就是本机 + 邻居 + Spark。"""
    if CFG.get("services"):
        return CFG["services"]
    spark = str((CFG.get("spark") or {}).get("base_url") or "https://spark.ssemarket.cn").rstrip("/")
    auth = {"Authorization": "Bearer " + spark_key()} if spark_key() else {}
    return [
        {"id": "face", "label": "人脸识别", "kind": "face", "group": "本机",
         "url": str(CFG.get("face_upstream") or "http://127.0.0.1:8095").rstrip("/"),
         "health": "/face/health", "metrics": "/face/metrics"},
        {"id": "embed", "label": "bge-m3 向量", "kind": "embedding", "group": "邻居 pod",
         "url": "http://10.42.0.166:8080", "health": "/health", "metrics": "/metrics"},
        {"id": "rerank", "label": "bge-reranker", "kind": "rerank", "group": "邻居 pod",
         "url": "http://10.42.0.138:8080", "health": "/health", "metrics": "/metrics"},
        {"id": "tts", "label": "Voice Studio", "kind": "tts", "group": "邻居 pod",
         "url": "http://10.42.0.137:8080", "health": "/healthz", "metrics": "/metrics"},
        {"id": "spark-image", "label": "Qwen-Image-2.1", "kind": "image", "group": "Spark",
         "url": spark, "health": "/image/health", "metrics": "", "headers": auth},
        {"id": "spark-embed", "label": "wemm-embedding-9b", "kind": "embedding", "group": "Spark",
         "url": spark, "health": "/embed/health", "metrics": "", "headers": auth},
        {"id": "spark-rerank", "label": "qwen3-vl-reranker-8b", "kind": "rerank", "group": "Spark",
         "url": spark, "health": "/rerank/health", "metrics": "", "headers": auth},
        {"id": "spark-llm", "label": "qwen3.8-flash-next", "kind": "llm", "group": "Spark",
         "url": spark, "health": "/llm/health", "metrics": "", "headers": auth},
    ]


def _svc_json(url: str, headers: dict | None, timeout: float = 3.0):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _parse_prom(text: str) -> dict:
    """极简 Prometheus 文本解析：只要 指标名 -> 数值，够读 face 的那些 gauge。"""
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


def svc_poller():
    """后台轮询：每 2s 一轮，失败不清旧指标（只标 up=false + error），页面据此画断线。"""
    while True:
        for s in service_defs():
            rec = {"ts": time.time()}
            t0 = time.perf_counter()
            try:
                rec["health"] = _svc_json(s["url"] + s["health"], s.get("headers"))
                rec["up"] = True
            except urllib.error.HTTPError as e:
                rec["up"] = False
                rec["error"] = f"HTTP {e.code}"
            except Exception as e:  # noqa: BLE001 - 监控线程绝不能死
                rec["up"] = False
                rec["error"] = repr(e)[:160]
            rec["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            if s.get("metrics"):
                try:
                    if s.get("kind") == "face":
                        req = urllib.request.Request(s["url"] + s["metrics"], headers=s.get("headers") or {})
                        with urllib.request.urlopen(req, timeout=3) as r:
                            rec["prom"] = _parse_prom(r.read().decode("utf-8", "replace"))
                    else:
                        rec["metrics"] = _svc_json(s["url"] + s["metrics"], s.get("headers"))
                except Exception:  # noqa: BLE001
                    rec["metrics"] = rec.get("metrics")
            with SVC_LOCK:
                SVC_CACHE[s["id"]] = rec
        _sample_spark_gpu()
        time.sleep(2)


def services_snapshot() -> list:
    """给 /concurrency 用的归一视图。calls/errors 口径：计数端点有就用它的，没有就 null（别编）。"""
    with SVC_LOCK:
        cache = {k: dict(v) for k, v in SVC_CACHE.items()}
    out = []
    for s in service_defs():
        c = cache.get(s["id"]) or {}
        m = c.get("metrics") or {}
        prom = c.get("prom") or {}
        rec = {"id": s["id"], "label": s["label"], "kind": s["kind"], "group": s.get("group") or "",
               "url": s["url"], "up": bool(c.get("up")), "latency_ms": c.get("latency_ms"),
               "health": c.get("health"), "error": c.get("error"), "last_ts": c.get("ts")}
        if s.get("kind") == "face":
            # face 只有 gauge；调用数由代理自己数（所有 /face/* 都经过这里）
            rec.update({"calls": COUNTERS.get("face_requests"), "errors": None, "in_flight": None,
                        "avg_ms": None, "paths": {},
                        "gauges": {k: v for k, v in prom.items() if k.startswith("face_")}})
        elif m:
            rec.update({"calls": m.get("calls"), "errors": m.get("errors"),
                        "in_flight": max(0, (m.get("in_flight") or 0) - 1),
                        "gpu_alloc_mib": m.get("gpu_alloc_mib"), "uptime_s": m.get("uptime_s"),
                        "last_call_ts": m.get("last_ts"),
                        "paths": {p: {"n": v.get("n"), "err": v.get("err"), "avg_ms": v.get("avg_ms"),
                                      "last_ms": v.get("last_ms"), "last_ts": v.get("last_ts")}
                                  for p, v in (m.get("paths") or {}).items()}})
        else:
            rec.update({"calls": None, "errors": None, "in_flight": None, "avg_ms": None, "paths": {}})
        out.append(rec)
    return out


def gpu_snapshot() -> list:
    """整机三张卡的读数（本机 nvidia-smi 一次全给，含邻居在用的 GPU2）。2s 缓存。"""
    now = time.time()
    with _GPU_LOCK:
        if now - _GPU_CACHE["ts"] < 2 and _GPU_CACHE["cards"]:
            return _GPU_CACHE["cards"]
    cards = []
    try:
        q = ("index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw")
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=3).stdout
        for line in out.strip().splitlines():
            f = [x.strip() for x in line.split(",")]
            if len(f) < 7:
                continue
            def num(v):
                try:
                    return float(v)
                except ValueError:
                    return None
            cards.append({"index": int(num(f[0]) or 0), "name": f[1],
                          "used_mib": num(f[2]), "total_mib": num(f[3]), "util": num(f[4]),
                          "temp": num(f[5]), "power": num(f[6])})
    except Exception:  # noqa: BLE001
        cards = []
    with _GPU_LOCK:
        _GPU_CACHE.update({"ts": now, "cards": cards})
    return cards


def _sample_spark_gpu():
    """Spark 的 GB10：统一内存，nvidia-smi 的 total/used 报 N/A，只能给逐进程占用之和。
    10s 一采、SSH 走免密（~/.ssh/config 的 sse-dgx-spark），失败就保留上一份并记 error。"""
    now = time.time()
    if now - _SPARK_GPU["ts"] < 10:
        return
    try:
        cmd = ("nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits;"
               " echo ---; nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,power.draw "
               "--format=csv,noheader,nounits")
        out = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", "sse-dgx-spark", cmd],
                             capture_output=True, text=True, timeout=15).stdout
        procs, gpu = [], {}
        section = 0
        for line in out.splitlines():
            line = line.strip()
            if line == "---":
                section = 1
                continue
            if not line:
                continue
            if section == 0:
                pid, used = [x.strip() for x in line.split(",")][:2]
                try:
                    procs.append({"pid": int(pid), "mib": float(used)})
                except ValueError:
                    pass
            else:
                f = [x.strip() for x in line.split(",")]
                gpu = {"util": float(f[0]) if f[0] not in ("", "[N/A]") else None,
                       "temp": float(f[1]) if len(f) > 1 and f[1] not in ("", "[N/A]") else None,
                       "power": float(f[2]) if len(f) > 2 and f[2] not in ("", "[N/A]") else None}
        _SPARK_GPU.update({"ts": now, "cards": [{
            "index": 0, "name": "NVIDIA GB10 (统一内存)",
            "used_mib": round(sum(p["mib"] for p in procs), 0),
            "total_mib": int((CFG.get("spark") or {}).get("mem_total_mib") or 122880),
            "util": gpu.get("util"), "temp": gpu.get("temp"), "power": gpu.get("power"),
            "procs": procs}], "error": None})
    except Exception as e:  # noqa: BLE001
        _SPARK_GPU.update({"ts": now, "error": repr(e)[:160]})


def spark_snapshot() -> dict:
    with _GPU_LOCK:
        return {"cards": list(_SPARK_GPU["cards"]), "error": _SPARK_GPU["error"],
                "ts": _SPARK_GPU["ts"], "up": bool(_SPARK_GPU["cards"])}


def tool_search(q: str, n: int = 5) -> dict:
    """联网搜索：Bing 的 RSS 出口（cn.bing.com 可达；duckduckgo 在本容器不通）。"""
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
        def g(tag):
            m = re.search(rf"<{tag}>(.*?)</{tag}>", it, re.S)
            return clean(m.group(1)) if m else ""
        out.append({"title": g("title"), "url": g("link"), "snippet": g("description")[:400]})
    return {"query": q, "results": [x for x in out if x["title"] or x["url"]]}


# ======================= 外部服务监控结束 =======================
'''

# html.unescape 需要 import html
IMPORTS = "import html\n"


def main():
    path = "/home/cloud/rag-proxy/rag_proxy.py"
    src = open(path, encoding="utf-8").read()
    if "外部服务监控（SSE 2026-11-02）" in src:
        print("already patched")
        return 0

    def sub(old, new, label, count=1):
        nonlocal src
        n = src.count(old)
        if n < count:
            raise SystemExit(f"anchor missing ({label}): {n}")
        src = src.replace(old, new, count)

    sub("import socket\n", "import socket\nimport subprocess\n", "subprocess import")
    if "\nimport html\n" not in src:
        sub("import hmac\n", "import hmac\nimport html\n", "html import")

    sub("def concurrency() -> dict:", BLOCK + "\ndef concurrency() -> dict:", "concurrency block")
    sub('            "in_flight": live, "recent": recent,',
        '            "in_flight": live, "recent": recent,\n'
        '            "services": services_snapshot(), "gpus": gpu_snapshot(), "spark": spark_snapshot(),',
        "concurrency return")

    # do_GET：/concurrency 之后接 /tool/*、/spark/*、/tts/*
    get_anchor = """            self._send_json(200, concurrency())
            return
"""
    sub(get_anchor, get_anchor + """        if self.path.split("?")[0] in ("/tool/status", "/tool/search"):
            self._tool_get(self.path.split("?")[0])
            return
        if self.path.split("?")[0].startswith(("/spark", "/tts")):
            self._passthrough("GET")
            return
""", "do_GET routes")

    # do_POST：_gate 之后、读 body 之前
    post_anchor = """        if not self._gate(path):
            return
        body = self._read_body()
"""
    sub(post_anchor, """        if not self._gate(path):
            return
        if path.startswith(("/spark", "/tts")):
            self._passthrough("POST")
            return
        if path == "/tool/search":
            self._tool_get(path)
            return
        body = self._read_body()
""", "do_POST routes")

    # 线程启动
    sub("    threading.Thread(target=lane_poller, daemon=True).start()",
        "    threading.Thread(target=lane_poller, daemon=True).start()\n"
        "    threading.Thread(target=svc_poller, daemon=True).start()   # 外部服务监控（face/邻居/Spark）",
        "poller thread")

    open(path + ".bak-services", "w", encoding="utf-8").write(open(path, encoding="utf-8").read())
    open(path, "w", encoding="utf-8").write(src)
    print("patched rag_proxy.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())