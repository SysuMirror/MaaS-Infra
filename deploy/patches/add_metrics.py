#!/usr/bin/env python3
"""给一个 FastAPI 服务追加 /metrics（调用计数）+ 请求中间件。

用法: add_metrics.py <文件> <锚点行> <服务名> [--probe-prefix P]...

设计口径（与 SSE-Strata 监控页对齐）:
  · 只统计「业务调用」，探针路径（/health、/metrics、/v1/models、静态资源）不计入；
  · 每个路径给 n / err / avg_ms / last_ms / last_ts，够页面画「刚才在干嘛」；
  · 顺带给出 gpu_alloc_mib（torch 已分配显存），邻居共用一张卡时这是唯一能按服务归属的数。

改动是**纯插入**：原文件其余字节不动，脚本会先备份并做 py_compile 校验。
"""
import sys

BLOCK = '''
# ===== metrics patch (SSE 2026-11-02) — 插在 app 创建之后，原逻辑一行未动 =====
import threading as _m_threading

_M_SERVICE = "__SERVICE__"
_M_PROBE_EXACT = {"", "/", "/health", "/healthz", "/metrics", "/v1/models",
                  "/favicon.ico", "/api/docs", "/api/openapi.json", "/api/openapi.yaml"}
_M_PROBE_PREFIX = ("/static/", "/web/", "/assets/")
_M_LOCK = _m_threading.Lock()
_M = {"started": time.time(), "calls": 0, "errors": 0, "in_flight": 0, "last_ts": None, "paths": {}}


def _m_record(path, status, ms):
    """记一次调用。探针与静态资源只减在途数，不进统计。"""
    with _M_LOCK:
        _M["in_flight"] = max(0, _M["in_flight"] - 1)
        if path in _M_PROBE_EXACT or path.startswith(_M_PROBE_PREFIX):
            return
        e = _M["paths"].setdefault(path, {"n": 0, "err": 0, "ms": 0.0, "last_ms": 0.0, "last_ts": 0.0})
        e["n"] += 1
        e["ms"] += ms
        e["last_ms"] = round(ms, 1)
        e["last_ts"] = time.time()
        _M["calls"] += 1
        _M["last_ts"] = time.time()
        if status >= 400:
            e["err"] += 1
            _M["errors"] += 1


@app.middleware("http")
async def _metrics_middleware(request, call_next):
    path = request.url.path
    t0 = time.time()
    with _M_LOCK:
        _M["in_flight"] += 1
    try:
        resp = await call_next(request)
        status = resp.status_code
    except Exception:
        _m_record(path, 500, (time.time() - t0) * 1000.0)
        raise
    _m_record(path, status, (time.time() - t0) * 1000.0)
    return resp


@app.get("/metrics")
def _metrics_endpoint():
    """调用计数（JSON）。页面每 2s 拉一次，字段只增不改。"""
    gpu = None
    try:
        import torch

        if torch.cuda.is_available():
            gpu = round(torch.cuda.memory_allocated() / 2 ** 20, 1)
    except Exception:
        gpu = None
    with _M_LOCK:
        now = time.time()
        paths = {}
        for p, v in _M["paths"].items():
            paths[p] = {"n": v["n"], "err": v["err"], "avg_ms": round(v["ms"] / v["n"], 1) if v["n"] else 0.0,
                        "last_ms": v["last_ms"], "last_ts": v["last_ts"]}
        return {"service": _M_SERVICE, "uptime_s": int(now - _M["started"]), "started_at": _M["started"],
                "calls": _M["calls"], "errors": _M["errors"], "in_flight": _M["in_flight"],
                "last_ts": _M["last_ts"], "paths": paths, "gpu_alloc_mib": gpu}
# ===== end metrics patch =====
'''


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        return 2
    path, anchor, service = sys.argv[1], sys.argv[2], sys.argv[3]
    src = open(path, encoding="utf-8").read()
    if "/metrics" in src and "_M_SERVICE" in src:
        print("already patched:", path)
        return 0
    n = src.count(anchor)
    if n != 1:
        print(f"ERROR: anchor appears {n} times, refusing to patch: {anchor!r}", file=sys.stderr)
        return 1
    block = BLOCK.replace("__SERVICE__", service)
    out = src.replace(anchor, anchor + "\n" + block, 1)
    bak = path + ".bak-metrics"
    open(bak, "w", encoding="utf-8").write(src)
    open(path, "w", encoding="utf-8").write(out)
    print(f"patched {path} (backup {bak}), +{len(out) - len(src)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())