"""统一服务与 GPU 监控采集模块（从 rag_proxy.py 剥离，避免与 stdlib platform 冲突置于 infra/）。"""
from __future__ import annotations

import json
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable


def svc_root(url: str) -> str:
    """从配置里的接口 URL 取服务根地址：去掉 /v1/embeddings 这类接口路径。"""
    u = str(url or "").strip().rstrip("/")
    for suf in ("/v1/embeddings", "/v1/rerank", "/v1/chat/completions"):
        if u.endswith(suf):
            return u[: -len(suf)]
    return u


def parse_prom(text: str) -> dict[str, float]:
    """极简 Prometheus 文本解析：指标名 -> 数值。"""
    out: dict[str, float] = {}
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


def _svc_json(url: str, headers: dict | None, timeout: float = 3.0) -> Any:
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


class ServiceMonitor:
    """跨模态/跨节点 AI 服务健康 + 本机/Spark GPU 监控状态机。"""

    def __init__(self, get_cfg: Callable[[], dict], defaults: dict, get_counters: Callable[[], dict]):
        self._get_cfg = get_cfg
        self._defaults = defaults
        self._get_counters = get_counters
        self.svc_lock = threading.Lock()
        self.svc_cache: dict[str, dict] = {}
        self.gpu_lock = threading.Lock()
        self.gpu_cache: dict[str, Any] = {"ts": 0.0, "cards": []}
        self.spark_gpu: dict[str, Any] = {"ts": 0.0, "cards": [], "error": None}
        self._spark_key_cache: dict[str, Any] = {"ts": 0.0, "key": ""}

    def spark_key(self) -> str:
        now = time.time()
        if self._spark_key_cache["key"] and now - self._spark_key_cache["ts"] < 60:
            return self._spark_key_cache["key"]
        cfg = self._get_cfg()
        f = (cfg.get("spark") or {}).get("key_file") or ""
        try:
            k = Path(f).read_text().strip()
        except Exception:
            k = ""
        self._spark_key_cache.update({"ts": now, "key": k})
        return k

    def service_defs(self) -> list[dict]:
        cfg = self._get_cfg()
        if cfg.get("services"):
            return cfg["services"]
        spark = str((cfg.get("spark") or {}).get("base_url") or "https://spark.ssemarket.cn").rstrip("/")
        key = self.spark_key()
        auth = {"Authorization": "Bearer " + key} if key else {}
        embed = svc_root(cfg.get("embed_url") or self._defaults["embed_url"])
        rerank = svc_root(cfg.get("rerank_url") or self._defaults["rerank_url"])
        tts = str((cfg.get("tts") or {}).get("base_url") or self._defaults["tts"]["base_url"]).rstrip("/")
        return [
            {"id": "face", "label": "人脸识别", "kind": "face", "group": "本机",
             "url": str(cfg.get("face_upstream") or "http://127.0.0.1:8095").rstrip("/"),
             "health": "/face/health", "metrics": "/face/metrics"},
            {"id": "embed", "label": "bge-m3 向量", "kind": "embedding", "group": "邻居 pod",
             "url": embed, "health": "/health", "metrics": "/metrics"},
            {"id": "rerank", "label": "bge-reranker", "kind": "rerank", "group": "邻居 pod",
             "url": rerank, "health": "/health", "metrics": "/metrics"},
            {"id": "tts", "label": "Voice Studio", "kind": "tts", "group": "邻居 pod",
             "url": tts, "health": "/healthz", "metrics": "/metrics"},
            {"id": "spark-image", "label": "Qwen-Image-2.1", "kind": "image", "group": "Spark",
             "url": spark, "health": "/image/health", "metrics": "", "headers": auth},
            {"id": "spark-embed", "label": "wemm-embedding-9b", "kind": "embedding", "group": "Spark",
             "url": spark, "health": "/embed/health", "metrics": "", "headers": auth},
            {"id": "spark-rerank", "label": "qwen3-vl-reranker-8b", "kind": "rerank", "group": "Spark",
             "url": spark, "health": "/rerank/health", "metrics": "", "headers": auth},
        ]

    def sample_spark_gpu(self) -> None:
        now = time.time()
        if now - self.spark_gpu["ts"] < 10:
            return
        cfg = self._get_cfg()
        try:
            cmd = (
                "nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits;"
                " echo ---; nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,power.draw "
                "--format=csv,noheader,nounits"
            )
            out = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", "sse-dgx-spark", cmd],
                capture_output=True, text=True, timeout=15,
            ).stdout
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
                    gpu = {
                        "util": float(f[0]) if f[0] not in ("", "[N/A]") else None,
                        "temp": float(f[1]) if len(f) > 1 and f[1] not in ("", "[N/A]") else None,
                        "power": float(f[2]) if len(f) > 2 and f[2] not in ("", "[N/A]") else None,
                    }
            with self.gpu_lock:
                self.spark_gpu.update({
                    "ts": now,
                    "cards": [{
                        "index": 0, "name": "NVIDIA GB10 (统一内存)",
                        "used_mib": round(sum(p["mib"] for p in procs), 0),
                        "total_mib": int((cfg.get("spark") or {}).get("mem_total_mib") or 122880),
                        "util": gpu.get("util"), "temp": gpu.get("temp"), "power": gpu.get("power"),
                        "procs": procs,
                    }],
                    "error": None,
                })
        except Exception as e:  # noqa: BLE001
            with self.gpu_lock:
                self.spark_gpu.update({"ts": now, "error": repr(e)[:160]})

    def poll_once(self) -> None:
        for s in self.service_defs():
            rec: dict[str, Any] = {"ts": time.time()}
            t0 = time.perf_counter()
            try:
                rec["health"] = _svc_json(s["url"] + s["health"], s.get("headers"))
                rec["up"] = True
            except urllib.error.HTTPError as e:
                rec["up"] = False
                rec["error"] = f"HTTP {e.code}"
            except Exception as e:  # noqa: BLE001
                rec["up"] = False
                rec["error"] = repr(e)[:160]
            rec["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            if s.get("metrics"):
                try:
                    if s.get("kind") == "face":
                        req = urllib.request.Request(s["url"] + s["metrics"], headers=s.get("headers") or {})
                        with urllib.request.urlopen(req, timeout=3) as r:
                            rec["prom"] = parse_prom(r.read().decode("utf-8", "replace"))
                    else:
                        rec["metrics"] = _svc_json(s["url"] + s["metrics"], s.get("headers"))
                except Exception:  # noqa: BLE001
                    rec["metrics"] = rec.get("metrics")
            with self.svc_lock:
                self.svc_cache[s["id"]] = rec
        self.sample_spark_gpu()

    def poller_loop(self) -> None:
        while True:
            self.poll_once()
            time.sleep(2)

    def services_snapshot(self) -> list[dict]:
        with self.svc_lock:
            cache = {k: dict(v) for k, v in self.svc_cache.items()}
        counters = self._get_counters()
        out = []
        for s in self.service_defs():
            c = cache.get(s["id"]) or {}
            m = c.get("metrics") or {}
            prom = c.get("prom") or {}
            live_h = c.get("health")
            label = s["label"]
            if (
                bool(c.get("up"))
                and str(s.get("id") or "").startswith("spark-")
                and isinstance(live_h, dict)
                and live_h.get("model")
            ):
                label = str(live_h["model"])
            rec: dict[str, Any] = {
                "id": s["id"], "label": label, "kind": s["kind"], "group": s.get("group") or "",
                "url": s["url"], "up": bool(c.get("up")), "latency_ms": c.get("latency_ms"),
                "health": live_h, "error": c.get("error"), "last_ts": c.get("ts"),
            }
            if s.get("kind") == "face":
                rec.update({
                    "calls": int(counters.get("face_requests") or 0),
                    "errors": None, "in_flight": None, "avg_ms": None, "paths": {},
                    "gauges": {k: v for k, v in prom.items() if k.startswith("face_")},
                })
            elif m:
                rec.update({
                    "calls": m.get("calls"), "errors": m.get("errors"),
                    "in_flight": max(0, (m.get("in_flight") or 0) - 1),
                    "gpu_alloc_mib": m.get("gpu_alloc_mib"), "uptime_s": m.get("uptime_s"),
                    "last_call_ts": m.get("last_ts"),
                    "paths": {
                        p: {"n": v.get("n"), "err": v.get("err"), "avg_ms": v.get("avg_ms"),
                            "last_ms": v.get("last_ms"), "last_ts": v.get("last_ts")}
                        for p, v in (m.get("paths") or {}).items()
                    },
                })
            else:
                rec.update({"calls": None, "errors": None, "in_flight": None, "avg_ms": None, "paths": {}})
            out.append(rec)
        return out

    def gpu_snapshot(self) -> list[dict]:
        now = time.time()
        with self.gpu_lock:
            if now - self.gpu_cache["ts"] < 2 and self.gpu_cache["cards"]:
                return self.gpu_cache["cards"]
        cards = []
        try:
            q = "index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw"
            out = subprocess.run(
                ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=3,
            ).stdout
            for line in out.strip().splitlines():
                f = [x.strip() for x in line.split(",")]
                if len(f) < 7:
                    continue
                def num(v: str):
                    try:
                        return float(v)
                    except ValueError:
                        return None
                cards.append({
                    "index": int(num(f[0]) or 0), "name": f[1],
                    "used_mib": num(f[2]), "total_mib": num(f[3]), "util": num(f[4]),
                    "temp": num(f[5]), "power": num(f[6]),
                })
        except Exception:  # noqa: BLE001
            cards = []
        with self.gpu_lock:
            self.gpu_cache.update({"ts": now, "cards": cards})
        return cards

    def spark_snapshot(self) -> dict:
        with self.gpu_lock:
            return {
                "cards": list(self.spark_gpu["cards"]),
                "error": self.spark_gpu["error"],
                "ts": self.spark_gpu["ts"],
                "up": bool(self.spark_gpu["cards"]),
            }
