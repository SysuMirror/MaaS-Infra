#!/usr/bin/env python3
import sys
sys.path.insert(0, "/home/cloud")
if "/home/cloud/platform" not in sys.path: sys.path.insert(1, "/home/cloud/platform")
from monitor.services import ServiceMonitor, parse_prom, svc_root

assert svc_root("http://x:8080/v1/embeddings") == "http://x:8080"
assert svc_root("http://x:8080/v1/rerank/") == "http://x:8080"
prom = parse_prom("# HELP face_up up\nface_up 1\nface_persons 42.0\n")
assert prom["face_up"] == 1.0 and prom["face_persons"] == 42.0

mon = ServiceMonitor(
    get_cfg=lambda: {"face_upstream": "http://127.0.0.1:8095"},
    defaults={"embed_url": "http://e/v1/embeddings", "rerank_url": "http://r/v1/rerank", "tts": {"base_url": "http://t"}},
    get_counters=lambda: {"face_requests": 7},
)
defs = mon.service_defs()
assert any(d["id"] == "face" for d in defs)
snap = mon.services_snapshot()
face_rec = next(x for x in snap if x["id"] == "face")
assert face_rec["calls"] == 7

# Verify Spark dynamic label picks up live health.model
mon.svc_cache["spark-rerank"] = {
    "up": True,
    "latency_ms": 50.0,
    "health": {"status": "ok", "model": "qwen3-vl-reranker-2b"},
    "error": None,
    "ts": 1000.0,
}
snap2 = {x["id"]: x for x in mon.services_snapshot()}
assert snap2["spark-rerank"]["label"] == "qwen3-vl-reranker-2b", snap2["spark-rerank"]

gpus = mon.gpu_snapshot()
assert len(gpus) >= 1
print(f"INFRA MONITOR TESTS PASSED (detected {len(gpus)} local GPUs, dynamic spark label OK)")
