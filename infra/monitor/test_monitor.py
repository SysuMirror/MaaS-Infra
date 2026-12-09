#!/usr/bin/env python3
import sys
sys.path.insert(0, "/home/cloud")
from infra.monitor.services import ServiceMonitor, parse_prom, svc_root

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
gpus = mon.gpu_snapshot()
assert len(gpus) >= 1
print(f"INFRA MONITOR TESTS PASSED (detected {len(gpus)} local GPUs)")
