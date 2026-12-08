#!/usr/bin/env python3
"""soak 验证 lane B 的 --mtp-chain-floor 2：探针吞吐 + step-stats 窗形状/回退计数。"""
import json
import os
import threading
import time
import urllib.request

PROF = "/home/cloud/deploy/engines/profiles/ssebed/strata-b.json"
STATS = "/home/cloud/logs/step-stats-b.jsonl"
K = json.load(open(PROF))["api_key"]


def fire(i, temp):
    b = json.dumps({"model": "qwen3.8-flash-next-iq3_xxs",
                    "messages": [{"role": "user", "content": f"[soak{i}] 介绍一下多任务调度，末尾复述编号 {i}"}],
                    "max_tokens": 250, "temperature": temp, "seed": 5000 + i}).encode()
    r = urllib.request.Request("http://127.0.0.1:8092/v1/chat/completions", data=b,
                               headers={"Authorization": "Bearer " + K, "Content-Type": "application/json"})
    t0 = time.time()
    try:
        d = json.loads(urllib.request.urlopen(r, timeout=600).read())
        toks = d["usage"]["completion_tokens"]
        print(f"  ok {i} temp{temp}: {toks / (time.time() - t0):.1f} tok/s", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"  fail {i}: {repr(e)[:70]}", flush=True)


off = os.path.getsize(STATS)
for temp in (0.0, 0.6):
    ths = [threading.Thread(target=fire, args=(5100 + i + int(temp * 10), temp)) for i in range(4)]
    for t in ths:
        t.start()
        time.sleep(0.15)
    for t in ths:
        t.join()
    time.sleep(5)

time.sleep(2)
shapes, why = {}, {}
with open(STATS, "rb") as f:
    f.seek(off)
    f.readline()
    for line in f:
        i = line.find(b'{"t"')
        if i < 0:
            continue
        try:
            r = json.loads(line[i:])
        except Exception:  # noqa: BLE001
            continue
        k = r.get("kind")
        if k not in ("chain", "batch"):
            continue
        L = max(1, round((r.get("rows") or 1) / max(1, r.get("slots") or 1)))
        key = f"{k}|S{r.get('slots')}|L{L}"
        shapes[key] = shapes.get(key, 0) + 1
        w = (r.get("legs") or {}).get("why")
        if w:
            why[w] = why.get(w, 0) + 1
print("窗形状分布:", dict(sorted(shapes.items(), key=lambda x: -x[1])[:10]))
print("回退原因计数:", why or "无")
