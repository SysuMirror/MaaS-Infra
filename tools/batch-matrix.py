#!/usr/bin/env python3
"""Strata --batch 并发矩阵测试：1/2/4 路并发的每路与总吞吐。"""
import concurrent.futures
import json
import time
import urllib.request

KEY = open("/home/cloud/logs/strata-api-key.txt").read().strip()
URL = "http://127.0.0.1:8080/v1/chat/completions"


def ask(i, n=250):
    body = {"model": "strata", "max_tokens": n, "reasoning_effort": "none",
            "messages": [{"role": "user",
                          "content": f"请以编号{i}为题写一篇约400字的中文短文：介绍一座中国城市的历史与特色。"}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {KEY}"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    dt = time.time() - t0
    # 并发下 timings 可能缺失（已知的 engine.last 串读，仅诊断字段）——改用 usage 计算
    n = (d.get("usage") or {}).get("completion_tokens", 0)
    return i, dt, n, n / max(dt, 1e-9)


def run(n):
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        res = list(ex.map(ask, range(n)))
    wall = time.time() - t0
    tot = sum(r[2] for r in res)
    per = ", ".join(f"#{r[0]} {r[3]:.1f}" for r in sorted(res))
    print(f"[{n} 路并发] 每路 tok/s: {per} | 合计生成 {tot} tok / {wall:.0f}s = {tot / wall:.1f} tok/s", flush=True)
    return res


if __name__ == "__main__":
    print("== 预热（载入页/专家缓存）==", flush=True)
    ask(99, 30)
    for n in (1, 2, 4):
        run(n)
        time.sleep(2)
    print("== 完成", flush=True)
