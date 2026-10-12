#!/usr/bin/env python3
"""浸泡压测：按用户真实流量形态打引擎（用于复现批链崩溃）。

- 4-6 个"会话"线程，错峰启动（0-3s 随机），每个线程串行地发请求；
- 一部分线程长输出（512-1024 tok），一部分短；提示词 ~400 token（像用户的 39x token 提示）；
- 采样混合：temperature=0（贪心，走批链）与 temperature=1.0 top_k=40（采样，走回退路径）；
- 持续 M 分钟或直到引擎不可用（打印错误）。

用法：./venv/bin/python soak_chain.py --minutes 10 --workers 5
"""
import argparse
import json
import random
import threading
import time

import httpx

KEY = open("/home/cloud/logs/strata-api-key.txt").read().strip()
BASE = "http://127.0.0.1:8090"
FILLER = "这是一段用于填充上下文的归档说明，描述了子系统的分层结构、命名约定与迁移计划。" * 30
QS = ["总结上面这段说明的要点。", "上面这段说明里提到了哪些约定？", "把这段说明改写成三条要点。",
      "上面提到了迁移计划吗？引一句原话。", "用一个词概括这段说明的主题。"]
STOP = threading.Event()
STATS = {"ok": 0, "err": 0, "tok": 0}
LOCK = threading.Lock()


def one(client, prompt, max_tokens, sampled):
    body = {"model": "strata", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "reasoning_effort": "none", "stream": True}
    if sampled:
        body.update({"temperature": 1.0, "top_k": 40})
    else:
        body["temperature"] = 0
    t0 = time.perf_counter()
    n = 0
    with client.stream("POST", BASE + "/v1/chat/completions",
                       headers={"Authorization": f"Bearer {KEY}"}, json=body, timeout=600) as r:
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {(r.read())[:200]!r}")
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if p == "[DONE]":
                break
            try:
                j = json.loads(p)
            except Exception:
                continue
            d = (j.get("choices") or [{}])[0].get("delta") or {}
            if d.get("content"):
                n += 1
    return n, time.perf_counter() - t0


def worker(i, minutes, sampled):
    rng = random.Random(i * 7919)
    time.sleep(rng.uniform(0, 3.0))
    with httpx.Client(timeout=600) as c:
        while not STOP.is_set():
            long_out = rng.random() < 0.5
            prompt = FILLER + "\n\n" + rng.choice(QS)
            if rng.random() < 0.15:
                prompt = rng.choice(QS)          # 偶发短请求：新准入
            try:
                n, dt = one(c, prompt, rng.choice([512, 1024]) if long_out else rng.choice([64, 192]),
                            sampled and rng.random() < 0.7)
                with LOCK:
                    STATS["ok"] += 1
                    STATS["tok"] += n
                print(f"[w{i}] {n:4d} tok in {dt:5.1f}s ({n/max(dt,1e-9):6.1f} tok/s)"
                      f"{' (sampled)' if sampled else ''}", flush=True)
            except Exception as e:
                with LOCK:
                    STATS["err"] += 1
                print(f"[w{i}] ERR {e!r}", flush=True)
                if "Connection" in repr(e) or "refused" in repr(e).lower():
                    STOP.set()
                time.sleep(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--url", default="", help="默认打本机引擎 8090；给出则打该入口（如 https://ssemarket.cn:23034）")
    ap.add_argument("--out", default="", help="结果追加写入的文件")
    a = ap.parse_args()
    if a.url:
        global BASE
        BASE = a.url.rstrip("/")
        print(f"soak 目标: {BASE}", flush=True)
    ths = [threading.Thread(target=worker, args=(i, a.minutes, i % 2 == 1), daemon=True)
           for i in range(a.workers)]
    for t in ths:
        t.start()
    t_end = time.time() + a.minutes * 60
    while time.time() < t_end and not STOP.is_set():
        time.sleep(5)
        with LOCK:
            print(f"  -- {STATS} --", flush=True)
    STOP.set()
    for t in ths:
        t.join(timeout=10)
    print("final:", STATS, "engine_dead:" , STOP.is_set())


if __name__ == "__main__":
    main()
