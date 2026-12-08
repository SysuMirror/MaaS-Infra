#!/usr/bin/env python3
"""ds41_speedtest.py - DeepSeek-V4.1 通道测速（部署时跑，只打 8092）。

  ~/Strata/.venv/bin/python -I ~/tools/ds41_speedtest.py [--base http://127.0.0.1:8092]

输出：单流 tok/s 与 TTFT（思考关/开各一组），以及并发 2/3 的排队行为——
本版引擎不支持并行请求，预期后到请求的 TTFT = 前面请求的总时长。
"""
import json
import sys
import threading
import time
import urllib.request

CFG = "/home/cloud/Strata/strata-ds41.json"
BASE = "http://127.0.0.1:8092"
for i, a in enumerate(sys.argv):
    if a == "--base":
        BASE = sys.argv[i + 1]
KEY = json.load(open(CFG))["api_key"]


def one(prompt, max_tokens, effort, label=""):
    body = json.dumps({"model": "deepseek-v4.1-flash",
                       "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "stream": True,
                       **({"reasoning_effort": effort} if effort else {"reasoning_effort": "none"})}).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body, method="POST",
                                 headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    t0 = time.time()
    ttft = None
    ntok = 0
    usage = {}
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                d = json.loads(payload)
            except ValueError:
                continue
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                piece = (c.get("delta") or {}).get("content") or (c.get("delta") or {}).get("reasoning_content") or ""
                if piece:
                    if ttft is None:
                        ttft = time.time() - t0
                    ntok += 1
    el = time.time() - t0
    rate = ntok / max(el - (ttft or 0), 1e-6)
    print(f"{label:<28} tokens流块={ntok:4d}  TTFT={ttft and round(ttft,2) or '-':>6}s  "
          f"总时长={el:6.1f}s  tok/s≈{rate:5.1f}  usage={usage}")
    return rate


def concurrent(n, prompt, max_tokens, label):
    res = []
    def w(i):
        t0 = time.time()
        try:
            r = urllib.request.urlopen(urllib.request.Request(
                BASE + "/v1/chat/completions",
                data=json.dumps({"model": "deepseek-v4.1-flash",
                                 "messages": [{"role": "user", "content": prompt + str(i)}],
                                 "max_tokens": max_tokens, "reasoning_effort": "none"}).encode(),
                headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"}), timeout=900)
            json.loads(r.read())
            res.append((i, round(time.time() - t0, 1)))
        except Exception as e:
            res.append((i, f"ERR {e}"))
    ths = [threading.Thread(target=w, args=(i,)) for i in range(n)]
    t0 = time.time()
    [t.start() for t in ths]
    [t.join() for t in ths]
    print(f"{label}: {n} 个并发各自总耗时(秒)={sorted(res)}  整体墙钟={round(time.time()-t0,1)}s")


if __name__ == "__main__":
    print("=== 单流速度 ===")
    one("用一句话解释什么是 MoE 模型。", 128, None, "单流 短答+思考关")
    one("写一首四行押韵的中文小诗，主题：秋天。", 256, "high", "单流 中文创作+思考high")
    print("=== 并发排队（本版引擎串行，验证队列语义）===")
    concurrent(2, "数到 30，只输出数字。", 64, "并发2")
    concurrent(3, "数到 30，只输出数字。", 64, "并发3")
