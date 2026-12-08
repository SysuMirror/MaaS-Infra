#!/usr/bin/env python3
"""concurrency_probe.py - 并发解码剖析：单流/双流(异题)/双流(同题)/四流 的每流 decode_tok_s 与聚合。
只看引擎口径（metrics 的 decode_tok_s / hit_rate），回答"120→20 是带宽份额还是缓存互踩"。"""
import json, threading, time, urllib.request

PORT = 8091
CFG = "/home/cloud/deploy/engines/profiles/ssebed/strata-a.json"
K = json.load(open(CFG))["api_key"]
TOPICS = ["讲讲注意力机制的历史", "介绍操作系统内存管理", "为什么天空是蓝色的", "解释量子隧穿效应"]

def metrics_n():
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/metrics", headers={"Authorization": "Bearer " + K})
    return len(json.loads(urllib.request.urlopen(r, timeout=10).read())["requests"])

def fire(topic, seed, n=250):
    body = json.dumps({"model": "qwen3.8-flash-next-iq3_xxs",
                      "messages": [{"role": "user", "content": topic + f"（版本{seed}）"}],
                      "max_tokens": n, "temperature": 0, "seed": seed}).encode()
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body,
                               headers={"Authorization": "Bearer " + K, "Content-Type": "application/json"})
    t0 = time.time()
    urllib.request.urlopen(r, timeout=600).read()
    return time.time() - t0

def grab(before):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/metrics", headers={"Authorization": "Bearer " + K})
    d = json.loads(urllib.request.urlopen(r, timeout=10).read())
    rs = d["requests"]
    out = [x for x in rs[:max(0, len(rs)-before)*-1]] if before < len(rs) else []
    return [x for x in (d["requests"][:-(len(d["requests"])-before)] if before else d["requests"])][::-1][:0] or \
           sorted(d["requests"], key=lambda x: x["time"])[-((metrics_n()-before) if metrics_n()>before else 1):]

def scenario(name, topics, seed0=900):
    time.sleep(6)
    base = min(metrics_n(), 50)
    t0 = time.time()
    res = []
    ths = [threading.Thread(target=lambda i=i: res.append(fire(topics[i % len(topics)], seed0 + i))) for i in range(len(topics))]
    [t.start() for t in ths]; [t.join() for t in ths]
    wall = time.time() - t0
    time.sleep(2)
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/metrics", headers={"Authorization": "Bearer " + K})
    d = json.loads(urllib.request.urlopen(r, timeout=10).read())
    rows = [x for x in d["requests"] if x["time"] > t0 - 1]
    toks = sum(x["output_tokens"] for x in rows)
    per = ["%.0f(tok%d,hit%.2f)" % (x["decode_tok_s"], x["output_tokens"], x.get("hit_rate", -1)) for x in rows]
    print(f"{name}: 并发{len(topics)} 墙钟{wall:.1f}s 聚合 {toks/wall:.1f} tok/s | 每流引擎口径 [decode,s] {per}", flush=True)

if __name__ == "__main__":
    scenario("单流      ", [TOPICS[0]])
    scenario("双流-异题  ", TOPICS[:2], 910)
    scenario("双流-同题  ", [TOPICS[1], TOPICS[1]], 920)
    scenario("四流-异题  ", TOPICS, 930)
