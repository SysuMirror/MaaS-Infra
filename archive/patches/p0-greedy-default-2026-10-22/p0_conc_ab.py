#!/usr/bin/env python3
"""P0 门禁测量（并发版）：并发请求下，采样温度对解码窗口形态与吞吐的影响。

为什么要单独一个并发版：
  串行单请求在 temperature=0.6 下引擎仍然照常投机（实测 ITL 12.0 ms vs 贪心 11.9 ms，
  见 ~/docs/reports/data/p0-ab-t0.json / p0-ab-t06.json）。真正的差别出在**多槽并发**批量上：
  采样参数会关掉整链校验，窗口退化成 batch（lane B 真实流量的窗口统计：batch 631,953 / chain 1,359）。
  所以 P0 的证据必须在并发口径下量。

用法：
  python3 p0_conc_ab.py --tag t0s8  --temperature 0   --concurrency 8 --n 20 --tokens 96
  python3 p0_conc_ab.py --tag t06s8 --temperature 0.6 --concurrency 8 --n 20 --tokens 96

只打 127.0.0.1:8091（lane A）。
"""
import argparse
import json
import os
import statistics
import threading
import time
import urllib.request

BASE = "http://127.0.0.1:8091"
KEY = open("/home/cloud/logs/strata-api-key.txt").read().strip()
MODEL = "qwen3.8-flash-next-iq3_xxs"
STATS = "/home/cloud/logs/step-stats-ab-prod.jsonl"

PROMPTS = [
    "用三句话解释为什么天空是蓝色的。",
    "写一个 Python 函数判断回文数，并给出两个例子。",
    "解释什么是稀疏注意力，和稠密注意力相比省在哪里。",
    "用一句话总结 TCP 三次握手。",
    "列出五种常见的排序算法，并各用一句话说明适用场景。",
    "解释 RAID 5 的容错原理。",
    "写一段 SQL 查询每个用户最近一次登录时间。",
    "解释 CPU 缓存一致性协议 MESI 的四个状态。",
    "用两句话说明什么是 MoE 模型。",
    "解释为什么 PCIe 带宽会影响推理速度。",
    "写一个 shell 命令统计当前目录下的文件数量。",
    "解释 KV cache 在推理中的作用。",
    "用一句话说明什么是量化，以及它为什么能省显存。",
    "解释什么是投机解码，它为什么能加速。",
    "列出四种常见的缓存淘汰策略并比较。",
    "解释 load average 的含义，以及三个数字分别代表什么。",
    "写一个 bash 函数检查端口是否在监听。",
    "解释什么是 NUMA，它对多线程程序有什么影响。",
    "用三句话说明什么是容器，它和虚拟机的区别。",
    "Explain what a memory page fault is and when it happens.",
]


def one(prompt, temperature, max_tokens):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": False,
        "reasoning_effort": "none",
    }
    if temperature is not None:
        body["temperature"] = temperature
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + KEY})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read().decode())
    t = d.get("timings") or {}
    msg = (d.get("choices") or [{}])[0].get("message") or {}
    return {
        "wall_s": round(time.time() - t0, 3),
        "ttft_ms": t.get("prompt_ms"),
        "predicted_n": t.get("predicted_n"),
        "tok_s_engine": t.get("predicted_per_second"),
        "draft_n": t.get("draft_n"),
        "accepted": t.get("draft_n_accepted"),
        "content": msg.get("content"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--tokens", type=int, default=96)
    a = ap.parse_args()

    out = [None] * a.n
    idx = [0]
    lock = threading.Lock()

    def worker():
        while True:
            with lock:
                i = idx[0]
                idx[0] += 1
            if i >= a.n:
                return
            try:
                out[i] = one(PROMPTS[i], a.temperature, a.tokens)
            except Exception as e:  # noqa: BLE001
                out[i] = {"error": repr(e)}

    off0 = os.path.getsize(STATS) if os.path.exists(STATS) else 0
    t0 = time.time()
    ths = [threading.Thread(target=worker) for _ in range(a.concurrency)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    wall = round(time.time() - t0, 2)
    off1 = os.path.getsize(STATS) if os.path.exists(STATS) else 0

    ok = [r for r in out if r and not r.get("error")]
    itl = [((r["wall_s"] * 1000 - (r["ttft_ms"] or 0)) / (r["predicted_n"] - 1))
           for r in ok if (r.get("predicted_n") or 0) > 1 and r["wall_s"] * 1000 > (r["ttft_ms"] or 0)]
    toks = sum(r.get("predicted_n") or 0 for r in ok)
    doc = {
        "tag": a.tag,
        "temperature": a.temperature,
        "concurrency": a.concurrency,
        "n": a.n,
        "tokens": a.tokens,
        "steps_offset": [off0, off1],
        "ttft_median_ms": round(statistics.median([r["ttft_ms"] for r in ok if r.get("ttft_ms")]), 1)
        if any(r.get("ttft_ms") for r in ok) else None,
        "itl_median_ms": round(statistics.median(itl), 2) if itl else None,
        "itl_p90_ms": round(sorted(itl)[int(0.9 * (len(itl) - 1))], 2) if itl else None,
        "drafts_total": sum(r.get("draft_n") or 0 for r in ok),
        "accepted_total": sum(r.get("accepted") or 0 for r in ok),
        "parallel_wall_s": wall,
        "tok": toks,
        "agg_tok_s": round(toks / wall, 2) if wall else None,
        "rows": out,
    }
    json.dump(doc, open(f"/home/cloud/docs/reports/data/p0-conc-{a.tag}.json", "w"),
              ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in doc.items() if k != "rows"}, ensure_ascii=False))


if __name__ == "__main__":
    main()