#!/usr/bin/env python3
"""P2 一致性与时延探针：同一批贪心 prompt，串行 + 4 路并发，留档输出文本与时延。

用途：
  1) 换二进制前后各跑一次，逐字比对 content（P2 门禁「S=4 贪心 20 prompt 逐 token 一致」）。
  2) 顺带记 TTFT / ITL / tok/s（P2 门禁「S=8 时 TTFT/ITL 不劣化 2%」用 --concurrency 8）。

只打 127.0.0.1:8091（lane A）。请求不带任何采样参数 => 引擎走贪心 + 链式窗口。
用法: python3 p2_identity.py --tag before --concurrency 1 [--n 20] [--tokens 96]
"""
import argparse
import json
import statistics
import threading
import time
import urllib.request

BASE = "http://127.0.0.1:8091"
KEY = open("/home/cloud/logs/strata-api-key.txt").read().strip()

# 20 条固定 prompt：覆盖常识、代码、推理、英文，长度都不大（走 prefill 短、解码为主）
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


def one(prompt, max_tokens):
    body = {
        "model": "qwen3.8-flash-next-iq3_xxs",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": False,
        "reasoning_effort": "none",
    }
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + KEY})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read().decode())
    t = d.get("timings") or {}
    msg = (d.get("choices") or [{}])[0].get("message") or {}
    return {
        "prompt": prompt,
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "draft_n": t.get("draft_n"),
        "accepted": t.get("draft_n_accepted"),
        "tok_s": t.get("predicted_per_second"),
        "ttft_ms": t.get("prompt_ms"),
        "predicted_n": t.get("predicted_n"),
        "wall_s": round(time.time() - t0, 3),
    }


def run_serial(prompts, tokens):
    return [one(p, tokens) for p in prompts]


def run_concurrent(prompts, tokens, conc):
    out = [None] * len(prompts)
    lock = threading.Lock()
    idx = [0]

    def worker():
        while True:
            with lock:
                i = idx[0]
                idx[0] += 1
            if i >= len(prompts):
                return
            try:
                out[i] = one(prompts[i], tokens)
            except Exception as e:  # noqa: BLE001
                out[i] = {"prompt": prompts[i], "error": repr(e)}

    ths = [threading.Thread(target=worker) for _ in range(conc)]
    t0 = time.time()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    return out, round(time.time() - t0, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--serial-always", action="store_true",
                    help="并发跑完后再串行跑一遍（两种窗口形态都留档）")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    prompts = PROMPTS[: a.n]

    serial = run_serial(prompts, a.tokens) if a.concurrency == 1 else []
    par, par_wall = ([], 0.0)
    if a.concurrency > 1:
        par, par_wall = run_concurrent(prompts, a.tokens, a.concurrency)
        if a.serial_always:
            serial = run_serial(prompts, a.tokens)

    def stats(rows):
        ok = [r for r in rows if r and not r.get("error")]
        sp = [r["tok_s"] for r in ok if r.get("tok_s")]
        tt = [r["ttft_ms"] for r in ok if r.get("ttft_ms") is not None]
        dn = [r["draft_n"] for r in ok if r.get("draft_n") is not None]
        return {
            "n": len(ok),
            "tok_s_median": round(statistics.median(sp), 2) if sp else None,
            "ttft_ms_median": round(statistics.median(tt), 1) if tt else None,
            "ttft_ms_p90": round(sorted(tt)[int(0.9 * (len(tt) - 1))], 1) if tt else None,
            "draft_n_median": statistics.median(dn) if dn else None,
            "with_drafts": sum(1 for x in dn if (x or 0) > 0),
        }

    doc = {
        "tag": a.tag, "concurrency": a.concurrency, "tokens": a.tokens,
        "at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "serial": serial, "parallel": par, "parallel_wall_s": par_wall,
        "stats_serial": stats(serial), "stats_parallel": stats(par),
    }
    out = a.out or f"/home/cloud/docs/reports/data/p2-identity-{a.tag}-c{a.concurrency}.json"
    import os
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: doc[k] for k in ("tag", "concurrency", "stats_serial", "stats_parallel",
                                          "parallel_wall_s")}, ensure_ascii=False))


if __name__ == "__main__":
    main()