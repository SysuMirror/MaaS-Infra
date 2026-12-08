#!/usr/bin/env python3
"""P0 探针：同一批 prompt、不同采样参数，量 MTP 是否生效。

只打 127.0.0.1:8091（lane A）。串行发请求，读 timings.draft_n / draft_n_accepted /
predicted_per_second。采样参数是唯一变量。

用法: python3 p0_mtp_probe.py --temperature 0 --n 50 --tokens 64 [--concurrency 1]
"""
import argparse
import json
import statistics
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8091"
KEY = open("/home/cloud/logs/strata-api-key.txt").read().strip()

TOPICS = [
    "用三句话解释为什么天空是蓝色的。", "写一个 Python 函数判断回文数。", "解释什么是稀疏注意力。",
    "用一句话总结 TCP 三次握手。", "列出五种常见的排序算法。", "解释 RAID 5 的容错原理。",
    "写一段 SQL 查询每个用户最近一次登录时间。", "解释 CPU 缓存一致性协议 MESI。",
    "用两句话说明什么是 MoE 模型。", "解释为什么 PCIe 带宽会影响推理速度。",
    "写一个 shell 命令统计目录下文件数。", "解释 KV cache 在推理中的作用。",
    "用一句话说明什么是量化。", "解释什么是投机解码。", "列出四种常见的缓存淘汰策略。",
    "解释 load average 的含义。", "写一个 bash 函数检查端口是否监听。", "解释什么是 NUMA。",
    "用三句话说明什么是容器。", "解释什么是文件描述符。", "说明 AVX2 与 AVX-512 的区别。",
    "解释什么是内存页错误。", "写一段 Python 读取 JSONL 文件并统计行数。", "解释 GPU 的 warp 是什么。",
    "说明为什么需要 cgroup 限制内存。", "解释 TCP 拥塞控制的基本思路。", "说明什么是零拷贝。",
    "解释什么是虚拟内存。", "用两句话说明 Redis 的持久化方式。", "解释什么是布隆过滤器。",
    "说明一致性哈希解决什么问题。", "解释什么是背压。", "写一个正则表达式匹配 IPv4 地址。",
    "解释什么是冷启动。", "说明流水线对吞吐的影响。", "解释什么是锁页内存。",
    "说明为什么显存带宽重要。", "解释什么是 roofline 模型。", "解释什么是专家并行。",
    "说明为什么批量推理更高效。", "解释什么是 TTFT。", "解释什么是 tokenizer。",
    "说明什么是 BPE。", "解释什么是词向量。", "解释什么是注意力头。",
    "说明什么是残差连接。", "解释什么是层归一化。", "说明什么是权重共享。",
    "解释什么是梯度检查点。", "说明什么是混合精度训练。",
]


def one(prompt, temperature, max_tokens):
    body = {
        "model": "qwen3.8-flash-next-iq3_xxs",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": False,
        "reasoning_effort": "none",
    }
    if temperature > 0:
        body["temperature"] = temperature
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read().decode())
    t = d.get("timings") or {}
    return {"draft_n": t.get("draft_n"), "accepted": t.get("draft_n_accepted"),
            "tok_s": t.get("predicted_per_second"), "predicted_n": t.get("predicted_n"),
            "ttft_ms": t.get("prompt_ms")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    t0 = time.time()
    for i in range(a.n):
        prompt = TOPICS[i % len(TOPICS)]
        try:
            r = one(prompt, a.temperature, a.tokens)
        except Exception as e:  # noqa: BLE001
            print("ERR", repr(e), file=sys.stderr)
            continue
        rows.append(r)
        print(f"{i + 1:3d} draft_n={r['draft_n']} acc={r['accepted']} tok/s={r['tok_s']}", flush=True)
    mtp = [r for r in rows if (r["draft_n"] or 0) > 0]
    sp = [r["tok_s"] for r in rows if r["tok_s"]]
    acc = [(r["accepted"] or 0) / r["draft_n"] for r in mtp if r["draft_n"]]
    summary = {
        "temperature": a.temperature, "n": len(rows),
        "mtp_share": len(mtp) / len(rows) if rows else 0,
        "tok_s_median": statistics.median(sp) if sp else None,
        "tok_s_mtp_median": statistics.median([r["tok_s"] for r in mtp if r["tok_s"]]) if mtp else None,
        "accept_rate_median": statistics.median(acc) if acc else None,
        "wall_s": round(time.time() - t0, 1),
    }
    print(json.dumps(summary, ensure_ascii=False))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()