#!/usr/bin/env python3
"""单路 A/B：同一请求分别走引擎回环(8090) 与 RAG 代理(8080)，比 TTFT/速率/总时长。

用法：./venv/bin/python single_ab.py [--runs 2] [--tokens 192] [--prompt N]
--prompt N 用长提示（约 N token）测试长上下文下的单路速度。
"""
import argparse
import json
import time

import httpx

KEY = open("/home/cloud/logs/strata-api-key.txt").read().strip()
SHORT = "请写一段约 300 字的说明文，主题：城市地铁的调度原理。直接输出正文。"
FILLER = ("归档的设计笔记详细描述了该子系统的分层、命名与迁移计划。" * 40)


def run(base, prompt, n, tag):
    t0 = time.perf_counter()
    ttft = None
    out = 0
    with httpx.Client(timeout=1800) as c:
        with c.stream("POST", base + "/v1/chat/completions",
                      headers={"Authorization": f"Bearer {KEY}"},
                      json={"model": "strata", "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": n, "temperature": 0, "reasoning_effort": "none",
                            "stream": True}) as r:
            if r.status_code != 200:
                print(f"{tag:26s} HTTP {r.status_code}: {(r.read())[:120]!r}")
                return
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                p = line[5:].strip()
                if p == "[DONE]":
                    break
                j = json.loads(p)
                d = j["choices"][0]["delta"]
                if d.get("content"):
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    out += 1
    dt = time.perf_counter() - t0
    dec = dt - (ttft or 0)
    print(f"{tag:26s} ttft={(ttft or 0)*1000:7.0f}ms  out={out:4d}  total={dt:6.2f}s  "
          f"avg={out/dt:6.1f} tok/s  decode={out/max(dec,1e-9):6.1f} tok/s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=192)
    ap.add_argument("--prompt", type=int, default=0, help="提示词填充到约 N 个字符（0=短提示）")
    a = ap.parse_args()
    prompt = SHORT if a.prompt == 0 else FILLER[: a.prompt] + "\n\n" + SHORT
    print(f"prompt chars = {len(prompt)}, max_tokens = {a.tokens}\n")
    for i in range(a.runs):
        order = [("http://127.0.0.1:8090", "direct :8090"), ("http://127.0.0.1:8080", "proxy  :8080")]
        if i % 2:
            order.reverse()
        for base, tag in order:
            run(base, prompt, a.tokens, f"[{i}] {tag}")


if __name__ == "__main__":
    main()
