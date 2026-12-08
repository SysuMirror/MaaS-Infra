#!/usr/bin/env python3
"""greedy_bitdiff.py - 贪心单流逐位一致铁证：greedy 槽在 flag 开/关下走完全相同的链窗口形状，
串行无并发 ⇒ 批数值无漂移 ⇒ 同 seed 输出必须逐位一致。用法：greedy_bitdiff.py --port 8091 --out f.jsonl"""
import argparse, json, urllib.request

CASES = [(p, s) for p in ["用两句话解释MoE。", "写首四行押韵的秋天小诗。", "TCP和UDP的核心区别是什么？",
                          "为什么推理引擎需要专家缓存？", "介绍下Engram结构在语言模型里的作用。",
                          "把下面句子翻译成英文：带宽是MoE推理的天花板。", "给团队写一条提醒：今晚22点发布回滚预案演练。",
                          "证明：sqrt2是无理数。简述思路即可。"]
         for s in (5, 99)]

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8091)
ap.add_argument("--key", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
with open(a.out, "w") as f:
    for p, s in CASES:
        body = json.dumps({"model": "qwen3.8-flash-next-iq3_xxs", "messages": [{"role": "user", "content": p}],
                           "max_tokens": 96, "temperature": 0, "seed": s}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", data=body, method="POST",
                                     headers={"Authorization": "Bearer " + a.key, "Content-Type": "application/json"})
        d = json.loads(urllib.request.urlopen(req, timeout=300).read())
        ch = d["choices"][0]["message"]
        rec = {"p": p, "s": s, "text": ch.get("content") or "", "reasoning": ch.get("reasoning_content") or ""}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
        print(".", end="", flush=True)
print("\nwrote", a.out)
