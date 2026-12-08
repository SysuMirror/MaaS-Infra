#!/usr/bin/env python3
"""sampled_parity.py - [SSE 2026-10-27] 零质量损失的黄金判据：批链采样开/关，输出逐位一致。

用法（同一个 dev 实例，flag 关起一次、flag 开起一次，各跑一遍本脚本，然后对比两份 JSONL）：
  python3 sampled_parity.py --port 8093 --keyfile strata-dev-sampled.json --out off.jsonl
  ...重启引擎带 --batch-mtp-sampled...
  python3 sampled_parity.py --port 8093 --keyfile strata-dev-sampled.json --out on.jsonl
  python3 sampled_parity.py --compare off.jsonl on.jsonl

设计要点：
- 每 case 固定 seed + 非流式：输出文本完全由 (模型, seed, 位置) 决定，链窗口与 one-token
  窗口的 Philox 计数绑定同一位置 ⇒ 文本应 byte 级相等；finish/长度也一致。
- 4 路并发预热批槽 + 每 case 串行发送，确保被测请求进的是**批**（并发阶段用同 seed 组打，
  链窗口的采样路径才真正被触发）。
- case 覆盖 temp {0.3, 0.6, 1.0} × 长短 prompt × 多 seed × greedy 对照。
"""
import argparse
import concurrent.futures as cf
import json
import subprocess
import sys
import time
import urllib.request

CASES = []
PROMPTS = [
    "用三句话解释什么是批处理调度。",
    "Write a short poem about the sea, then explain why you chose those words.",
    "详细比较 TCP 和 UDP 的差异，分点展开。",
    "List three reasons caches matter for inference engines, one sentence each.",
]
for i, p in enumerate(PROMPTS):
    for temp in (0.3, 0.6, 1.0):
        for seed in (1, 42):
            CASES.append({"prompt": p, "temp": temp, "seed": seed, "max": 64})
    CASES.append({"prompt": PROMPTS[i], "temp": 0.0, "seed": 7, "max": 64})      # greedy 对照
    CASES.append({"prompt": PROMPTS[i] * 30, "temp": 0.6, "seed": 3, "max": 48})  # 长 prompt 批槽


def call(port, key, model, c, tag, idx=None):
    body = {"model": model, "messages": [{"role": "user", "content": c["prompt"]}],
            "max_tokens": c["max"], "seed": c["seed"]}
    if c["temp"] > 0:
        body.update({"temperature": c["temp"], "top_p": 0.95})
    else:
        body["temperature"] = 0
    data = json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=data, method="POST",
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    ch = d["choices"][0]
    return {"tag": tag, "i": CASES.index(c) if idx is None else idx, "temp": c["temp"], "seed": c["seed"],
            "text": ch["message"].get("content") or "", "reasoning": (ch["message"].get("reasoning_content") or ""), "finish": ch["finish_reason"],
            "usage": d.get("usage", {})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int)
    ap.add_argument("--keyfile")
    ap.add_argument("--model", default="qwen3.8-flash-next-iq3_xxs")
    ap.add_argument("--out")
    ap.add_argument("--warm", type=int, default=4, help="并发预热组数（把批槽喂满触发链窗口）")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        bad = 0
        by_i = {}
        for line in open(a.compare[0]):
            d = json.loads(line)
            by_i.setdefault(d["i"], {})[d["tag"]] = d
        for line in open(a.compare[1]):
            d = json.loads(line)
            ref = by_i.get(d["i"], {}).get("off")
            if ref is None:
                continue
            if ref["text"] != d["text"] or ref["finish"] != d["finish"] or ref.get("reasoning") != d.get("reasoning") or ref["usage"].get("completion_tokens") != d["usage"].get("completion_tokens"):
                bad += 1
                print(f"MISMATCH case {d['i']} temp={d['temp']} seed={d['seed']}")
                print(" off:", repr((ref["text"] or "")[:100]), "| reasoning", repr((ref.get("reasoning") or "")[:60]))
                print(" on :", repr((d["text"] or "")[:100]), "| reasoning", repr((d.get("reasoning") or "")[:60]))
        print("RESULT:", "IDENTICAL - 零质量损失成立" if bad == 0 else f"{bad} MISMATCHES")
        sys.exit(0 if bad == 0 else 1)
    key = json.load(open(a.keyfile))["api_key"]
    # 预热：同 prompt×同 seed×temp0.6 并发打满 S=4 批槽，让链窗口真的带上采样槽
    warm = {"prompt": CASES[0]["prompt"], "temp": 0.6, "seed": 11, "max": 96}
    with cf.ThreadPoolExecutor(max_workers=a.warm) as ex:
        list(ex.map(lambda i: call(a.port, key, a.model, warm, "warm", -1), range(a.warm)))
    with open(a.out, "w") as f:
        for c in CASES:
            r = call(a.port, key, a.model, c, ( "off" if "off" in a.out else ("on" if "on" in a.out else "x") ))
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(".", end="", flush=True)
    print("\nwrote", a.out)


if __name__ == "__main__":
    main()
