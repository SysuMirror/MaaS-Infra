#!/usr/bin/env python3
"""A 道 prefill 交错功能冒烟（2026-12-01）。

测一个具体形态：**先让请求 S 解码，再发一个 8k token 的长 prefill L**。
- 没有交错（基线）：S 会被 L 的 prefill 冻住，chunk 边界才出几个 token → 最大 token 间隔是秒级。
- 有层粒度交错（mixed）：serve 每 8 层停一次读、跑 2 个解码窗口 → S 的 token 间隔降到亚秒级。

只打本机 8091（A 道），不经过网关；密钥从 ~/logs/strata-api-key.txt 读。
用法：python3 ~/tools/ab-mixed-smoke.py [--mixed-windows 2]
"""
import argparse
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8091/v1/chat/completions"
KEY = Path("/home/cloud/logs/strata-api-key.txt").read_text().strip()


def post(payload, timeout=300):
    req = urllib.request.Request(BASE, data=json.dumps(payload).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", "Bearer " + KEY)
    return urllib.request.urlopen(req, timeout=timeout)


def stream_times(payload, out: dict, timeout=300):
    """Stream one request; record the arrival time of every content/reasoning delta."""
    t0 = time.monotonic()
    out["times"] = []
    out["first"] = None
    out["error"] = None
    try:
        with post({**payload, "stream": True}, timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                try:
                    d = json.loads(data)
                    ch = (d.get("choices") or [{}])[0].get("delta") or {}
                    txt = ch.get("content") or ch.get("reasoning_content") or ""
                except Exception:
                    txt = ""
                if txt:
                    t = time.monotonic() - t0
                    out["times"].append(t)
                    if out["first"] is None:
                        out["first"] = t
    except Exception as e:
        out["error"] = repr(e)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--long-tokens", type=int, default=8000, help="approximate prompt tokens")
    ap.add_argument("--short-tokens", type=int, default=48)
    a = ap.parse_args()

    # 一个 8k token 左右的长提示词：重复的英文句子，约 4 字符/token
    filler = ("The quick brown fox jumps over the lazy dog. This sentence is only here to make the "
              "prompt long, and it carries no meaning at all. ")
    long_text = (filler * (a.long_tokens * 4 // len(filler) + 1))[: a.long_tokens * 4]
    long_text += "\n\n请只回复：收到。"

    short = {"model": "qwen3.8-flash", "max_tokens": a.short_tokens, "temperature": 0,
             "messages": [{"role": "user", "content": "从 1 数到 40，用逗号分隔，只输出数字。"}]}
    longp = {"model": "qwen3.8-flash", "max_tokens": 8, "temperature": 0,
             "messages": [{"role": "user", "content": long_text}]}

    s_out: dict = {}
    th = threading.Thread(target=stream_times, args=(short, s_out), daemon=True)
    th.start()

    # 等 S 真正开始出 token，再发 L（否则测到的是排队而不是 prefill 期间的解码）
    deadline = time.monotonic() + 60
    while s_out.get("first") is None and time.monotonic() < deadline:
        if s_out.get("error"):
            break
        time.sleep(0.05)
    time.sleep(0.3)

    l0 = time.monotonic()
    try:
        with post(longp, 600) as r:
            body = json.loads(r.read())
        l_done = time.monotonic() - l0
        l_ok = True
    except Exception as e:
        print("LONG ERROR:", repr(e))
        l_done, l_ok = time.monotonic() - l0, False

    th.join(timeout=300)
    times = s_out.get("times") or []
    gaps = [b - a for a, b in zip(times, times[1:])]
    print(f"S first token: {s_out.get('first')}")
    print(f"S tokens: {len(times)}, total {times[-1] if times else None}s, error={s_out.get('error')}")
    print(f"S max inter-token gap: {max(gaps) if gaps else None}s")
    print(f"L (long prefill) wall: {l_done:.2f}s, ok={l_ok}")
    if l_ok:
        ch = (body.get("choices") or [{}])[0].get("message", {}).get("content")
        print(f"L answer: {ch!r}")
    # 判据：mixed 期望 S 的最大间隔 < 1s；基线在长 prefill 期间通常 > 2s
    return 0 if (gaps and max(gaps) < 1.5 and l_ok) else 1


if __name__ == "__main__":
    sys.exit(main())