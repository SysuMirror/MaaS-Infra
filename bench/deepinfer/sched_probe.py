#!/usr/bin/env python3
"""sched_probe.py - 单流确定性解码探针（P1 的改前/改后配对测量）。

为什么需要它：P1 的验收要求「同一负载，改前改后 schedule trace 一致」，而在线引擎上多流负载的
窗口序列会随到达抖动变化。单流贪心解码是确定性的：同一个 prompt、同样 max_tokens，改前改后
应该发出**同样的窗口形状序列**（S=1，L=4，共 ceil(n/4) 个窗口），于是 `sched_trace_diff.py
--mode strict` 才有意义。

同时记录客户端口径的 TTFT 与 ITL，用来核对「改前改后差 ≤2%」。

用法：
  /home/cloud/bench/venv/bin/python sched_probe.py --tag before --tokens 200
输出：bench/runs/sched-probe/<tag>-<UTC>.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

KEY_FILE = "/home/cloud/logs/strata-api-key.txt"
OUT_DIR = Path("/home/cloud/bench/runs/sched-probe")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8091")
    ap.add_argument("--model", default="qwen3.8-flash-next-iq3_xxs")
    ap.add_argument("--key-file", default=KEY_FILE)
    ap.add_argument("--tokens", type=int, default=200, help="生成多少个 token（贪心）")
    ap.add_argument("--prompt", default="用三句话解释什么是投机解码。",
                    help="短 prompt：走 --short-read 的 verify 窗口，形状固定")
    ap.add_argument("--tag", default="probe")
    args = ap.parse_args()

    key = Path(args.key_file).read_text(encoding="utf-8").strip()
    body = {"model": args.model, "messages": [{"role": "user", "content": args.prompt}],
            "max_tokens": args.tokens, "temperature": 0, "reasoning_effort": "none",
            "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(args.base.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", f"Bearer {key}")

    t0 = time.time()
    arrives: list[float] = []
    usage: dict = {}
    text: list[str] = []
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                j = json.loads(data)
            except ValueError:
                continue
            if j.get("usage"):
                usage = j["usage"]
            for ch in j.get("choices") or []:
                d = ch.get("delta") or {}
                piece = d.get("content") or d.get("reasoning_content") or ""
                if piece:
                    arrives.append(time.time())
                    text.append(piece)
    t_end = time.time()

    ttft = (arrives[0] - t0) * 1000 if arrives else float("nan")
    itls = [(b - a) * 1000 for a, b in zip(arrives, arrives[1:])]
    n_out = usage.get("completion_tokens") or len(arrives)
    rec = {
        "tag": args.tag, "tokens": args.tokens,
        "ttft_ms": round(ttft, 1),
        "itl_p50_ms": round(statistics.median(itls), 1) if itls else None,
        "itl_p95_ms": round(sorted(itls)[int(len(itls) * 0.95)] if itls else 0, 1) if itls else None,
        "itl_max_ms": round(max(itls), 1) if itls else None,
        "wall_s": round(t_end - t0, 2),
        "out_tokens": n_out,
        "tok_s": round(n_out / (t_end - t0), 2),
        "prompt_tokens": (usage.get("prompt_tokens")),
        "usage": usage, "chars": len("".join(text)),
        "ts_beijing": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(time.time() + 8 * 3600)),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{args.tag}-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}.json"
    out.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(rec, ensure_ascii=False))
    print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())