#!/usr/bin/env python3
"""P0 门禁测量：网页默认采样温度（0.6）对投机解码（chain 窗口）的影响。

背景：
  引擎只有两种解码窗口——`chain`（投机：草稿 + 校验，一窗口出多 token）与 `batch`
  （逐 token：每窗只出 1 个 token，因为采样不接受"整链校验"）。网页默认 temperature=0.6，
  于是几乎全部窗口都走 batch；把默认改成 0（贪心）才回到 chain。
  步骤统计（STRATA_STEP_STATS）里直接记录每个窗口的 kind，所以这里同时量两件事：
    1) 每个窗口的 kind 占比（chain / batch）
    2) 端到端速率：墙钟 tok/s 与请求自带 timings

用法：
  python3 p0_temp_ab.py --tag t0   --temperature 0    --n 12 --tokens 96
  python3 p0_temp_ab.py --tag t06  --temperature 0.6  --n 12 --tokens 96
两次运行之间不要夹别的流量；脚本记录了 step-stats 的字节偏移，事后用 --stats-from/--stats-to
统计该区间的窗口种类（见文末 summarize_step_stats）。

只打 127.0.0.1:8091（lane A）。
"""
import argparse
import json
import os
import statistics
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
    wall = time.time() - t0
    t = d.get("timings") or {}
    msg = (d.get("choices") or [{}])[0].get("message") or {}
    return {
        "wall_s": round(wall, 3),
        "ttft_ms": t.get("prompt_ms") or t.get("ttft_ms"),
        "predicted_n": t.get("predicted_n"),
        "tok_s_engine": t.get("predicted_per_second"),
        "content": msg.get("content"),
        "reasoning": msg.get("reasoning_content"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--tokens", type=int, default=96)
    a = ap.parse_args()

    off0 = os.path.getsize(STATS) if os.path.exists(STATS) else 0
    rows = [one(p, a.temperature, a.tokens) for p in PROMPTS[: a.n]]
    off1 = os.path.getsize(STATS) if os.path.exists(STATS) else 0

    ok = [r for r in rows if r["predicted_n"]]
    itl = [((r["wall_s"] * 1000 - (r["ttft_ms"] or 0)) / (r["predicted_n"] - 1))
           for r in ok if r["predicted_n"] > 1 and r["wall_s"] * 1000 > (r["ttft_ms"] or 0)]
    toks = sum(r["predicted_n"] or 0 for r in ok)
    wall = sum(r["wall_s"] for r in ok)
    out = {
        "tag": a.tag,
        "temperature": a.temperature,
        "n": len(rows),
        "tokens": a.tokens,
        "steps_offset": [off0, off1],
        "ttft_median_ms": round(statistics.median([r["ttft_ms"] for r in ok if r["ttft_ms"]]), 1)
        if any(r["ttft_ms"] for r in ok) else None,
        "itl_median_ms": round(statistics.median(itl), 2) if itl else None,
        "itl_p90_ms": round(sorted(itl)[int(0.9 * (len(itl) - 1))], 2) if itl else None,
        "tok_s_wall": round(toks / wall, 2) if wall else None,
        "rows": rows,
    }
    path = f"/home/cloud/docs/reports/data/p0-ab-{a.tag}.json"
    json.dump(out, open(path, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, ensure_ascii=False))


if __name__ == "__main__":
    main()