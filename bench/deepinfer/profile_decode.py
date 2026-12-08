#!/usr/bin/env python3
"""profile_decode.py - 沿 DeepInfer `profile_decode_perf` 的协议做外部测量：1 次 warmup + N 次计时 + 缓存。

DeepInfer 在进程内用 CUDA Event 量每个 batch 的 step_ms。我们**没有**进程内 profile 钩子（新加的
STRATA_STEP_STATS 要等引擎重启才生效），所以这里从 OpenAI 流式接口量可观测的部分：
TTFT、端到端耗时、completion_tokens（用 stream_options.include_usage 拿权威计数）。
注意 SSE 的 text chunk 是**合并发送**的（一个 chunk 可能含多个 token），所以 chunk 间隔
（chunk_gap_ms）不是 step 时间，只能当粗粒度抖动指标；真正的 (rows -> step_ms) 要等引擎侧统计。

用法（只打普道 8092）：
    ./venv/bin/python deepinfer/profile_decode.py --base http://127.0.0.1:8092 \
        --concurrency 1,2,4 --max-tokens 32 --repeats 3 --out runs/decode-curve.json

输出：每档的 TTFT、每请求 tok/s、聚合 tok/s、chunk 间隔中位数。
缓存键 = sha256(model, base, concurrency, max_tokens, prompt)，TTL 3600s，可用 --no-cache 跳过。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

KEY_FILE = "/home/cloud/logs/strata-api-key.txt"
DEFAULT_MODEL = "qwen3.8-flash-next-iq3_xxs"
# 固定前缀让重复测量命中前缀缓存：decode 曲线不该被 prefill 波动污染。
PROMPT = ("You are a benchmark probe. Reply with a numbered list of short English words, one per line. "
          "Keep every line under six characters.")


def api_key(path: str) -> str:
    return Path(path).read_text().strip()


def one_request(base: str, model: str, key: str, max_tokens: int, timeout: float) -> dict:
    """一个流式请求：TTFT、总耗时、权威 token 数（usage）、chunk 间隔。"""
    body = {"model": model, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": PROMPT}]}
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    t0 = time.perf_counter()
    ttft = None
    stamps: list[float] = []
    usage_tokens = None
    with httpx.stream("POST", f"{base}/v1/chat/completions", json=body, headers=headers,
                      timeout=timeout) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: ") or "[DONE]" in line:
                continue
            try:
                obj = json.loads(line[6:])
            except json.JSONDecodeError:
                continue
            u = obj.get("usage") or {}
            if u.get("completion_tokens") is not None:
                usage_tokens = u["completion_tokens"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            text = delta.get("content") or delta.get("reasoning_content") or ""
            if not text:
                continue
            now = time.perf_counter()
            if ttft is None:
                ttft = now - t0
            stamps.append(now)
    total = time.perf_counter() - t0
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    # chunk 合并发送：usage 的 completion_tokens 才是真实 token 数，chunks 只是事件数。
    tokens = usage_tokens if usage_tokens is not None else len(stamps)
    decode_s = total - (ttft or 0.0)
    return {"ttft_s": ttft, "total_s": total, "tokens": tokens, "chunks": len(stamps),
            "gaps_ms": [g * 1000 for g in gaps], "decode_s": decode_s}


def run_level(base: str, model: str, key: str, conc: int, max_tokens: int, timeout: float) -> tuple[list[dict], float]:
    """同时发起 conc 个请求；返回各自结果和这一档的墙钟时间（聚合吞吐的分母）。"""
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=conc) as pool:
        futures = [pool.submit(one_request, base, model, key, max_tokens, timeout) for _ in range(conc)]
        out = [f.result() for f in futures]
    return out, time.perf_counter() - t0


def median_gap_ms(results: list[dict]) -> float:
    gaps = [g for r in results for g in r["gaps_ms"]]
    return statistics.median(gaps) if gaps else float("nan")




def cache_path(args) -> Path:
    probe = json.dumps({"base": args.base, "model": args.model, "concurrency": args.concurrency,
                        "max_tokens": args.max_tokens, "prompt": PROMPT, "usage": True}, sort_keys=True)
    h = hashlib.sha256(probe.encode()).hexdigest()[:16]
    return Path(args.cache_dir) / f"decode-curve-{h}.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8092", help="只打普道 8092")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--key-file", default=KEY_FILE)
    ap.add_argument("--concurrency", default="1,2,4", help="逗号分隔；不要超过引擎的 --batch")
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--repeats", type=int, default=5, help="每档重复次数（DeepInfer 用 5 次 CUDA Event）")
    ap.add_argument("--warmup", type=int, default=1, help="每档先跑一次不计入")
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--cache-dir", default="/home/cloud/bench/runs/decode-curve")
    ap.add_argument("--ttl", type=int, default=3600)
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()

    Path(a.cache_dir).mkdir(parents=True, exist_ok=True)
    cp = cache_path(a)
    if not a.no_cache and cp.exists() and time.time() - cp.stat().st_mtime < a.ttl:
        print(f"缓存命中（{int(time.time() - cp.stat().st_mtime)}s 前）: {cp}", file=sys.stderr)
        print(cp.read_text())
        return 0

    key = api_key(a.key_file)
    levels = [int(x) for x in a.concurrency.split(",") if x.strip()]
    rows = []
    for c in levels:
        for _ in range(a.warmup):
            run_level(a.base, a.model, key, c, a.max_tokens, a.timeout)
        samples = []
        walls = []
        for _ in range(a.repeats):
            got, wall = run_level(a.base, a.model, key, c, a.max_tokens, a.timeout)
            samples.extend(got)
            walls.append(wall)
        ok = [s for s in samples if s["tokens"] >= 2 and s["decode_s"] > 0]
        gap = median_gap_ms(ok)
        ttft = statistics.median([s["ttft_s"] for s in ok]) if ok else None
        per_req = statistics.median([s["tokens"] / s["decode_s"] for s in ok]) if ok else None
        per_wall = [sum(s["tokens"] for s in run) / w for run, w in zip(
            [samples[i * c:(i + 1) * c] for i in range(a.repeats)], walls) if w > 0]
        agg = statistics.median(per_wall) if per_wall else None
        rows.append({"concurrency": c, "n": len(ok), "chunk_gap_ms": gap, "ttft_s": ttft,
                     "decode_tok_s_per_request": per_req, "tok_s_wall_aggregate": agg})
        print(f"c={c}: ttft {ttft:.3f}s, {per_req:.1f} tok/s/请求, 聚合 {agg:.1f} tok/s（墙钟）, "
              f"chunk 间隔 {gap:.1f} ms（{len(ok)} 个样本）", file=sys.stderr)

    # chunk 间隔随并发的变化只有参考意义（chunk 会合并），不做代价曲线拟合。
    out = {"measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "base": a.base, "model": a.model,
           "max_tokens": a.max_tokens, "repeats": a.repeats, "levels": rows,
           "note": "tok/s 用 usage.completion_tokens；chunk_gap_ms 是 SSE 事件间隔，合并发送时不是 step 时间"}
    text = json.dumps(out, ensure_ascii=False, indent=2)
    cp.write_text(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)
        print(f"已写 {a.out}", file=sys.stderr)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())