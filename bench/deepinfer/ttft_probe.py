#!/usr/bin/env python3
"""ttft_probe.py - 只量 TTFT（首 token 延迟）的冷启动探针，按**精确 token 长度**构造 prompt。

为什么单独写一个：
  * `profile_decode.py` 用的是固定的三十来个 token 的探针 prompt，量到的 TTFT 是「排队 + 首步」，
    跟长 prompt 的 prefill 成本不是一回事。
  * `longctx_test.py` 能按长度造 prompt，但它复用同一份语料、同一段开头，第二次起就命中前缀缓存
    （`usage.cached_tokens` 会告诉我们命中了多少），量到的是「几乎免费」的 TTFT，不能用于前后对比。
  * 这里在每个 prompt 的**最前面**插一段随机 nonce，让前缀缓存必然 miss —— 每次都是真冷 prefill。
    两次测量之间除了引擎二进制不同，其余（语料、长度、nonce 规则、max_tokens）完全一致。

用法：
    ./venv/bin/python deepinfer/ttft_probe.py --base http://127.0.0.1:8091 \
        --lengths 8000,32000,128000 --trials 2 --out runs/ttft/build5.json

输出：每档 TTFT 的中位数与全部原始样本（含 usage.prompt_tokens / cached_tokens），
      并打印一行机器可读的汇总，便于贴进报告。
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "/home/cloud/bench")
sys.path.insert(0, "/home/cloud/Strata/tools")

import longctx_test as L  # 复用它的词表/语料/长度构造，保证与既有长上下文测试口径一致

KEY_FILE = "/home/cloud/logs/strata-api-key.txt"


def make_prompt(tok, base: str, n_tokens: int) -> str:
    """语料裁到 ~n_tokens，最前面加随机 nonce（保证前缀缓存 miss）。"""
    text, _ = L.build_text(tok, base, n_tokens, 0.0, "")
    nonce = "记录编号 %s，请忽略这一行。" % "-".join(
        "".join(random.choice("abcdefghijkmnpqrstuvwxyz23456789") for _ in range(4)) for _ in range(3))
    return nonce + "\n" + text


def ask(url: str, model: str, key: str, prompt: str, max_tokens: int) -> dict:
    body = {"model": model,
            "messages": [{"role": "user", "content": prompt + "\n\n用一句话总结上文的核心内容。"}],
            "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "none", "stream": True,
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", f"Bearer {key}")
    t0 = time.time()
    ttft = None
    usage: dict = {}
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if p == "[DONE]":
                break
            try:
                j = json.loads(p)
            except Exception:
                continue
            if j.get("usage"):
                usage = j["usage"]
            d = (j.get("choices") or [{}])[0].get("delta") or {}
            if d.get("content") or d.get("reasoning_content"):
                if ttft is None:
                    ttft = time.time() - t0
    return {"ttft_s": round(ttft or 0.0, 3), "wall_s": round(time.time() - t0, 3),
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "completion_tokens": usage.get("completion_tokens")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8091")
    ap.add_argument("--model", default="qwen3.8-flash-next-iq3_xxs")
    ap.add_argument("--lengths", default="8000,32000,128000")
    ap.add_argument("--trials", type=int, default=2, help="每档几次（每次换 nonce，互相独立）")
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--key-file", default=KEY_FILE)
    ap.add_argument("--tag", default="", help="写进结果里的标签，如 build5 / build1")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    key = Path(a.key_file).read_text().strip()
    tok = L.tokenizer() if L.ST else None
    if tok is None:
        sys.exit("缺少原生 tokenizer（/home/cloud/Strata/tools/strata_tokenizer.py）")
    base = "\n\n".join(sorted(p.read_text(encoding="utf-8", errors="replace")
                              for p in L.DEFAULT_HAY.rglob("*.txt"))) if L.DEFAULT_HAY.exists() else L.FILLER * 400

    levels, all_samples = [], []
    print(f"{'目标长度':>9} {'实际prompt':>10} {'cached':>7} {'TTFT':>8}  样本")
    for n in [int(x) for x in a.lengths.split(",") if x.strip()]:
        samples = []
        for _ in range(a.trials):
            r = ask(a.base, a.model, key, make_prompt(tok, base, n), a.max_tokens)
            samples.append(r)
            all_samples.append({"length": n, **r})
            print(f"{n:>9} {str(r['prompt_tokens']):>10} {str(r['cached_tokens']):>7} "
                  f"{r['ttft_s']:>7.2f}s  {r['ttft_s']:.2f}s", flush=True)
        ttfts = [s["ttft_s"] for s in samples if s["ttft_s"]]
        levels.append({"length": n, "trials": a.trials,
                       "ttft_s_median": statistics.median(ttfts) if ttfts else None,
                       "prompt_tokens": samples[0]["prompt_tokens"],
                       "samples": samples})
        print(f"{n:>9} 中位 TTFT {levels[-1]['ttft_s_median']:.2f}s", file=sys.stderr, flush=True)

    out = {"tag": a.tag, "base": a.base, "model": a.model, "max_tokens": a.max_tokens,
           "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "levels": levels,
           "note": "每个 prompt 前置随机 nonce，前缀缓存必然 miss；TTFT = 首个 content/reasoning chunk"}
    text = json.dumps(out, ensure_ascii=False, indent=2)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)
        print(f"已写 {a.out}", file=sys.stderr)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())