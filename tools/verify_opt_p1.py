#!/usr/bin/env python3
"""Zero-Accuracy-Loss Quality + Concurrency A/B Verifier for Strata Phase 0+1."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import time
import urllib.request
from pathlib import Path

GOLDEN_PROMPTS = [
    ("math", "计算 137 * 249 + 888 / 12，直接给出分步算式和最终整数结果。", lambda s: "34187" in s.replace(",", "")),
    ("code", "用 Python 写一个 O(n) 的最长无重复字符子串函数 length_of_longest_substring(s)，只输出代码块。", lambda s: "def length_of_longest_substring" in s),
    ("json", '严格只输出合法 JSON，不要任何解释：{"service":"strata","gpus":2,"precision":"exact","features":["mtp","paged_kv"]}', lambda s: '"strata"' in s and '"paged_kv"' in s),
    ("zh_reason", "用三句话简要解释为什么 PCIe 互联的双卡在 LLM 推理中通常优先采用流水线并行而不是张量并行。", lambda s: len(s) >= 40 and ("流水线" in s or "PCIe" in s)),
    ("needle", "请记住密码：BLUE-TIGER-9472。" + ("这是用于测试长上下文稳定性的背景文本。" * 60) + "请问前面提到的密码是什么？只输出密码本身。", lambda s: "BLUE-TIGER-9472" in s),
    ("tool_fmt", '将用户的自然语言请求转成 JSON 函数调用 {"name": "search_papers", "arguments": {"query": "...", "year_after": 2023}}：帮我查 2023 年之后的 PagedAttention 论文。只输出 JSON。', lambda s: "search_papers" in s and "PagedAttention" in s),
]


def call_chat(base: str, key: str, model: str, prompt: str, *, max_tokens: int = 128, timeout: int = 120) -> dict:
    t0 = time.monotonic()
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        res = json.loads(r.read().decode("utf-8"))
    dt = time.monotonic() - t0
    msg = (res["choices"][0]["message"].get("content") or "").strip()
    usage = res.get("usage") or {}
    comp = int(usage.get("completion_tokens") or 0)
    return {"output": msg, "comp": comp, "prompt": int(usage.get("prompt_tokens") or 0), "elapsed_s": round(dt, 3), "tps": round(comp / max(dt, 0.01), 1)}


def run_concurrency_bench(base: str, key: str, model: str, n: int, max_tokens: int = 160) -> dict:
    prompts = [
        f"请用中文详细分点说明第 {i+1} 项 GPU 推理优化技术（如 CUDA Graph、PagedAttention、投机解码、算子融合、连续批处理、前缀缓存、量化推理、流水线并行）的核心原理与工程实践。"
        for i in range(n)
    ]
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        futs = [ex.submit(call_chat, base, key, model, p, max_tokens=max_tokens) for p in prompts]
        results = [f.result() for f in futs]
    wall = time.monotonic() - t0
    tot_comp = sum(r["comp"] for r in results)
    per_req_tps = [r["tps"] for r in results]
    ok_nonempty = sum(1 for r in results if len(r["output"]) >= 30)
    return {
        "n": n,
        "wall_s": round(wall, 2),
        "total_tokens": tot_comp,
        "agg_tps": round(tot_comp / max(wall, 0.01), 1),
        "per_req_min_tps": min(per_req_tps),
        "per_req_avg_tps": round(sum(per_req_tps) / len(per_req_tps), 1),
        "ok_nonempty": ok_nonempty,
    }


def run_mixed_long_prefill(base: str, key: str, model: str) -> dict:
    """Test 2 short decode requests running alongside a ~7K-token cold prefill (the exact regression case!)."""
    long_p = "请阅读以下技术笔记并回答最后一个问题：\n" + ("在双卡 PCIe 推理场景中，保持专家常驻显存并避免同步锁竞争是提升并发吞吐的关键。" * 180) + "\n问：上面强调了哪两个关键点？用两句话回答。"
    short_p1 = "用中文详细列出 5 个 Linux 性能排查常用命令及其典型场景。"
    short_p2 = "用中文详细解释 TCP 三次握手和四次挥手的关键状态变迁。"
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        f_s1 = ex.submit(call_chat, base, key, model, short_p1, max_tokens=160)
        f_s2 = ex.submit(call_chat, base, key, model, short_p2, max_tokens=160)
        time.sleep(0.25)
        f_long = ex.submit(call_chat, base, key, model, long_p, max_tokens=96)
        r_s1, r_s2, r_long = f_s1.result(), f_s2.result(), f_long.result()
    return {
        "wall_s": round(time.monotonic() - t0, 2),
        "long_prompt_tok": r_long["prompt"],
        "long_elapsed_s": r_long["elapsed_s"],
        "short1_elapsed_s": r_s1["elapsed_s"],
        "short1_tps": r_s1["tps"],
        "short2_elapsed_s": r_s2["elapsed_s"],
        "short2_tps": r_s2["tps"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8093")
    ap.add_argument("--profile", default="/home/cloud/maas/llm/profiles/qwen4-uncensored.json")
    ap.add_argument("--golden", default="/home/cloud/logs/opt_golden_baseline.json")
    ap.add_argument("--save-golden", action="store_true")
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()

    prof = json.loads(Path(args.profile).read_text())
    key = prof.get("api_key", "")
    model = prof.get("model_name", "qwen4-35b-iq3_xxs")

    print("=== 1. Greedy Quality Gate (temperature=0, seed=42) ===")
    golden_map = {}
    gp = Path(args.golden)
    if gp.is_file() and not args.save_golden:
        for row in json.loads(gp.read_text()):
            golden_map[row["id"]] = row["output"]

    rows = []
    exact_matches = 0
    rule_passes = 0
    for pid, p, check in GOLDEN_PROMPTS:
        r = call_chat(args.base, key, model, p, max_tokens=128)
        ok_rule = bool(check(r["output"]))
        rule_passes += int(ok_rule)
        eq = (r["output"] == golden_map[pid]) if pid in golden_map else None
        if eq:
            exact_matches += 1
        rows.append({"id": pid, "output": r["output"], "comp": r["comp"], "elapsed_s": r["elapsed_s"], "tps": r["tps"], "rule_ok": ok_rule, "exact_match": eq})
        print(f"  [{pid:9s}] rule={'OK' if ok_rule else 'FAIL'} exact={eq} | {r['elapsed_s']:.2f}s ({r['tps']} tok/s) | {r['output'][:65].replace(chr(10), ' ')}")

    if args.save_golden:
        gp.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
        print(f"Saved golden baseline -> {gp} ({rule_passes}/{len(GOLDEN_PROMPTS)} rules passed)")
    elif golden_map:
        print(f"Quality Summary: rules={rule_passes}/{len(GOLDEN_PROMPTS)}, exact_matches={exact_matches}/{len(golden_map)}")

    if args.bench:
        print("\n=== 2. Throughput Benchmarks (Solo, 2-way, 4-way, Mixed 7K Prefill) ===")
        for n in (1, 2, 4):
            b = run_concurrency_bench(args.base, key, model, n, max_tokens=160)
            print(f"  [conc={n}] wall={b['wall_s']}s | agg={b['agg_tps']} tok/s | per_req_avg={b['per_req_avg_tps']} tok/s (min={b['per_req_min_tps']}) | ok={b['ok_nonempty']}/{n}")
        m = run_mixed_long_prefill(args.base, key, model)
        print(f"  [mixed 7K+2short] wall={m['wall_s']}s | long({m['long_prompt_tok']}tok)={m['long_elapsed_s']}s | s1={m['short1_elapsed_s']}s({m['short1_tps']}t/s) | s2={m['short2_elapsed_s']}s({m['short2_tps']}t/s)")

    return 0 if rule_passes == len(GOLDEN_PROMPTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
