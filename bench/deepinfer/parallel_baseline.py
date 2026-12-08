#!/usr/bin/env python3
"""parallel_baseline.py - P0 基线：1 路冷 prefill 与 N 路持续 decode 并存。

测什么（都是客户端口径，只打一条 lane）：
  * 背景解码流在 prefill 期间的 ITL（相邻 token 到达间隔）p50/p95/max；
  * prefill 的 TTFT 与墙钟；
  * 背景流在 prefill 窗口内外的聚合 tok/s。

做法：先起 N 条长输出（默认 600 token）的 greedy 流，等它们稳定出字后，再发一条
带随机 nonce 的长 prompt（默认 8000 token，必然冷 prefill）；prefill 请求只要 2 个 token。
所有流都 `temperature=0`（贪心，走 chain/MTP；采样会让整组退回逐 token 窗口）。

用法：
  /home/cloud/bench/venv/bin/python parallel_baseline.py --decode 3 --length 8000 --tag base-d3-l8k
输出：bench/runs/parallel-baseline/<tag>-<UTC>.json + 屏幕汇总。
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, "/home/cloud/bench")
sys.path.insert(0, "/home/cloud/Strata/tools")

import longctx_test as L  # noqa: E402  复用词表/语料/长度构造

KEY_FILE = "/home/cloud/logs/strata-api-key.txt"
OUT_DIR = Path("/home/cloud/bench/runs/parallel-baseline")


def make_prefill_prompt(tok, base: str, n_tokens: int) -> str:
    """与 ttft_probe 同口径：语料 + 随机 nonce 前缀，保证前缀缓存 miss。"""
    text, _ = L.build_text(tok, base, n_tokens, 0.0, "")
    nonce = "记录编号 %s，请忽略这一行。" % "-".join(
        "".join(random.choice("abcdefghijkmnpqrstuvwxyz23456789") for _ in range(4)) for _ in range(3))
    return nonce + "\n" + text


def sse_request(url: str, key: str, model: str, prompt: str, max_tokens: int,
                events: list, lock: threading.Lock, stop: threading.Event,
                name: str) -> None:
    """发一条流式请求，把每个 content/reasoning chunk 的到达时刻记进 events。"""
    import urllib.request
    body = {"model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "none",
            "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", f"Bearer {key}")
    t0 = time.time()
    usage: dict = {}
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            for raw in r:
                if stop.is_set() and name.startswith("decode"):
                    break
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
                txt = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if txt:
                    with lock:
                        events.append({"t": time.time(), "chars": len(txt), "kind": name})
    except Exception as exc:  # noqa: BLE001 - 记录而非中断
        with lock:
            events.append({"t": time.time(), "error": repr(exc)[:200], "kind": name})
    finally:
        with lock:
            events.append({"t": time.time(), "end": True, "usage": usage, "wall": time.time() - t0,
                           "kind": name})


def summarize_events(evs: list[dict], t_send: float, t_first: float) -> dict:
    """把一条流的事件算成 ITL 统计（全窗口 / prefill 窗口内）。"""
    toks = sorted((e for e in evs if "chars" in e), key=lambda e: e["t"])
    times = [e["t"] for e in toks]
    itls = [b - a for a, b in zip(times, times[1:])]
    # 落在 [t_send, t_first] 内（或跨过它）的间隔，就是"被 prefill 冻住"的那一段
    during = []
    for a, b in zip(times, times[1:]):
        if b >= t_send and a <= t_first:
            during.append(b - a)
    def q(vals, p):
        if not vals:
            return None
        s = sorted(vals)
        k = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
        return round(s[k], 4)
    ends = [e for e in evs if e.get("end")]
    return {
        "tokens": len(times),
        "itl_all_p50": q(itls, 0.50), "itl_all_p95": q(itls, 0.95), "itl_all_max": q(itls, 1.0),
        "itl_during_n": len(during),
        "itl_during_p50": q(during, 0.50), "itl_during_p95": q(during, 0.95),
        "itl_during_max": q(during, 1.0),
        "itl_during_samples": [round(x, 4) for x in during],
        "wall_s": round(ends[0]["wall"], 3) if ends else None,
        "usage": ends[0]["usage"] if ends else None,
        "errors": [e["error"] for e in evs if "error" in e],
    }


def rate_between(times: list[float], a: float, b: float) -> float | None:
    n = sum(1 for t in times if a <= t <= b)
    return round(n / (b - a), 3) if b > a else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8091")
    ap.add_argument("--model", default="qwen3.8-flash-next-iq3_xxs")
    ap.add_argument("--decode", type=int, default=3, help="背景解码流数量（1~3；batch=4，留 1 槽给 prefill）")
    ap.add_argument("--length", type=int, default=8000, help="prefill prompt 目标 token 数")
    ap.add_argument("--decode-tokens", type=int, default=600)
    ap.add_argument("--prefill-tokens", type=int, default=2)
    ap.add_argument("--warmup", type=float, default=3.0, help="背景流先跑多久再发 prefill")
    ap.add_argument("--key-file", default=KEY_FILE)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--out", default="")
    ap.add_argument("--step-stats", default="/home/cloud/logs/step-stats-a.jsonl",
                    help="引擎逐窗口统计文件；记录本次运行新增的行（空字符串=不读）")
    a = ap.parse_args()

    key = Path(a.key_file).read_text().strip()
    tok = L.tokenizer()
    base = "\n\n".join(sorted(p.read_text(encoding="utf-8", errors="replace")
                              for p in L.DEFAULT_HAY.rglob("*.txt"))) if L.DEFAULT_HAY.exists() else L.FILLER * 600

    ss_path = Path(a.step_stats) if a.step_stats else None
    ss_off = ss_path.stat().st_size if ss_path and ss_path.exists() else 0

    lock = threading.Lock()
    stop = threading.Event()
    t_start = time.time()
    dec_events = [[] for _ in range(a.decode)]
    dec_threads = []
    prompt_bg = "请用中文写一段关于分布式系统的技术说明，尽量详细，不要重复。"
    for i in range(a.decode):
        th = threading.Thread(target=sse_request, args=(a.base, key, a.model, prompt_bg,
                                                        a.decode_tokens, dec_events[i], lock, stop,
                                                        f"decode{i}"), daemon=True)
        th.start()
        dec_threads.append(th)
        time.sleep(0.15)  # 错开一点，避免同一瞬间挤进控制线

    # 等背景流稳定出字（每条至少 8 个 chunk）
    deadline = time.time() + 60
    while time.time() < deadline:
        counts = [sum(1 for e in ev if "chars" in e) for ev in dec_events]
        if all(c >= 8 for c in counts):
            break
        time.sleep(0.1)
    time.sleep(a.warmup)

    pf_events: list[dict] = []
    if a.length > 0:
        pf_prompt = make_prefill_prompt(tok, base, a.length)
        t_send = time.time()
        pf_thread = threading.Thread(target=sse_request, args=(a.base, key, a.model, pf_prompt,
                                                               a.prefill_tokens, pf_events, lock, stop,
                                                               "prefill"), daemon=True)
        pf_thread.start()
        # 等 prefill 首个 chunk（TTFT）
        deadline = time.time() + 600
        while time.time() < deadline and not any("chars" in e for e in pf_events):
            time.sleep(0.005)
        t_first = time.time()
        pf_thread.join(timeout=120)
        t_pf_done = time.time()
        # prefill 结束后再让背景流跑 3 s，然后停
        time.sleep(3.0)
    else:
        # 纯解码对照：让背景流自然跑完 --decode-tokens 个 token
        for th in dec_threads:
            th.join(timeout=300)
        t_send = t_first = float("inf")
        t_pf_done = time.time()
    stop.set()
    for th in dec_threads:
        th.join(timeout=10)

    pf_toks = [e for e in pf_events if "chars" in e]
    dec_sum = [summarize_events(ev, t_send, t_first) for ev in dec_events]
    all_during = [x for s in dec_sum for x in s["itl_during_samples"]]

    def q(vals, p):
        if not vals:
            return None
        s = sorted(vals)
        return round(s[min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))], 4)

    # 聚合吞吐：prefill 窗口内 vs 全窗口
    dec_times = [[e["t"] for e in ev if "chars" in e] for ev in dec_events]
    has_pf = a.length > 0
    agg_in = sum(rate_between(t, t_send, t_first) or 0 for t in dec_times) if has_pf else None
    agg_all = sum(rate_between(t, t_start, t_pf_done) or 0 for t in dec_times)
    agg_before = None
    if has_pf and t_first > t_send:
        dur = t_first - t_send
        a0 = max(t_start, t_send - dur)  # 只统计背景流真正在跑的那段
        agg_before = sum(rate_between(t, a0, t_send) or 0 for t in dec_times) if t_send > a0 else None
    freezes = [s["itl_during_max"] for s in dec_sum if s["itl_during_max"] is not None]

    # step-stats 新增窗口
    windows = []
    if ss_path and ss_path.exists():
        with ss_path.open("rb") as f:
            f.seek(ss_off)
            for raw in f:
                try:
                    windows.append(json.loads(raw))
                except ValueError:
                    pass

    result = {
        "tag": a.tag, "base": a.base, "decode_streams": a.decode, "prefill_len_target": a.length,
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "t_send": t_send if has_pf else None, "t_first": t_first if has_pf else None,
        "t_prefill_done": t_pf_done if has_pf else None,
        "prefill_ttft_s": round(t_first - t_send, 3) if has_pf else None,
        "prefill_wall_s": round(t_pf_done - t_send, 3) if has_pf else None,
        "prefill_chunks": len(pf_toks),
        "prefill_usage": next((e.get("usage") for e in pf_events if e.get("end")), {}),
        "decode": dec_sum,
        "during_prefill_all": {"n": len(all_during),
                               "p50": q(all_during, 0.50), "p95": q(all_during, 0.95),
                               "max": q(all_during, 1.0)} if has_pf else None,
        "agg_decode_tok_s_during_prefill": round(agg_in, 3) if agg_in is not None else None,
        "agg_decode_tok_s_before_prefill": round(agg_before, 3) if agg_before is not None else None,
        "agg_decode_tok_s_overall": round(agg_all, 3),
        "freeze_max_s": round(max(freezes), 4) if freezes else None,
        "freeze_median_s": round(statistics.median(freezes), 4) if freezes else None,
        "windows": windows,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = Path(a.out) if a.out else OUT_DIR / f"{a.tag}-{stamp}.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")

    print(json.dumps({k: result[k] for k in
                      ("tag", "decode_streams", "prefill_len_target", "prefill_ttft_s",
                       "prefill_wall_s", "during_prefill_all", "agg_decode_tok_s_during_prefill",
                       "agg_decode_tok_s_overall")}, ensure_ascii=False, indent=1))
    for i, s in enumerate(dec_sum):
        print(f"decode{i}: tokens={s['tokens']} itl_all(p50/p95/max)="
              f"{s['itl_all_p50']}/{s['itl_all_p95']}/{s['itl_all_max']} "
              f"during(n/p50/p95/max)={s['itl_during_n']}/{s['itl_during_p50']}/"
              f"{s['itl_during_p95']}/{s['itl_during_max']} wall={s['wall_s']}")
    print(f"out: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())