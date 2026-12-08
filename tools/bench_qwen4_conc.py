#!/usr/bin/env python3
"""Concurrency bench for the Qwen4 IQ3 lane (8093).

Measures per-stream TTFT / decode rate / worst inter-token gap, and aggregate throughput.
--stagger M,D: start N streams, then M more D seconds later (the admission-stall test:
the first wave's worst gap shows whether a new prompt's prefill stops the decoding slots).

The API key is read from the profile JSON at runtime; never hardcode it.
"""
import argparse
import json
import threading
import time
import urllib.request


def stream_one(url, key, model, prompt, max_tokens, temperature, out, idx, barrier=None, vary=False):
    if vary:
        import uuid
        prompt = f"请求编号 {uuid.uuid4().hex}。请忽略编号本身。" + prompt
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + key})
    if barrier is not None:
        barrier.wait()
    t0 = time.perf_counter()
    ttft = None
    last = t0
    gaps = []
    ntok = 0
    err = None
    try:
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
                except json.JSONDecodeError:
                    continue
                delta = j.get("choices", [{}])[0].get("delta", {})
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    now = time.perf_counter()
                    if ttft is None:
                        ttft = now - t0
                    else:
                        gaps.append(now - last)
                    last = now
                    ntok += 1  # one SSE chunk ~= one token on this server
    except Exception as x:  # noqa: BLE001
        err = str(x)
    wall = time.perf_counter() - t0
    out[idx] = {"ttft": ttft, "wall": wall, "chunks": ntok, "err": err,
                "max_gap": max(gaps) if gaps else 0.0,
                "gaps": gaps, "t0": t0}


def run_wave(url, key, model, prompt, n, max_tokens, temperature, vary=False):
    out = [None] * n
    barrier = threading.Barrier(n)
    threads = [threading.Thread(target=stream_one,
                                args=(url, key, model, prompt, max_tokens, temperature, out, i, barrier, vary))
               for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


def report(tag, res):
    ok = [r for r in res if r and not r["err"] and r["chunks"] > 1]
    if not ok:
        print(f"{tag}: ALL FAILED {[r['err'] for r in res if r]}")
        return
    total_chunks = sum(r["chunks"] for r in ok)
    span = max(r["t0"] + r["wall"] for r in ok) - min(r["t0"] for r in ok)
    per = [r["chunks"] / r["wall"] for r in ok]
    ttfts = sorted(r["ttft"] for r in ok if r["ttft"] is not None)
    gaps = sorted(r["max_gap"] for r in ok)
    print(f"{tag}: n={len(ok)} agg={total_chunks/span:.1f} tok/s "
          f"per-stream min/med/max={min(per):.1f}/{sorted(per)[len(per)//2]:.1f}/{max(per):.1f} "
          f"TTFT med={ttfts[len(ttfts)//2]:.2f}s max={ttfts[-1]:.2f}s "
          f"worst-gap med={gaps[len(gaps)//2]*1000:.0f}ms max={gaps[-1]*1000:.0f}ms")
    for i, r in enumerate(res):
        if r and r["err"]:
            print(f"  stream {i}: ERR {r['err']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8093")
    ap.add_argument("--profile", default="/home/cloud/deploy/engines/profiles/qwen4-iq3-2gpu/strata.json")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--stagger", type=int, default=0, help="second wave size")
    ap.add_argument("--delay", type=float, default=3.0, help="seconds before second wave")
    ap.add_argument("--long-prompt", action="store_true", help="~2K-token prompt instead of short")
    ap.add_argument("--vary", action="store_true", help="unique prefix per stream (defeats prefix cache, forces full reads)")
    ap.add_argument("--rounds", type=int, default=1)
    a = ap.parse_args()
    cfg = json.load(open(a.profile))
    key = cfg.get("api_key", "")
    model = cfg.get("model_name", "qwen4-35b-iq3_xxs")
    prompt = "用一句话解释什么是连续批处理。"
    if a.long_prompt:
        prompt = ("下面是一段技术文档，请阅读后回答问题。\n" +
                  ("分布式推理服务需要在多个请求之间共享 GPU 资源。连续批处理在每个解码步动态地加入新请求、"
                   "移除已完成的请求，从而保持 GPU 的利用率。分页注意力把 KV 缓存切成固定大小的块，"
                   "按需分配，避免为每个请求预留最大长度的连续显存。前缀缓存复用相同系统提示的计算结果。"
                   "分块预填充把长提示切成小块，与解码交错执行，避免新请求的预填充阻塞正在解码的请求。\n") * 24 +
                  "\n问题：用一句话总结连续批处理的核心思想。")
    for rd in range(a.rounds):
        tag = f"round{rd+1} n={a.n}" + (f"+{a.stagger}@{a.delay}s" if a.stagger else "")
        if a.stagger:
            out1 = [None] * a.n
            out2 = [None] * a.stagger
            b1 = threading.Barrier(a.n)
            th1 = [threading.Thread(target=stream_one,
                                    args=(a.url, key, model, prompt, a.tokens, a.temperature, out1, i, b1, a.vary))
                   for i in range(a.n)]
            for t in th1:
                t.start()
            time.sleep(a.delay)
            b2 = threading.Barrier(a.stagger)
            th2 = [threading.Thread(target=stream_one,
                                    args=(a.url, key, model, prompt, a.tokens, a.temperature, out2, i, b2, a.vary))
                   for i in range(a.stagger)]
            for t in th2:
                t.start()
            for t in th1 + th2:
                t.join()
            report(tag + " wave1", out1)
            report(tag + " wave2", out2)
            # the first wave's gaps that landed after the second wave started
            t_join = min(r["t0"] for r in out2 if r)
            late = []
            for r in out1:
                if not r:
                    continue
                # reconstruct gap times: t0 + ttft + cumulative gaps
                t = r["t0"] + (r["ttft"] or 0)
                for g in r["gaps"]:
                    t += g
                    if t >= t_join:
                        late.append(g)
            if late:
                late.sort()
                print(f"  wave1 gaps after join: med={late[len(late)//2]*1000:.0f}ms "
                      f"p90={late[int(len(late)*0.9)]*1000:.0f}ms max={late[-1]*1000:.0f}ms")
        else:
            res = run_wave(a.url, key, model, prompt, a.n, a.tokens, a.temperature, a.vary)
            report(tag, res)


if __name__ == "__main__":
    main()
