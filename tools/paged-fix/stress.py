#!/usr/bin/env python3
"""Concurrent stress test for a Strata lane: TTFT, decode speed, memory/OOM risk.

Hits the engine directly (default :8093). Streams each request to measure TTFT and
per-stream decode tok/s. Samples cgroup memory in the background; flags pool-exhaustion
errors. Reads api_key/model from the profile at runtime (no secret baked in).

Usage:
  python3 stress.py <profile.json> <ctx_tokens> <concurrency> [max_tokens] [port]
  e.g. python3 stress.py .../qwen4-iq3-2gpu/strata.json 20000 4 200 8093
"""
import json, sys, time, threading, urllib.request, os, re

CG = "/sys/fs/cgroup/memory.current"
def cgroup_gib():
    try: return int(open(CG).read()) / 1073741824
    except Exception: return -1

FILLER = "The quick brown fox jumps over the lazy dog. "  # ~10 tokens
def build_prompt(ctx):
    reps = max(1, ctx // 10)
    hay = FILLER * reps
    # needle-free long context + a question that induces a long answer (clean decode measurement)
    return hay + "\n\nBased on the text above, write a detailed continuous paragraph describing what the fox does next. Keep writing."

def stream_req(url, key, model, prompt, max_tokens, out, idx):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0, "stream": True}).encode()
    req = urllib.request.Request(url, data=body, headers={
        "Content-Type": "application/json", "x-api-key": key, "Accept": "text/event-stream"})
    t0 = time.time(); ttft = None; tlast = t0; ntok = 0; err = None; finish = None; ptok = None
    try:
        with urllib.request.urlopen(req, timeout=1200) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"): continue
                payload = line[5:].strip()
                if payload == "[DONE]": break
                try: d = json.loads(payload)
                except Exception: continue
                if d.get("usage"): ptok = d["usage"].get("prompt_tokens")
                ch = (d.get("choices") or [{}])[0]
                delta = ch.get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content")
                if ch.get("finish_reason"): finish = ch["finish_reason"]
                if piece:
                    now = time.time()
                    if ttft is None: ttft = now - t0
                    tlast = now; ntok += 1
    except Exception as e:
        err = repr(e)[:120]
    total = time.time() - t0
    decode = (ntok - 1) / (tlast - (t0 + ttft)) if (ttft is not None and ntok > 1 and tlast > t0 + ttft) else 0.0
    out[idx] = dict(ttft=ttft, decode=decode, ntok=ntok, total=total, err=err, finish=finish, ptok=ptok)

def main():
    prof, ctx, conc = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    max_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 200
    d = json.load(open(prof))
    port = int(sys.argv[5]) if len(sys.argv) > 5 else d.get("port", 8093)
    key, model = d["api_key"], d.get("model_name", "qwen4-35b-iq3_xxs")
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    prompt = build_prompt(ctx)
    out = {}
    peak = [cgroup_gib()]; stop = [False]
    def mon():
        while not stop[0]:
            peak[0] = max(peak[0], cgroup_gib()); time.sleep(0.5)
    m = threading.Thread(target=mon, daemon=True); m.start()
    base = cgroup_gib()
    ths = [threading.Thread(target=stream_req, args=(url, key, model, prompt, max_tokens, out, i)) for i in range(conc)]
    t0 = time.time()
    for t in ths: t.start()
    for t in ths: t.join()
    wall = time.time() - t0; stop[0] = True
    ttfts = sorted(v["ttft"] for v in out.values() if v["ttft"] is not None)
    decs = [v["decode"] for v in out.values() if v["decode"] > 0]
    errs = [v["err"] for v in out.values() if v["err"]]
    exh = sum(1 for v in out.values() if v["err"] and ("exhaust" in v["err"].lower() or "500" in v["err"] or "400" in v["err"]))
    ntok_tot = sum(v["ntok"] for v in out.values())
    def pct(a, p): return a[min(len(a)-1, int(len(a)*p))] if a else 0
    print(f"ctx={ctx} conc={conc} max_tok={max_tokens} port={port}")
    print(f"  ok={sum(1 for v in out.values() if not v['err'])}/{conc}  wall={wall:.1f}s  agg_decode={ntok_tot/wall:.1f} tok/s")
    if ttfts: print(f"  TTFT s: min={ttfts[0]:.2f} p50={pct(ttfts,.5):.2f} max={ttfts[-1]:.2f}")
    if decs: print(f"  decode tok/s/stream: min={min(decs):.1f} avg={sum(decs)/len(decs):.1f} max={max(decs):.1f}")
    print(f"  cgroup GiB: base={base:.1f} peak={peak[0]:.1f}   errors={len(errs)} pool_exhaust_like={exh}")
    if errs: print(f"  err_sample={errs[0]}")
    ptoks = [v['ptok'] for v in out.values() if v['ptok']]
    if ptoks: print(f"  prompt_tokens(actual)={ptoks[0]}")
    for i, v in sorted(out.items()):
        if v["err"]: print(f"    req{i}: ERR {v['err']}")

if __name__ == "__main__":
    main()
